"""Point-cloud downloads of the provider registry (SPEC_v1 5.1.4) and the disk budget (5.1.5).

- **Store:** ``<workspace>/lidar/<provider>/<survey>/<file>``, shared by every
  landscape. ``index.jsonl`` there records each file fetched (name, url,
  bytes, sha256, date) and each failure; the last record of a name counts.
- **Skip:** a file in the store whose record gives its size and sha256 is
  kept. A file without a record is checked as a download is, and kept when it
  passes.
- **Fetch:** into ``<file>.part``. When the server announced
  ``Accept-Ranges: bytes``, a transfer that stopped resumes with
  ``Range: bytes=<size>-`` (and ``If-Range`` with the ETag), in this run or a
  later one; otherwise it starts again. An address that is refused (401, 403
  or 407) is asked for again once, through ``fresh_source``: the DGT search
  gives download addresses that work once, so a transfer that stopped, or a
  cached index, holds an address already used. Then a new login is tried once.
- **Verify:** the size equals ``Content-Length`` and the index size; the
  sha256 matches when the index gives one; laspy reads the header, which
  counts points; the file is whole (a LAS holds its last point, a LAZ its
  chunk table); the header bounds meet the tile; a COPC file has its VLR.
  A file that fails is fetched again from the start (``catalog.verify``).
- **Retry:** up to ``limits.retries`` times, after 2, 4 and 8 s plus a jitter;
  ``Retry-After`` is honoured on 429 and 503. A 404 or 410 fails the tile at
  once, and the failure is recorded.
- **Concurrency:** at most ``limits.parallel`` transfers per provider.
- **Budget:** before the first byte, the bytes still to fetch (from the
  index, else ``bytes_per_km2``) must fit in the free disk above the
  reserve, and the total under ``--max-download-gb``: ResourceError (exit 4)
  with the numbers. Before each file its bytes are claimed again; a shortfall
  part way stops the batch, which is then partial and resumes later.
- **Local entries** are read in place: nothing is written or deleted.

A cancel (``check``) is honoured before each file and each request, and at
least every 5 s of a transfer or of a wait before a retry (a Retry-After may
ask for 10 minutes); the ``.part`` file stays for the rerun to resume. A tile
waiting for a retry when the batch stops is ``stopped``, not asked for again.
"""

from __future__ import annotations

import errno
import json
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..base.manifest import sha256_file, utc_now
from .budget import GB, Budget, estimate_bytes
from .http import (
    CHECK_SECONDS,
    RETRY_CODES,
    USER_AGENT,
    backoff_seconds,
    retry_after_seconds,
    wait_checked,
)
from .indexes import TILE_SUFFIXES, Tile
from .providers import Provider
from .verify import part_meta, read_part_meta, verify_cloud, write_part_meta

STORE_FOLDER = "lidar"
INDEX_FILE = "index.jsonl"
CHUNK = 1 << 16  # a dropped connection loses at most the chunk being read
TIMEOUT_S = 600.0  # when the entry gives no limits.timeout_s
MISSING_CODES = (404, 410)  # the tile is not served: no retry
REFUSED_CODES = (401, 403, 407)  # a new login may help once


@dataclass(frozen=True)
class Fetched:
    """What became of one tile: ``ok`` (fetched now), ``kept`` (in the store), ``local``, ``failed`` or ``stopped``."""

    tile: Tile
    status: str
    path: Path | None = None
    bytes: int = 0
    sha256: str | None = None
    error: str = ""
    attempts: int = 0
    downloaded: int = 0  # bytes transferred in this run

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "kept", "local")


@dataclass
class FetchReport:
    """The tiles of a batch, and why it stopped part way (``disk``) when it did."""

    results: list[Fetched] = field(default_factory=list)
    stopped: str | None = None
    detail: str = ""

    @property
    def usable(self) -> list[Fetched]:
        return [result for result in self.results if result.usable]

    @property
    def failed(self) -> list[Fetched]:
        return [result for result in self.results if result.status == "failed"]

    @property
    def downloaded_bytes(self) -> int:
        return sum(result.downloaded for result in self.results)


class _Retry(Exception):
    def __init__(self, reason: str, wait: float | None = None, moved: int = 0) -> None:
        super().__init__(reason)
        self.wait = wait
        self.moved = moved


class _Fail(Exception):
    pass


class _Stop(Exception):
    pass


def store_folder(workspace: str | Path, provider: Provider, survey: str) -> Path:
    """``<workspace>/lidar/<provider>/<survey>``: the downloads of one survey, shared by every landscape."""
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in survey) or "survey"
    return Path(workspace) / STORE_FOLDER / provider.id / safe


def file_name(tile: Tile, provider: Provider) -> str:
    """The file a tile is stored as: the name its URL ends with, else its name with the entry's format."""
    tail = tile.source.split("?", 1)[0].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    if tail.lower().endswith(TILE_SUFFIXES):
        return tail
    return tile.name if tile.name.lower().endswith(TILE_SUFFIXES) else f"{tile.name}.{provider.format}"


def read_records(folder: Path) -> dict[str, dict[str, Any]]:
    """The last record of each file in ``index.jsonl`` (an unreadable line is skipped)."""
    found: dict[str, dict[str, Any]] = {}
    path = folder / INDEX_FILE
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("name"):
            found[str(record["name"])] = record
    return found


class Fetcher:
    """Fetch the tiles of one provider into the store of a workspace (module docstring).

    ``session`` is a requests session (a logged-in one for a provider with
    accounts; a new one when None); ``relogin`` gives a fresh one after a 401
    or 403, once per tile. ``fresh_source(tile, session)`` gives a new address
    of a tile whose address was refused (or None), once per tile and before a
    new login. ``check`` is the run's cancel check, ``log`` a line of news;
    ``sleep`` and ``jitter`` are for the tests.
    """

    def __init__(self, provider: Provider, workspace: str | Path, *, session: Any = None, budget: Budget | None = None,
                 relogin: Callable[[], Any] | None = None, check: Callable[[], None] | None = None,
                 log: Callable[[str], None] | None = None, sleep: Callable[[float], None] = time.sleep,
                 jitter: Callable[[float, float], float] | None = None,
                 fresh_source: Callable[[Tile, Any], str | None] | None = None) -> None:
        self.provider = provider
        self.workspace = Path(workspace)
        self.budget = budget if budget is not None else Budget(0.0)
        self._session = session
        self._relogin = relogin
        self._fresh_source = fresh_source
        self._sources: dict[str, str] = {}  # a tile's address when it was asked for again (``fresh_source``)
        self._check = check or (lambda: None)
        self._log = log or (lambda text: None)
        self._sleep = sleep
        self._jitter = jitter
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._records: dict[Path, dict[str, dict[str, Any]]] = {}
        self.timeout = float(provider.limits.get("timeout_s") or TIMEOUT_S)
        self.retries = int(provider.limits["retries"])
        self.parallel = max(int(provider.limits["parallel"]), 1)
        self.stopped: str | None = None
        self.detail = ""

    # ------------------------------------------------------------------ the store

    @property
    def session(self) -> Any:
        if self._session is None:
            from ..base.optional import require  # noqa: PLC0415

            self._session = require("requests", extra="dgt", feature="downloading point clouds").Session()
            self._session.headers["User-Agent"] = USER_AGENT
        return self._session

    def path(self, tile: Tile) -> Path:
        """Where a tile is: its own file for a local entry, else its place in the store."""
        if self.provider.local:
            return Path(tile.source)
        return store_folder(self.workspace, self.provider, tile.survey) / file_name(tile, self.provider)

    def _records_of(self, folder: Path) -> dict[str, dict[str, Any]]:
        with self._lock:
            if folder not in self._records:
                self._records[folder] = read_records(folder)
            return self._records[folder]

    def _record(self, folder: Path, record: dict[str, Any]) -> None:
        with self._lock:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / INDEX_FILE).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._records.setdefault(folder, {})[str(record["name"])] = record

    def in_store(self, tile: Tile) -> bool:
        """Whether a tile is in the store with a record of its size (the sha256 is checked when it is fetched)."""
        path = self.path(tile)
        if self.provider.local:
            return path.is_file()
        record = self._records_of(path.parent).get(path.name)
        return bool(path.is_file() and record and record.get("status") == "ok"
                    and record.get("bytes") == path.stat().st_size)

    def unknown_sizes(self, tiles: Iterable[Tile]) -> list[Tile]:
        """The tiles still to fetch whose size neither the index nor the entry's ``bytes_per_km2`` gives."""
        if self.provider.local:
            return []
        return [tile for tile in tiles if estimate_bytes(tile, self.provider) is None and not self.in_store(tile)]

    def need_bytes(self, tiles: Iterable[Tile]) -> int:
        """The bytes still to fetch for ``tiles`` (an unknown size counts as 0: see `unknown_sizes`)."""
        if self.provider.local:
            return 0
        total = 0
        for tile in tiles:
            if not self.in_store(tile):
                part = self.path(tile).with_name(self.path(tile).name + ".part")
                total += max((estimate_bytes(tile, self.provider) or 0) - (part.stat().st_size if part.is_file() else 0),
                             0)
        return total

    # ------------------------------------------------------------------ a batch

    def fetch(self, tiles: Sequence[Tile], *, extra_bytes: float = 0.0,
              progress: Callable[[int, int, str], None] | None = None) -> FetchReport:
        """Fetch a batch, at most ``limits.parallel`` at a time; the disk is checked before the first byte.

        ``extra_bytes`` is what else the caller will write on the drive of the
        store (tables, products, temporary files).
        """
        tiles = list(tiles)
        if not self.provider.local and tiles:
            self.budget.require(store_folder(self.workspace, self.provider, tiles[0].survey),
                                self.need_bytes(tiles) + extra_bytes)
        self._halt.clear()
        self.stopped, self.detail = None, ""
        results: dict[int, Fetched] = {}
        try:
            with ThreadPoolExecutor(max_workers=self.parallel, thread_name_prefix="sfe-fetch") as pool:
                futures = {pool.submit(self._guarded, tile): number for number, tile in enumerate(tiles)}
                try:
                    for future in as_completed(futures):
                        result = future.result()
                        results[futures[future]] = result
                        if progress is not None:
                            progress(len(results), len(tiles),
                                     f"{result.status} {file_name(result.tile, self.provider)}")
                except BaseException:
                    self._halt.set()  # a worker waiting for a retry stops within CHECK_SECONDS
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
        finally:
            self._halt.clear()  # every worker is done: a later fetch_one or refetch is not halted
        return FetchReport([results[n] for n in range(len(tiles))], self.stopped, self.detail)

    def _guarded(self, tile: Tile) -> Fetched:
        if self._halt.is_set():
            return Fetched(tile, "stopped", error=self.detail or "the batch stopped")
        return self.fetch_one(tile)

    def _stop(self, reason: str, detail: str) -> None:
        with self._lock:
            if self.stopped is None:
                self.stopped, self.detail = reason, detail
        self._halt.set()

    # ------------------------------------------------------------------ one tile

    def fetch_one(self, tile: Tile) -> Fetched:
        """Fetch one tile into the store, or find it there (module docstring for the rules)."""
        self._check()
        path = self.path(tile)
        if self.provider.local:
            if path.is_file():
                return Fetched(tile, "local", path, path.stat().st_size)
            return Fetched(tile, "failed", path, error=f"the local file {path} is missing")
        folder = path.parent
        record = self._records_of(folder).get(path.name)
        if path.is_file():
            size = path.stat().st_size
            if record and record.get("status") == "ok":  # the record is the file fetched: kept only unchanged
                digest = sha256_file(path) if record.get("bytes") == size else None
                if digest is not None and digest == record.get("sha256"):
                    return Fetched(tile, "kept", path, size, digest)
            elif verify_cloud(path, tile, fmt=self.provider.format) is None:
                return self._done(tile, path, 0, 0)  # no record: checked as a download is, then recorded
            path.unlink()
        part = path.with_name(path.name + ".part")
        need = max((estimate_bytes(tile, self.provider) or 0) - (part.stat().st_size if part.is_file() else 0), 0)
        if not self.budget.claim(folder, need):
            room = max(self.budget.available(folder), 0.0)
            self._stop("disk", f"Disk: {need / GB:.1f} GB needed on {self.budget.drive(folder)} for {path.name}, "
                               f"{room / GB:.1f} GB free above the reserve: free space and run again to resume")
            return Fetched(tile, "stopped", error=self.detail)
        try:
            return self._download(tile, path, part)
        finally:
            self.budget.release(folder, need)

    def refetch(self, tile: Tile) -> Fetched:
        """One more fetch from the start, for a file that fails to decode when gridded (5.1.4); local files never."""
        if self.provider.local:
            return Fetched(tile, "failed", self.path(tile), error="a local file is read in place and never fetched")
        path = self.path(tile)
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".part").unlink(missing_ok=True)
        self._record(path.parent, {"name": path.name, "url": tile.source, "status": "refetch", "date": utc_now()})
        return self.fetch_one(tile)

    def release(self, results: Iterable[Fetched], *, keep: bool = False) -> int:
        """Delete the downloads of gridded tiles unless they are kept; local files never. Bytes freed."""
        freed = 0
        for result in results:
            if keep or self.provider.local or result.status not in ("ok", "kept") or result.path is None:
                continue
            if result.path.is_file():
                freed += result.path.stat().st_size
                result.path.unlink()
        return freed

    def _done(self, tile: Tile, path: Path, attempts: int, downloaded: int) -> Fetched:
        size, digest = path.stat().st_size, sha256_file(path)
        self._record(path.parent, {"name": path.name, "url": tile.source, "bytes": size, "sha256": digest,
                                   "date": utc_now(), "status": "ok"})
        return Fetched(tile, "ok" if attempts else "kept", path, size, digest, attempts=attempts, downloaded=downloaded)

    def _failed(self, tile: Tile, path: Path, reason: str, attempts: int, downloaded: int) -> Fetched:
        self._record(path.parent, {"name": path.name, "url": tile.source, "status": "failed", "error": reason,
                                   "attempts": attempts, "date": utc_now()})
        self._log(f"{path.name} failed: {reason}")
        return Fetched(tile, "failed", path, error=reason, attempts=attempts, downloaded=downloaded)

    def _download(self, tile: Tile, path: Path, part: Path) -> Fetched:
        attempts = downloaded = 0
        relogged = renewed = False
        while True:
            self._check()
            attempts += 1
            try:
                length, moved = self._transfer(tile, part, relogged, renewed)
                downloaded += moved
            except _Fail as failure:
                return self._failed(tile, path, str(failure), attempts, downloaded)
            except _Stop:
                return Fetched(tile, "stopped", error=self.detail, attempts=attempts, downloaded=downloaded)
            except _Retry as retry:
                downloaded += retry.moved
                relogged = relogged or str(retry).startswith("login")
                renewed = renewed or str(retry).startswith("new address")
                problem, after = str(retry), retry.wait
            else:
                broken = verify_cloud(part, tile, length=length, fmt=self.provider.format)
                if broken is None:
                    part.replace(path)
                    part_meta(part).unlink(missing_ok=True)
                    return self._done(tile, path, attempts, downloaded)
                part.unlink(missing_ok=True)
                part_meta(part).unlink(missing_ok=True)
                self._log(f"{path.name}: {broken}; fetched again")
                problem, after = broken, None
            if attempts > self.retries:
                return self._failed(tile, path, problem, attempts, downloaded)
            if not self._wait(backoff_seconds(attempts - 1, retry_after=after, jitter=self._jitter)):
                return Fetched(tile, "stopped", error=self.detail or "the batch stopped", attempts=attempts,
                               downloaded=downloaded)

    def _wait(self, seconds: float) -> bool:
        """Wait before a retry, checking for a cancel at least every CHECK_SECONDS; False when the batch stopped."""
        return wait_checked(seconds, self._sleep, check=self._check, halted=self._halt.is_set, step=CHECK_SECONDS)

    def _transfer(self, tile: Tile, part: Path, relogged: bool, renewed: bool = False) -> tuple[int | None, int]:
        """One request for the tile into ``part``: (the length announced, bytes moved); _Retry or _Fail otherwise."""
        if tile.source.lower().startswith("ftp://"):
            return self._transfer_ftp(tile, part)
        meta = read_part_meta(part)
        start = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": USER_AGENT}
        if start and meta.get("accept_ranges") and (meta.get("length") is None or start < int(meta["length"])):
            headers["Range"] = f"bytes={start}-"
            if meta.get("etag"):
                headers["If-Range"] = str(meta["etag"])
        else:
            start = 0
        try:
            address = self._sources.get(tile.name, tile.source)
            response = self.session.get(address, headers=headers, stream=True, timeout=self.timeout)
        except OSError as exc:
            raise _Retry(f"no answer ({type(exc).__name__})") from exc
        with response:
            code = int(response.status_code)
            if code in MISSING_CODES:
                raise _Fail(f"HTTP {code}: the tile is not served")
            if code in REFUSED_CODES and self._fresh_source is not None and not renewed:
                response.close()
                fresh = self._fresh_source(tile, self.session)
                if fresh and fresh != address:  # an address used once already: the part, if any, resumes there
                    self._sources[tile.name] = fresh
                    raise _Retry(f"new address after HTTP {code}", wait=0.0)
            if code in REFUSED_CODES:
                if self._relogin is not None and not relogged:
                    self._session = self._relogin()
                    raise _Retry(f"login again after HTTP {code}", wait=0.0)
                raise _Fail(f"HTTP {code}: refused")
            if code in RETRY_CODES:
                wait = retry_after_seconds(response.headers.get("Retry-After")) if code in (429, 503) else None
                raise _Retry(f"HTTP {code}", wait=wait)
            if code == 416:
                part.unlink(missing_ok=True)
                raise _Retry("HTTP 416: the range is not served; starting again", wait=0.0)
            if code == 206 and start:
                total = _range_total(response.headers.get("Content-Range"), start)
                if total is None:
                    part.unlink(missing_ok=True)
                    raise _Retry("HTTP 206 with another range; starting again", wait=0.0)
                mode = "ab"
            elif code == 200:
                start, mode = 0, "wb"
                announced = response.headers.get("Content-Length")
                total = int(announced) if announced and announced.isdigit() else None
            else:
                raise _Retry(f"HTTP {code}")
            write_part_meta(part, {"name": tile.name, "accept_ranges": str(response.headers.get("Accept-Ranges", "")).lower()
                               == "bytes", "length": total, "etag": response.headers.get("ETag")})
            moved = self._stream(response.iter_content(chunk_size=CHUNK), part, mode, total)
        size = part.stat().st_size
        if total is not None and size < total:
            raise _Retry(f"the transfer stopped at {size:,} of {total:,} bytes")
        return total, moved

    def _transfer_ftp(self, tile: Tile, part: Path) -> tuple[int | None, int]:
        import urllib.error  # noqa: PLC0415
        import urllib.request  # noqa: PLC0415

        # urlopen's FTP handler leaves the control connection of a refused file (550) open; this one keeps its
        # connections, and clear_cache closes them, whatever the transfer gave
        handler = urllib.request.CacheFTPHandler()
        try:
            with urllib.request.build_opener(handler).open(tile.source, timeout=self.timeout) as response:
                announced = response.headers.get("Content-length")
                length = int(announced) if announced and str(announced).isdigit() else None
                moved = self._stream(iter(lambda: response.read(CHUNK), b""), part, "wb", length)
        except urllib.error.URLError as exc:
            if "550" in str(exc.reason):
                raise _Fail(f"FTP 550: the tile is not served ({exc.reason})") from exc
            raise _Retry(f"no answer ({type(exc).__name__})") from exc
        except OSError as exc:
            raise _Retry(f"no answer ({type(exc).__name__})") from exc
        finally:
            handler.clear_cache()
        return length, moved

    def _stream(self, chunks: Iterable[bytes], part: Path, mode: str, total: int | None) -> int:
        """Write the chunks to ``part``; a cancel is checked every 5 s; a full disk stops the batch."""
        moved = 0
        last = time.monotonic()
        part.parent.mkdir(parents=True, exist_ok=True)
        try:
            with part.open(mode) as handle:
                for chunk in chunks:
                    if chunk:
                        handle.write(chunk)
                        moved += len(chunk)
                    if time.monotonic() - last >= CHECK_SECONDS:
                        last = time.monotonic()
                        self._check()
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                self._stop("disk", f"Disk: the drive of {part.parent} is full; free space and run again to resume")
                raise _Stop from exc
            size = part.stat().st_size if part.is_file() else 0
            of = f" of {total:,}" if total is not None else ""
            raise _Retry(f"the transfer stopped at {size:,}{of} bytes ({type(exc).__name__})", moved=moved) from exc
        return moved


def _range_total(header: str | None, start: int) -> int | None:
    """The total length of ``Content-Range: bytes <start>-<end>/<total>``; None when it is not that range."""
    if not header or not header.startswith("bytes "):
        return None
    span, _, total = header[len("bytes "):].partition("/")
    first = span.split("-", 1)[0]
    if not first.isdigit() or int(first) != start or not total.isdigit():
        return None
    return int(total)


__all__ = [
    "INDEX_FILE",
    "STORE_FOLDER",
    "FetchReport",
    "Fetched",
    "Fetcher",
    "file_name",
    "read_records",
    "store_folder",
]
