"""AlphaEarth reads shared by the tiles of a run: the header index of a zone and the bytes fetched.

A map in tiles (``maps.area_map``) reads AlphaEarth once per tile. Without
this module each read lists the COGs of its UTM zone and opens every header
(several hundred in a zone, about two minutes), then fetches the blocks of
its window that the tile beside it fetched already. While an
``AlphaEarthReader`` is entered, ``data.embeddings.alphaearth_grid`` takes
the COGs of a window from the reader and opens them through it:

- the index: per year and zone, the WGS84 bounds of each COG, with the size
  and generation its listing gives. The listing is read once per zone and
  run; a COG is opened for its bounds only when the index lacks it or the
  listing shows it changed.
- the bytes: every range GDAL reads of a COG is kept in a file
  ``<start>_<end>.bin`` and served from there to any later read of the COG,
  in this tile, the next one or a later run; only the ranges no file holds
  are fetched (concurrently, in parts of at most 8 MiB, a small read widened
  to 64 KiB, which takes in the rest of a header).

The COGs are the same files, decoded and warped by GDAL as before: only the
transport differs, so the arrays are the same, byte for byte. With a
``folder`` (``<workspace>/cache/embeddings/alphaearth/v1/cogs``) both are
kept for later runs, the bytes bounded by ``max_bytes``: past it, the files
used longest ago are removed. Without one, both go to a temporary folder
removed when the reader exits. Files go through a part file.

Layout: ``<folder>/<year>/<zone>/index.json`` and
``<folder>/<year>/<zone>/<key>/<start>_<end>.bin``, where ``key`` is a hash
of the COG's URI, size and generation (short, for the path limit of
Windows).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from ..base.files import atomic_path, write_json_atomic
from .alphaearth import (
    DEFAULT_BASE_URI,
    GCS_ANON_ENV,
    aoi_box,
    bbox_overlaps,
    cog_bounds,
    utm_zones_for_aoi,
    zone_entries,
)

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

INDEX_SCHEMA = 1
MAX_BYTES = 2e9  # the bytes kept of the COGs, all years and zones together
LOW_WATER = 0.75  # past MAX_BYTES, the oldest files go until this share of it is left
PART_BYTES = 8 * 1024 * 1024  # a range to fetch is split into parts of at most this, fetched together
MIN_FETCH = 64 * 1024  # a smaller read is widened to this (the header of a COG is read in small pieces)
FETCH_WORKERS = 8
BOUNDS_WORKERS = 32  # header opens at once, as ``catalog.alphaearth.find_intersecting_cogs``
_SPAN = re.compile(r"(\d+)_(\d+)\.bin")
_ACTIVE: ContextVar[AlphaEarthReader | None] = ContextVar("alphaearth_reader", default=None)


def active_reader() -> AlphaEarthReader | None:
    """The reader entered in this context, or None: each read then lists and fetches for itself."""
    return _ACTIVE.get()


@dataclass(frozen=True)
class Cog:
    """One COG of a zone's listing: URI, size, version tag and WGS84 bounds."""

    uri: str
    size: int
    tag: str
    bounds: tuple[float, float, float, float]


class CogBytes:
    """The bytes of one COG fetched so far: files ``<start>_<end>.bin`` in ``folder``."""

    def __init__(self, reader: AlphaEarthReader, cog: Cog, folder: Path) -> None:
        self.reader, self.cog, self.folder = reader, cog, folder
        self.spans: list[tuple[int, int]] | None = None  # sorted by start; read from the folder when None
        self._small: dict[tuple[int, int], bytes] = {}

    def forget(self) -> None:
        """Read the folder again at the next read: files may have been removed."""
        self.spans, self._small = None, {}

    def _path(self, span: tuple[int, int]) -> Path:
        return self.folder / f"{span[0]}_{span[1]}.bin"

    def _load(self) -> list[tuple[int, int]]:
        spans = []
        if self.folder.is_dir():
            for path in self.folder.iterdir():
                match = _SPAN.fullmatch(path.name)
                if match is None:
                    continue
                span = (int(match[1]), int(match[2]))
                try:
                    length = path.stat().st_size
                except OSError:
                    continue  # removed meanwhile
                if 0 <= span[0] < span[1] <= self.cog.size and length == span[1] - span[0]:
                    spans.append(span)
                else:
                    path.unlink(missing_ok=True)  # a file of another length is not this range
        self.spans = sorted(spans)
        return self.spans

    def _gaps(self, start: int, end: int, spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """The parts of ``[start, end)`` no span holds."""
        gaps, pos = [], start
        for first, last in spans:
            if last <= pos:
                continue
            if first >= end:
                break
            if first > pos:
                gaps.append((pos, first))
            pos = max(pos, last)
            if pos >= end:
                break
        if pos < end:
            gaps.append((pos, end))
        return gaps

    def _to_fetch(self, ranges: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """The parts to fetch for ``ranges``: their gaps, small ones widened, merged, split at PART_BYTES."""
        starts = sorted(first for first, _last in spans)
        wanted: list[tuple[int, int]] = []
        for start, end in ranges:
            for first, last in self._gaps(start, end, spans):
                if last - first < MIN_FETCH:
                    following = next((s for s in starts if s >= last), self.cog.size)
                    last = max(last, min(first + MIN_FETCH, following, self.cog.size))
                wanted.append((first, last))
        merged: list[list[int]] = []
        for first, last in sorted(wanted):
            if merged and first <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], last)
            else:
                merged.append([first, last])
        return [(pos, min(pos + PART_BYTES, last)) for first, last in merged for pos in range(first, last, PART_BYTES)]

    def _piece(self, span: tuple[int, int], first: int, last: int, fetched: dict[tuple[int, int], bytes],
               used: set[Path]) -> bytes:
        """Bytes ``[first, last)`` of the span's file (FileNotFoundError when another process removed it)."""
        data = fetched.get(span) or self._small.get(span)
        if data is None:
            path = self._path(span)
            if span[1] - span[0] <= MIN_FETCH:
                data = self._small[span] = path.read_bytes()
            else:
                with path.open("rb") as file:
                    file.seek(first - span[0])
                    piece = file.read(last - first)
                if len(piece) != last - first:
                    raise FileNotFoundError(path)
                used.add(path)
                return piece
            used.add(path)
        return data[first - span[0]:last - span[0]]

    def _assemble(self, start: int, end: int, spans: Sequence[tuple[int, int]],
                  fetched: dict[tuple[int, int], bytes], used: set[Path]) -> bytes:
        pieces, pos = [], start
        for span in spans:
            if span[1] <= pos:
                continue
            if span[0] > pos or pos >= end:
                break
            last = min(span[1], end)
            pieces.append(self._piece(span, pos, last, fetched, used))
            pos = last
        if pos < end:
            raise FileNotFoundError(f"{self.cog.uri} [{pos}, {end})")
        return b"".join(pieces)

    def get(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        """The bytes of each ``(offset, size)``, cut at the end of the COG; only what no file holds is fetched."""
        wanted = [(offset, min(offset + size, self.cog.size)) for offset, size in ranges]
        wanted = [(start, max(start, end)) for start, end in wanted]
        for _attempt in range(3):
            spans = self.spans if self.spans is not None else self._load()
            parts = self._to_fetch([span for span in wanted if span[1] > span[0]], spans)
            fetched = self.reader.fetch(self.cog.uri, parts)
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                for span, data in fetched.items():
                    with atomic_path(self._path(span)) as part:
                        part.write_bytes(data)
            except OSError as error:  # a full disk: this read is served from memory, a later one fetches again
                logger.warning("AlphaEarth: the bytes fetched could not be kept (%s)", error)
            self.spans = sorted({*spans, *fetched})
            used: set[Path] = set()
            try:
                found = [self._assemble(start, end, self.spans, fetched, used) for start, end in wanted]
            except FileNotFoundError:  # removed meanwhile (the bound of another run): read the folder again
                self.forget()
                continue
            self.reader.kept(used, sum(len(data) for data in fetched.values()))
            return found
        raise OSError(f"the cached bytes of {self.cog.uri} kept vanishing")


class CogFile(io.RawIOBase):
    """A COG as a Python file for GDAL (rasterio's opener): reads go through ``CogBytes``."""

    def __init__(self, store: CogBytes) -> None:
        super().__init__()
        self.store, self.pos = store, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.store.cog.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        size = self.store.cog.size - self.pos if size is None or size < 0 else size
        data = self.store.get([(self.pos, size)])[0]
        self.pos += len(data)
        return data

    def get_byte_ranges(self, offsets: list[int], sizes: list[int]) -> list[bytes]:
        return self.store.get(list(zip(offsets, sizes, strict=True)))


def _opener(store: CogBytes, key: str) -> Any:
    """The rasterio opener of one COG at ``key``, with GDAL's multi-range reads."""
    from rasterio.abc import MultiByteRangeResourceContainer  # noqa: PLC0415

    class Opener(MultiByteRangeResourceContainer):  # type: ignore[misc]
        def open(self, path: str, mode: str = "rb", **_kwds: Any) -> CogFile:
            if path != key:
                raise FileNotFoundError(path)
            return CogFile(store)

        def isfile(self, path: str) -> bool:
            return path == key

        def isdir(self, path: str) -> bool:
            return False

        def ls(self, path: str) -> list[str]:
            return []

        def mtime(self, path: str) -> int:
            return 0

        def rm(self, path: str) -> None:
            raise PermissionError(path)

        def size(self, path: str) -> int:
            if path != key:
                raise FileNotFoundError(path)
            return store.cog.size

    return Opener()


class AlphaEarthReader:
    """The AlphaEarth reads of one run (see the module): enter it around the tiles."""

    def __init__(self, folder: str | Path | None = None, *, fs: Any = None, base_uri: str = DEFAULT_BASE_URI,
                 max_bytes: float = MAX_BYTES) -> None:
        self._folder = None if folder is None else Path(folder)
        self._temporary: Path | None = None
        self._fs, self.base_uri, self.max_bytes = fs, base_uri, float(max_bytes)
        self._zones: dict[str, list[Cog]] = {}
        self._stores: dict[str, CogBytes] = {}
        self._used: int | None = None
        self._token: Token[AlphaEarthReader | None] | None = None
        self.header_opens = 0  # COG headers opened for the index
        self.fetches = 0  # ranges fetched from the bucket
        self.fetched_bytes = 0

    @property
    def fs(self) -> Any:
        if self._fs is None:
            import gcsfs  # noqa: PLC0415

            self._fs = gcsfs.GCSFileSystem(token="anon")
        return self._fs

    @property
    def folder(self) -> Path:
        if self._folder is None:
            self._temporary = self._folder = Path(tempfile.mkdtemp(prefix="sfe-alphaearth-"))
        return self._folder

    def __enter__(self) -> AlphaEarthReader:
        self._token = _ACTIVE.set(self)
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        if self._token is not None:
            _ACTIVE.reset(self._token)
            self._token = None
        if self._temporary is not None:
            shutil.rmtree(self._temporary, ignore_errors=True)
            self._temporary = self._folder = None

    def _zone(self, year: int, zone: str) -> list[Cog]:
        """The COGs of a zone in listing order, their bounds from the index or their headers."""
        zone_dir = f"{self.base_uri}/{year}/{zone}"
        if zone_dir in self._zones:
            return self._zones[zone_dir]
        listed = zone_entries(zone_dir, self.fs)
        path = self.folder / str(int(year)) / zone / "index.json"
        known = self._index(path, zone_dir)
        fresh = [uri for uri, size, tag in listed if uri not in known or known[uri][:2] != (size, tag)]
        found: dict[str, tuple[float, float, float, float]] = {}
        if fresh:
            with ThreadPoolExecutor(max_workers=min(BOUNDS_WORKERS, len(fresh))) as pool:
                found = dict(zip(fresh, pool.map(partial(cog_bounds, fs=self.fs), fresh), strict=True))
            self.header_opens += len(fresh)
        cogs = [Cog(uri, size, tag, found[uri] if uri in found else known[uri][2]) for uri, size, tag in listed]
        if fresh and cogs:
            write_json_atomic(path, {"schema": INDEX_SCHEMA, "zone_dir": zone_dir, "cogs": [
                {"uri": cog.uri, "size": cog.size, "tag": cog.tag, "bounds": list(cog.bounds)} for cog in cogs]})
        self._zones[zone_dir] = cogs
        return cogs

    @staticmethod
    def _index(path: Path, zone_dir: str) -> dict[str, tuple[int, str, tuple[float, float, float, float]]]:
        """The COGs an earlier read indexed for ``zone_dir``; empty when there is no index or it cannot be read."""
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored.get("schema") != INDEX_SCHEMA or stored.get("zone_dir") != zone_dir:
                return {}
            return {str(item["uri"]): (int(item["size"]), str(item["tag"]),
                                       (float(item["bounds"][0]), float(item["bounds"][1]),
                                        float(item["bounds"][2]), float(item["bounds"][3])))
                    for item in stored["cogs"]}
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            return {}

    def cogs(self, aoi: gpd.GeoDataFrame, year: int) -> list[str]:
        """The COG URIs whose bounds intersect the AOI, as ``catalog.alphaearth.find_intersecting_cogs`` gives them."""
        import rasterio  # noqa: PLC0415

        box = aoi_box(aoi, year)
        hits: list[str] = []
        with rasterio.Env(**GCS_ANON_ENV):
            for zone in utm_zones_for_aoi(aoi):
                cogs = self._zone(year, zone)
                if not cogs:
                    logger.info("AlphaEarth: no tiles for %s/%s", year, zone)
                    continue
                hits.extend(cog.uri for cog in cogs if bbox_overlaps(cog.bounds, box))
        return hits

    def _store(self, uri: str) -> CogBytes:
        if uri not in self._stores:
            parts = uri.split("/")
            cog = next((cog for cogs in self._zones.values() for cog in cogs if cog.uri == uri), None)
            if cog is None or len(parts) < 3:
                raise KeyError(f"{uri} is not a COG this reader listed")
            if cog.size <= 0:  # a listing without sizes
                cog = Cog(cog.uri, int(self.fs.size(uri)), cog.tag, cog.bounds)
            key = hashlib.sha256(f"{uri}\n{cog.size}\n{cog.tag}".encode()).hexdigest()[:16]
            self._stores[uri] = CogBytes(self, cog, self.folder / parts[-3] / parts[-2] / key)
        return self._stores[uri]

    def open(self, uri: str) -> Any:
        """The COG at ``uri`` (one ``cogs`` gave) as a rasterio dataset whose reads go through the kept bytes."""
        import rasterio  # noqa: PLC0415

        store = self._store(uri)
        key = uri.split("://", 1)[-1]
        with rasterio.Env(**GCS_ANON_ENV):
            return rasterio.open(key, opener=_opener(store, key))

    def fetch(self, uri: str, parts: Sequence[tuple[int, int]]) -> dict[tuple[int, int], bytes]:
        """Bytes ``[start, end)`` of each part of ``uri`` from the bucket, together."""
        if not parts:
            return {}

        def one(part: tuple[int, int]) -> bytes:
            data = bytes(self.fs.cat_file(uri, start=part[0], end=part[1]))
            if len(data) != part[1] - part[0]:
                raise OSError(f"{uri}: {len(data)} bytes of [{part[0]}, {part[1]})")
            return data

        workers = min(FETCH_WORKERS, len(parts))
        if workers == 1:
            found = [one(parts[0])]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                found = list(pool.map(one, parts))
        self.fetches += len(parts)
        self.fetched_bytes += sum(len(data) for data in found)
        return dict(zip(parts, found, strict=True))

    def _files(self) -> Iterator[tuple[float, int, str]]:
        """Last use, size and path of every file of kept bytes (one another run removes meanwhile is left out)."""
        for cog_folder in self.folder.glob("*/*/*"):
            if cog_folder.is_dir():
                with os.scandir(cog_folder) as entries:
                    for entry in entries:
                        if not _SPAN.fullmatch(entry.name):
                            continue
                        try:
                            found = entry.stat()
                        except OSError:
                            continue
                        yield found.st_mtime, found.st_size, entry.path

    def kept(self, used: set[Path], added: int) -> None:
        """Mark the files a read used as recent, count the bytes it added, keep the folder under ``max_bytes``."""
        for path in used:
            with contextlib.suppress(OSError):  # removed by another run meanwhile
                os.utime(path)
        if self._used is None:
            self._used = sum(size for _mtime, size, _path in self._files())
        else:
            self._used += added
        if self._used > self.max_bytes:
            self._trim()

    def _trim(self) -> None:
        """Remove the files used longest ago until LOW_WATER of ``max_bytes`` is left."""
        files = sorted(self._files())
        total = sum(size for _mtime, size, _path in files)
        for _mtime, size, path in files:
            if total <= LOW_WATER * self.max_bytes:
                break
            Path(path).unlink(missing_ok=True)
            total -= size
        self._used = total
        for store in self._stores.values():
            store.forget()


__all__ = ["MAX_BYTES", "AlphaEarthReader", "Cog", "CogBytes", "CogFile", "active_reader"]
