"""Downloads through the registry (T8) and the disk budget (T9), against a tile server on this machine only."""

from __future__ import annotations

import gc
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from structure_from_embeddings.base.errors import Cancelled, ResourceError
from structure_from_embeddings.catalog.budget import GB, Budget, check_download_cap
from structure_from_embeddings.catalog.fetch import (
    INDEX_FILE,
    Fetcher,
    read_records,
    store_folder,
)
from structure_from_embeddings.catalog.indexes import Tile
from structure_from_embeddings.catalog.providers import parse_entry, shipped_folder
from structure_from_embeddings.catalog.verify import verify_cloud

from .clouds import write_cloud
from .ftp_server import FtpServer, serving_ftp
from .tile_server import TileServer, serving

requests = pytest.importorskip("requests")
pytest.importorskip("laspy")
BOUNDS = (1000.0, 2000.0, 2000.0, 3000.0)


@pytest.fixture(scope="module")
def cloud(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = write_cloud(tmp_path_factory.mktemp("cloud") / "a.laz", BOUNDS[0], BOUNDS[1], points=30_000)
    return path.read_bytes()


@pytest.fixture
def server(cloud: bytes) -> Iterator[TileServer]:
    with serving({f"t{i}.laz": cloud for i in range(8)}) as served:
        yield served


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunks small enough for a dropped connection of these small files to leave bytes behind."""
    from structure_from_embeddings.catalog import fetch

    monkeypatch.setattr(fetch, "CHUNK", 4096)


@pytest.fixture
def session() -> Iterator[Any]:
    made = requests.Session()
    try:
        yield made
    finally:
        made.close()


def _provider(**limits: Any) -> Any:
    raw = yaml.safe_load((shipped_folder() / "es-navarra.yaml").read_text(encoding="utf-8"))
    raw["limits"] = {"parallel": 1, "retries": 3, "timeout_s": 30, **limits}
    return parse_entry(raw, shipped_folder() / "es-navarra.yaml")


def _tile(server: TileServer, path: str, **extra: Any) -> Tile:
    return Tile(name=path.rsplit("/", 1)[-1], source=server.url(path), bounds=BOUNDS, survey="2024", **extra)


def _fetcher(tmp_path: Path, session: Any, provider: Any = None, **kwargs: Any) -> tuple[Fetcher, list[float]]:
    waits: list[float] = []
    fetcher = Fetcher(provider or _provider(), tmp_path / "ws", session=session, sleep=waits.append,
                      jitter=lambda low, high: 0.5, **kwargs)
    return fetcher, waits


def test_an_interrupted_transfer_resumes_with_range_in_a_later_run(tmp_path: Path, server: TileServer, session: Any,
                                                                   cloud: bytes) -> None:
    tile = _tile(server, "ranged/t0.laz")
    first, _waits = _fetcher(tmp_path, session, _provider(retries=0))
    stopped = first.fetch_one(tile)
    assert stopped.status == "failed" and f"of {len(cloud):,} bytes" in stopped.error
    part = first.path(tile).with_name("t0.laz.part")
    kept = part.stat().st_size
    assert 0 < kept <= len(cloud) // 2 and stopped.downloaded == kept  # kept for the rerun
    again, waits = _fetcher(tmp_path, session)
    result = again.fetch_one(tile)
    assert result.status == "ok" and result.sha256 == hashlib.sha256(cloud).hexdigest()
    assert server.requests[-1] == ("/ranged/t0.laz", f"bytes={kept}-")
    assert result.downloaded == len(cloud) - kept and waits == [] and not part.exists()
    record = read_records(store_folder(tmp_path / "ws", again.provider, "2024"))["t0.laz"]
    assert (record["status"], record["bytes"], record["sha256"]) == ("ok", len(cloud), result.sha256)
    assert record["url"] == tile.source and record["date"]


def test_without_range_support_the_transfer_starts_again(tmp_path: Path, server: TileServer, session: Any,
                                                         cloud: bytes) -> None:
    fetcher, waits = _fetcher(tmp_path, session)
    result = fetcher.fetch_one(_tile(server, "plain/t1.laz"))
    assert result.status == "ok" and result.sha256 == hashlib.sha256(cloud).hexdigest()
    assert [r for r in server.requests] == [("/plain/t1.laz", None)] * 2 and waits == [2.5]  # 2 s plus the jitter
    assert result.attempts == 2 and len(cloud) < result.downloaded <= len(cloud) + len(cloud) // 2


def test_a_truncated_laz_is_fetched_again(tmp_path: Path, server: TileServer, session: Any, cloud: bytes) -> None:
    logged: list[str] = []
    fetcher, _waits = _fetcher(tmp_path, session, log=logged.append)
    result = fetcher.fetch_one(_tile(server, "cut/t2.laz"))
    assert result.status == "ok" and result.sha256 == hashlib.sha256(cloud).hexdigest()
    assert server.counts["/cut/t2.laz"] == 2 and "chunk table lies beyond its end" in logged[0]


def test_retry_after_is_honoured_and_a_404_is_recorded(tmp_path: Path, server: TileServer, session: Any) -> None:
    fetcher, waits = _fetcher(tmp_path, session)
    assert fetcher.fetch_one(_tile(server, "busy/t3.laz")).status == "ok" and waits == [3.0]
    missing = fetcher.fetch_one(_tile(server, "missing/t4.laz"))
    assert missing.status == "failed" and missing.error.startswith("HTTP 404") and missing.attempts == 1
    assert server.counts["/missing/t4.laz"] == 1  # no retry
    lines = (store_folder(tmp_path / "ws", fetcher.provider, "2024") / INDEX_FILE).read_text(encoding="utf-8")
    failed = [json.loads(line) for line in lines.splitlines() if '"failed"' in line]
    assert failed[0]["name"] == "t4.laz" and failed[0]["error"].startswith("HTTP 404")


def test_the_parallel_cap_holds_and_a_second_fetch_keeps_the_store(tmp_path: Path, server: TileServer,
                                                                    session: Any) -> None:
    tiles = [_tile(server, f"slow/t{i}.laz") for i in range(6)]
    seen: list[tuple[int, int]] = []
    fetcher, _waits = _fetcher(tmp_path, session, _provider(parallel=2))
    report = fetcher.fetch(tiles, progress=lambda done, total, text: seen.append((done, total)))
    assert [r.status for r in report.results] == ["ok"] * 6 and server.peak == 2
    assert seen[-1] == (6, 6) and report.downloaded_bytes > 0
    calls = len(server.requests)
    again = _fetcher(tmp_path, session, _provider(parallel=2))[0].fetch(tiles)
    assert [r.status for r in again.results] == ["kept"] * 6 and len(server.requests) == calls
    assert again.downloaded_bytes == 0


def test_a_stored_file_without_a_record_is_checked_and_a_wrong_one_fetched_again(
        tmp_path: Path, server: TileServer, session: Any, cloud: bytes) -> None:
    fetcher, _waits = _fetcher(tmp_path, session)
    tile = _tile(server, "full/t5.laz")
    path = fetcher.path(tile)
    path.parent.mkdir(parents=True)
    path.write_bytes(cloud)
    assert fetcher.fetch_one(tile).status == "kept" and server.requests == []
    path.write_bytes(cloud[:1000])  # changed since its record: fetched again
    assert fetcher.fetch_one(tile).status == "ok" and path.read_bytes() == cloud
    changed = bytearray(cloud)
    changed[-20] ^= 0xFF  # the same size, another sha256 than its record: fetched again, not kept
    path.write_bytes(bytes(changed))
    assert fetcher.fetch_one(tile).status == "ok" and path.read_bytes() == cloud
    assert server.counts["/full/t5.laz"] == 2


def test_a_checksum_of_the_index_is_checked(tmp_path: Path, server: TileServer, session: Any, cloud: bytes) -> None:
    fetcher, waits = _fetcher(tmp_path, session, _provider(retries=1))
    wrong = fetcher.fetch_one(_tile(server, "full/t6.laz", sha256="0" * 64))
    assert wrong.status == "failed" and "sha256 is not the one the index gives" in wrong.error and len(waits) == 1
    good = fetcher.fetch_one(_tile(server, "full/t6.laz", sha256=hashlib.sha256(cloud).hexdigest(), bytes=len(cloud)))
    assert good.status == "ok"


def test_the_checks_of_a_downloaded_file(tmp_path: Path, cloud: bytes) -> None:
    path = tmp_path / "x.laz"
    path.write_bytes(cloud)
    tile = Tile("x.laz", "u", BOUNDS, "s")
    assert verify_cloud(path, tile) is None
    assert verify_cloud(path, tile, length=len(cloud) + 1).startswith(f"{len(cloud):,} bytes where the server")
    assert "lie outside the tile" in str(verify_cloud(path, Tile("x.laz", "u", (9e5, 9e5, 9.1e5, 9.1e5), "s")))
    copc = tmp_path / "x.copc.laz"
    copc.write_bytes(cloud)
    assert verify_cloud(copc, tile) == "it has no COPC VLR"
    path.write_bytes(b"<html>login</html>")
    assert "not a readable LAS/LAZ file" in str(verify_cloud(path, tile))
    las = write_cloud(tmp_path / "y.las", BOUNDS[0], BOUNDS[1], points=500)
    las.write_bytes(las.read_bytes()[:-100])
    assert "before its last point" in str(verify_cloud(las, tile))


def test_the_tiles_of_unknown_size_are_named_until_they_are_in_the_store(tmp_path: Path, server: TileServer,
                                                                          session: Any) -> None:
    """es-navarra gives no size (no bytes in its lists, bytes_per_km2 still to be measured): need_bytes counts such
    a tile as 0, so the batch must say how many it could not count (validation B11)."""
    provider = _provider()
    assert provider.bytes_per_km2 is None
    fetcher, _waits = _fetcher(tmp_path, session, provider)
    unknown, sized = _tile(server, "full/t1.laz"), _tile(server, "full/t2.laz", bytes=1234)
    assert fetcher.need_bytes([unknown, sized]) == 1234
    assert fetcher.unknown_sizes([unknown, sized]) == [unknown]
    assert fetcher.fetch_one(unknown).status == "ok"
    assert fetcher.unknown_sizes([unknown, sized]) == []  # in the store: nothing left to count


def test_an_address_used_once_is_asked_for_again_and_the_transfer_resumes(tmp_path: Path, server: TileServer,
                                                                          session: Any, cloud: bytes) -> None:
    """The DGT search gives download addresses that work once: a transfer that stopped part way, in this run or in
    a later one (from the cached index), gets a new address of its tile and resumes there (validation B11)."""
    asked: list[str] = []
    logins: list[int] = []

    def fresh_source(tile: Tile, current: Any) -> str:
        asked.append(tile.name)
        assert current is session  # the session of the fetcher, after a new login the new one
        return server.url(f"once/t6.laz?token={len(asked) + 1}")

    def relogin() -> Any:
        logins.append(1)
        return session

    tile = Tile("t6.laz", server.url("once/t6.laz?token=1"), BOUNDS, "2024")
    fetcher, _waits = _fetcher(tmp_path, session, relogin=relogin, fresh_source=fresh_source)
    result = fetcher.fetch_one(tile)
    assert result.status == "ok", result.error
    assert result.sha256 == hashlib.sha256(cloud).hexdigest() and result.bytes == len(cloud)
    (first, _none), (again, ranged), (new, resumed) = server.requests
    assert first == again == "/once/t6.laz?token=1" and _none is None and ranged == resumed
    assert new == "/once/t6.laz?token=2" and resumed is not None and resumed.startswith("bytes=")
    assert asked == ["t6.laz"] and logins == []  # a used address is not a refused login
    # a later run: the cached index still gives an address used already, and a part file is left
    later, _waits = _fetcher(tmp_path / "later", session, relogin=relogin, fresh_source=fresh_source)
    stale = Tile(tile.name, server.url("once/t6.laz?token=2"), BOUNDS, "2024")
    later_part = later.path(stale).with_name("t6.laz.part")
    later_part.parent.mkdir(parents=True)
    later_part.write_bytes(cloud[: len(cloud) // 3])
    (later_part.parent / "t6.laz.part.json").write_text(
        json.dumps({"name": "t6.laz", "accept_ranges": True, "length": len(cloud), "etag": None}), encoding="utf-8")
    assert later.fetch_one(stale).status == "ok" and asked == ["t6.laz", "t6.laz"]
    assert server.requests[-1] == ("/once/t6.laz?token=3", f"bytes={len(cloud) // 3}-")


def test_local_files_are_read_in_place_and_never_deleted(tmp_path: Path, cloud: bytes) -> None:
    raw = yaml.safe_load((shipped_folder() / "es-navarra.yaml").read_text(encoding="utf-8"))
    raw.update(access={"type": "local", "test": "folder"}, coverage="from-index", id="local-mine", priority=100,
               surveys=[{"id": "local", "years": [2023, 2023],
                         "index": {"kind": "folder", "path": str(tmp_path), "tiles": "x.gpkg"}}])
    provider = parse_entry(raw, tmp_path / "local-mine.yaml")
    own = tmp_path / "own.laz"
    own.write_bytes(cloud)
    fetcher = Fetcher(provider, tmp_path / "ws", session=SimpleNamespace())
    report = fetcher.fetch([Tile("own.laz", str(own), BOUNDS, "local")])
    assert [r.status for r in report.results] == ["local"] and report.results[0].path == own
    assert fetcher.release(report.results) == 0 and own.read_bytes() == cloud and not (tmp_path / "ws").exists()


def test_downloads_are_released_unless_kept_and_refetched_once(tmp_path: Path, server: TileServer,
                                                               session: Any) -> None:
    fetcher, _waits = _fetcher(tmp_path, session)
    results = fetcher.fetch([_tile(server, "full/t7.laz")]).results
    assert fetcher.release(results, keep=True) == 0 and results[0].path.is_file()  # type: ignore[union-attr]
    assert fetcher.release(results) > 0 and not results[0].path.exists()  # type: ignore[union-attr]
    again = fetcher.refetch(_tile(server, "full/t7.laz"))
    assert again.status == "ok" and server.counts["/full/t7.laz"] == 2


def test_a_cancel_at_a_tile_boundary_makes_no_request(tmp_path: Path, server: TileServer, session: Any) -> None:
    def check() -> None:
        raise Cancelled("cancelled")

    fetcher, _waits = _fetcher(tmp_path, session, check=check)
    with pytest.raises(Cancelled):
        fetcher.fetch([_tile(server, "full/t0.laz")])
    assert server.requests == []


def test_a_cancel_during_a_transfer_keeps_the_part_and_the_rerun_resumes_it(
        tmp_path: Path, server: TileServer, session: Any, cloud: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.catalog import fetch

    monkeypatch.setattr(fetch, "CHECK_SECONDS", 0.0)  # the transfer checks for a cancel after every chunk
    calls: list[int] = []

    def check() -> None:
        calls.append(1)
        if len(calls) >= 4:  # a few chunks into the transfer
            raise Cancelled("cancelled")

    tile = _tile(server, "full/t0.laz")
    first, _waits = _fetcher(tmp_path, session, check=check)
    with pytest.raises(Cancelled):
        first.fetch([tile])
    path = first.path(tile)
    part = path.with_name("t0.laz.part")
    kept = part.stat().st_size
    assert 0 < kept < len(cloud) and part.with_name("t0.laz.part.json").is_file() and not path.exists()
    assert server.requests == [("/full/t0.laz", None)]
    again, waits = _fetcher(tmp_path, session)
    result = again.fetch_one(tile)
    assert result.status == "ok" and result.sha256 == hashlib.sha256(cloud).hexdigest()
    assert server.requests[1:] == [("/full/t0.laz", f"bytes={kept}-")]
    assert result.downloaded == len(cloud) - kept and waits == [] and not part.exists()


def _cancelled_by_its_first_wait(tmp_path: Path, session: Any) -> tuple[Fetcher, list[float]]:
    """A Fetcher whose run is cancelled during its first wait; the waits it asks for."""
    asked = threading.Event()
    waits: list[float] = []

    def check() -> None:
        if asked.is_set():
            raise Cancelled("cancelled")

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        asked.set()

    fetcher = Fetcher(_provider(), tmp_path / "ws", session=session, sleep=sleep, jitter=lambda low, high: 0.5,
                      check=check)
    return fetcher, waits


def test_a_long_retry_after_is_waited_in_slices_of_5_s(tmp_path: Path, server: TileServer, session: Any) -> None:
    server.retry_after = "12"
    fetcher, waits = _fetcher(tmp_path, session)
    assert fetcher.fetch_one(_tile(server, "busy/t3.laz")).status == "ok" and waits == [5.0, 5.0, 2.0]


def test_a_cancel_during_a_retry_after_wait_stops_before_the_next_request(tmp_path: Path, server: TileServer,
                                                                          session: Any) -> None:
    server.retry_after = "600"
    fetcher, waits = _cancelled_by_its_first_wait(tmp_path, session)
    with pytest.raises(Cancelled):
        fetcher.fetch([_tile(server, "busy/t3.laz")])
    assert waits == [5.0] and server.requests == [("/busy/t3.laz", None)]  # one slice of the 600 s, no new request


def test_a_cancel_during_the_wait_after_a_dropped_transfer_keeps_the_part(tmp_path: Path, server: TileServer,
                                                                          session: Any, cloud: bytes) -> None:
    fetcher, waits = _cancelled_by_its_first_wait(tmp_path, session)
    tile = _tile(server, "ranged/t0.laz")
    with pytest.raises(Cancelled):
        fetcher.fetch([tile])
    part = fetcher.path(tile).with_name("t0.laz.part")
    assert waits == [2.5] and server.requests == [("/ranged/t0.laz", None)]
    assert 0 < part.stat().st_size < len(cloud) and part.with_name("t0.laz.part.json").is_file()


def test_a_batch_that_stops_does_not_wait_out_a_retry(tmp_path: Path, server: TileServer, session: Any) -> None:
    server.retry_after = "600"  # 120 slices of 5 s, each 0.05 s here
    waits: list[float] = []
    waiting = threading.Event()

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        waiting.set()
        time.sleep(0.05)

    def progress(done: int, total: int, text: str) -> None:
        # the other tile finished; the caller stops once the busy one waits out its 429, never before
        assert waiting.wait(20), "the busy tile never waited for its retry"
        raise RuntimeError("the caller stops")

    fetcher = Fetcher(_provider(parallel=2), tmp_path / "ws", session=session, sleep=sleep,
                      jitter=lambda low, high: 0.5)
    with pytest.raises(RuntimeError, match="the caller stops"):
        fetcher.fetch([_tile(server, "busy/t3.laz"), _tile(server, "full/t1.laz")], progress=progress)
    assert server.counts["/busy/t3.laz"] == 1 and 0 < len(waits) < 120


# ---------------------------------------------------------------------- tiles on an FTP server (es-euskadi)


@pytest.fixture
def ftp(cloud: bytes) -> Iterator[FtpServer]:
    with serving_ftp({f"t{i}.laz": cloud for i in range(4)}) as served:
        yield served


def _ftp_tile(server: FtpServer, path: str) -> Tile:
    return Tile(name=path.rsplit("/", 1)[-1], source=server.url(path), bounds=BOUNDS, survey="2017")


def test_an_ftp_tile_is_fetched_whole_verified_and_recorded(tmp_path: Path, ftp: FtpServer, cloud: bytes) -> None:
    fetcher, waits = _fetcher(tmp_path, SimpleNamespace())  # an FTP tile never uses the requests session
    tile = _ftp_tile(ftp, "full/t0.laz")
    result = fetcher.fetch_one(tile)
    assert result.status == "ok" and result.attempts == 1 and waits == []
    assert result.sha256 == hashlib.sha256(cloud).hexdigest() and result.downloaded == len(cloud)
    path = fetcher.path(tile)
    assert path.read_bytes() == cloud and not path.with_name("t0.laz.part").exists()
    record = read_records(store_folder(tmp_path / "ws", fetcher.provider, "2017"))["t0.laz"]
    assert (record["status"], record["bytes"], record["sha256"], record["url"]) == ("ok", len(cloud), result.sha256,
                                                                                    tile.source)
    assert ftp.retrieved == {"/full/t0.laz": 1} and "PASS ***" in ftp.commands
    assert fetcher.fetch_one(tile).status == "kept" and ftp.retrieved == {"/full/t0.laz": 1}


def test_an_ftp_550_fails_the_tile_at_once_and_is_recorded(tmp_path: Path, ftp: FtpServer) -> None:
    fetcher, waits = _fetcher(tmp_path, SimpleNamespace())
    missing = fetcher.fetch_one(_ftp_tile(ftp, "full/absent.laz"))
    assert missing.status == "failed" and missing.attempts == 1 and waits == []  # no retry
    assert missing.error.startswith("FTP 550: the tile is not served")
    assert [c for c in ftp.commands if c.startswith("RETR")] == ["RETR absent.laz"]
    failed = read_records(store_folder(tmp_path / "ws", fetcher.provider, "2017"))["absent.laz"]
    assert failed["status"] == "failed" and failed["error"].startswith("FTP 550") and failed["attempts"] == 1
    gc.collect()  # urllib leaves the control connection of a refused file open: an unclosed socket fails here


def test_an_ftp_transfer_reset_half_way_is_fetched_again(tmp_path: Path, ftp: FtpServer, cloud: bytes) -> None:
    logged: list[str] = []
    fetcher, waits = _fetcher(tmp_path, SimpleNamespace(), log=logged.append)
    result = fetcher.fetch_one(_ftp_tile(ftp, "drop/t1.laz"))
    assert result.status == "ok" and result.attempts == 2 and waits == [2.5]  # retried after 2 s plus the jitter
    assert result.sha256 == hashlib.sha256(cloud).hexdigest() and ftp.retrieved == {"/drop/t1.laz": 2}
    assert not logged  # the read raised: a retry of the transfer, not a file that failed its checks


def test_a_cancel_during_an_ftp_transfer_stops_it_without_a_file(tmp_path: Path, ftp: FtpServer, cloud: bytes,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.catalog import fetch

    monkeypatch.setattr(fetch, "CHECK_SECONDS", 0.0)  # the transfer checks for a cancel after every chunk
    calls: list[int] = []

    def check() -> None:
        calls.append(1)
        if len(calls) >= 4:  # a few chunks into the transfer
            raise Cancelled("cancelled")

    tile = _ftp_tile(ftp, "full/t2.laz")
    fetcher, _waits = _fetcher(tmp_path, SimpleNamespace(), check=check)
    with pytest.raises(Cancelled):
        fetcher.fetch([tile])
    path = fetcher.path(tile)
    assert not path.exists() and 0 < path.with_name("t2.laz.part").stat().st_size < len(cloud)
    assert ftp.retrieved == {"/full/t2.laz": 1}
    assert "ok" not in {r.get("status") for r in read_records(path.parent).values()}


# ---------------------------------------------------------------------- the disk budget (T9)


def _usage(free: list[float]) -> Any:
    """A disk_usage whose free space is the next value of ``free`` at each call (the last one repeats)."""
    def usage(folder: str) -> Any:
        value = free.pop(0) if len(free) > 1 else free[0]
        return SimpleNamespace(total=1e12, used=0.0, free=value)

    return usage


def test_the_disk_is_refused_before_the_first_byte_with_the_numbers(tmp_path: Path, server: TileServer,
                                                                    session: Any) -> None:
    """Two tiles of 3 GB (as the index gives them; nothing is fetched) and 4 GB free above the reserve."""
    budget = Budget(reserve_gb=20.0, usage=_usage([24 * GB]))
    fetcher, _waits = _fetcher(tmp_path, session, budget=budget)
    tiles = [_tile(server, f"full/t{i}.laz", bytes=int(3 * GB)) for i in (1, 2)]
    drive = Budget.drive(store_folder(tmp_path / "ws", fetcher.provider, "2024"))
    with pytest.raises(ResourceError) as found:
        fetcher.fetch(tiles)
    assert str(found.value).startswith(f"Disk: 6.0 GB needed on {drive}, 4.0 GB free above the reserve of 20 GB: ")
    assert found.value.exit_code == 4 and server.requests == []


def test_a_shortfall_part_way_stops_the_batch_and_the_rerun_resumes(tmp_path: Path, server: TileServer,
                                                                    session: Any, cloud: bytes) -> None:
    tiles = [_tile(server, f"full/t{i}.laz", bytes=len(cloud)) for i in (1, 2, 3)]
    budget = Budget(reserve_gb=1.0, usage=_usage([2 * GB, 2 * GB, 1 * GB]))  # the disk fills after the first file
    fetcher, _waits = _fetcher(tmp_path, session, budget=budget)
    report = fetcher.fetch(tiles)
    assert [r.status for r in report.results] == ["ok", "stopped", "stopped"] and report.stopped == "disk"
    assert report.detail.startswith("Disk: ") and "run again to resume" in report.detail
    rerun = _fetcher(tmp_path, session, budget=Budget(reserve_gb=1.0, usage=_usage([2 * GB])))[0].fetch(tiles)
    assert [r.status for r in rerun.results] == ["kept", "ok", "ok"] and rerun.stopped is None


def test_the_download_cap() -> None:
    check_download_cap(19.9 * GB, 20.0)
    check_download_cap(31 * GB, 20.0, allowed=True)
    check_download_cap(31 * GB, None)
    with pytest.raises(ResourceError, match="31.0 GB to download is above the 20 GB budget: raise --max-download-gb"):
        check_download_cap(31 * GB, 20.0)
