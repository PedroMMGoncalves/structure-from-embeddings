"""A batch of provider landscapes: tiles, budget, prefetch, decode refetch, retention (``data.provider_build``)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("laspy")

from structure_from_embeddings.base.errors import Cancelled, ConfigError, ResourceError  # noqa: E402
from structure_from_embeddings.catalog.fetch import Fetched, FetchReport  # noqa: E402
from structure_from_embeddings.catalog.indexes import Tile  # noqa: E402
from structure_from_embeddings.catalog.providers import parse_entry  # noqa: E402
from structure_from_embeddings.data import point_targets, provider_build  # noqa: E402
from structure_from_embeddings.data.landscapes import Landscape  # noqa: E402
from structure_from_embeddings.data.provider_build import Batch, write_status  # noqa: E402

from ..lidar.scene import write_scene  # noqa: E402

ENTRY = {
    "schema": 1, "id": "xx-test", "name": "A test survey", "country": "XX", "priority": 10, "verified": False,
    "coverage": "coverage.geojson", "access": {"type": "direct", "test": "head"}, "crs": "EPSG:3763",
    "grid_crs": "EPSG:3763", "format": "laz", "classification": {"ground": [2], "exclude": [7, 18]},
    "year_from": "survey", "tile": {"size_m": [300, 300], "naming": {"pattern": "t_{x}_{y}.laz", "unit_m": 1, "corner": "lower-left"}},
    "surveys": [{"id": "s1", "years": [2023, 2023], "index": {"kind": "file", "url": "https://example.invalid/l"}}],
    "licence": {"name": "test data", "attribution": "Nobody"},
}


def _landscape(name: str, west: float, south: float, east: float, north: float, year: int = 2023,
               year_from: str = "survey") -> Landscape:
    shape = f"POLYGON (({west} {south}, {east} {south}, {east} {north}, {west} {north}, {west} {south}))"
    return Landscape(name, name, year, (-8.2, 39.6, -8.1, 39.7), crs="EPSG:3763", source="provider",
                     provider="xx-test", survey="s1", shape=shape, year_from=year_from)


class FakeFetcher:
    """Copies the scene's files into a store as a download would, and records what it is asked.

    As the real fetcher, it keeps a file already in the store with the bytes
    of its source, and calls the batch's cancel check before each tile.
    ``downloads`` lists the files it copied; ``second`` is called when the
    fetch of the second landscape starts.
    """

    events: list[tuple[str, tuple[str, ...], str]] = []
    downloads: list[str] = []
    corrupt: set[str] = set()
    second: Callable[[], None] | None = None
    full_disk: set[int] = set()  # the fetches (0 the first) that find the disk full before their first file

    def __init__(self, provider, workspace, *, check: Callable[[], None] | None = None, **kwargs) -> None:
        self.provider, self.store = provider, Path(workspace) / "lidar" / provider.id / "s1"
        self.check = check

    def need_bytes(self, tiles) -> int:
        return sum(int(t.bytes or 0) for t in tiles if not (self.store / t.name).is_file())

    def unknown_sizes(self, tiles) -> list[Tile]:
        return [t for t in tiles if t.bytes is None and not (self.store / t.name).is_file()]

    def _copy(self, tile: Tile, *, damaged: bool = False) -> Fetched:
        self.store.mkdir(parents=True, exist_ok=True)
        target = self.store / tile.name
        if damaged:
            data = Path(tile.source).read_bytes()
            target.write_bytes(data[: len(data) // 2])
        else:
            shutil.copy(tile.source, target)
        FakeFetcher.downloads.append(tile.name)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return Fetched(tile, "ok", target, target.stat().st_size, digest, downloaded=target.stat().st_size)

    def _one(self, tile: Tile) -> Fetched:
        if self.check is not None:
            self.check()
        target = self.store / tile.name
        if target.is_file() and target.read_bytes() == Path(tile.source).read_bytes():
            return Fetched(tile, "kept", target, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())
        return self._copy(tile, damaged=tile.name in self.corrupt)

    def fetch(self, tiles, *, extra_bytes: float = 0.0, progress=None) -> FetchReport:
        names = tuple(t.name for t in tiles)
        if FakeFetcher.second is not None and len(self.events) == 1:
            FakeFetcher.second()
        number = sum(1 for event in self.events if event[0] == "fetch")
        self.events.append(("fetch", names, threading.current_thread().name))
        if number in FakeFetcher.full_disk:  # as Fetcher.fetch_one when Budget.claim fails: nothing fetched
            detail = "Disk: 0.1 GB needed on X: for t.laz, 0.0 GB free above the reserve: free space and run again"
            return FetchReport([Fetched(t, "stopped", error=detail) for t in tiles], "disk", detail)
        return FetchReport([self._one(t) for t in tiles])

    def refetch(self, tile: Tile) -> Fetched:
        self.events.append(("refetch", (tile.name,), threading.current_thread().name))
        self.corrupt.discard(tile.name)
        return self._copy(tile)

    def release(self, results, *, keep: bool = False) -> int:
        names = tuple(sorted(r.tile.name for r in results))
        self.events.append(("release", names, "keep" if keep else ""))
        freed = 0
        for result in results:
            if not keep and result.path is not None and result.path.is_file():
                freed += result.path.stat().st_size
                result.path.unlink()
        return freed


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    return _setup(tmp_path, monkeypatch)


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, date: dt.date = dt.date(2023, 7, 10),
           years: tuple[int, int] = (2023, 2023), canopy_class: int = 5) -> SimpleNamespace:
    """The scene served as four tiles of the survey s1 of ``years``, its points flown on ``date``."""
    files = write_scene(tmp_path / "served", date=date, canopy_class=canopy_class)
    tiles = []
    for path in files:
        _t, x0, y0 = path.stem.split("_")
        tiles.append(Tile(path.name, str(path), (float(x0), float(y0), float(x0) + 300.0, float(y0) + 300.0), "s1",
                          bytes=path.stat().st_size))
    monkeypatch.setattr(provider_build, "find_tiles", lambda *args, **kwargs: list(tiles))
    FakeFetcher.events, FakeFetcher.downloads, FakeFetcher.corrupt, FakeFetcher.second = [], [], set(), None
    FakeFetcher.full_disk = set()

    def embedding_table(rows, cols, **kwargs):
        return pd.DataFrame({"ae_00": np.asarray(rows) * 1.0, "te_000": np.asarray(cols) * 1.0})

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    survey = {**ENTRY["surveys"][0], "years": list(years)}
    provider = parse_entry({**ENTRY, "surveys": [survey]}, tmp_path / "xx-test.yaml", origin="user")
    usage = SimpleNamespace(free=10**12)

    def batch(**options) -> Batch:
        settings = {"session_for": lambda *a, **k: object(), "make_fetcher": FakeFetcher,
                    "usage": lambda folder: usage, "log": lambda text: None, **options}
        return Batch(tmp_path / "data", tmp_path / "ws", [provider], **settings)

    return SimpleNamespace(tmp=tmp_path, tiles=tiles, batch=batch, usage=usage)


A = (800.0, 5680.0, 1320.0, 6200.0)  # the whole scene: four tiles
B = (1080.0, 5680.0, 1320.0, 5920.0)  # one tile, shared with A


def test_two_landscapes_are_fetched_one_ahead_gridded_and_released(setup) -> None:
    hold, held = threading.Event(), threading.Event()

    def second() -> None:  # the second landscape's fetch waits for the first's gridding
        assert hold.wait(20), "the first landscape was not gridded while the second was fetched"
        held.set()

    FakeFetcher.second = second
    original = provider_build.build_from_points

    def build(landscape, *args, **kwargs):
        if landscape.name == "a":
            hold.set()
            assert held.wait(20), "the second landscape was not fetched while the first was gridded"
        return original(landscape, *args, **kwargs)

    provider_build.build_from_points = build
    try:
        report = setup.batch(keep=False).run([_landscape("a", *A), _landscape("b", *B)])
    finally:
        provider_build.build_from_points = original
    assert [item.status for item in report.planned] == ["built", "built"]
    fetches = [e for e in FakeFetcher.events if e[0] == "fetch"]
    assert [len(names) for _kind, names, _thread in fetches] == [4, 1]
    assert all(thread.startswith("sfe-prefetch") for _kind, _names, thread in fetches)
    releases = [names for kind, names, _keep in FakeFetcher.events if kind == "release"]
    shared = "t_1060_5640.laz"
    assert shared not in releases[0] and len(releases[0]) == 3 and releases[1] == (shared,)
    assert not list((setup.tmp / "ws" / "lidar").rglob("*.laz"))  # every download released
    record = json.loads((setup.tmp / "data" / "b" / "build.json").read_text(encoding="utf-8"))
    assert record["provider"] == "xx-test" and record["survey"] == "s1" and record["attribution"] == "Nobody"
    served = Path(next(t.source for t in setup.tiles if t.name == shared))
    assert record["tiles"] == [{"name": shared, "sha256": hashlib.sha256(served.read_bytes()).hexdigest(),
                                "bytes": served.stat().st_size}]
    status = write_status(setup.tmp / "data", [_landscape("a", *A), _landscape("b", *B)], report)
    import geopandas as gpd

    assert list(gpd.read_file(status, layer="landscapes")["status"]) == ["built", "built"]


def test_a_tile_that_fails_to_decode_is_fetched_once_more(setup) -> None:
    FakeFetcher.corrupt = {"t_760_5940.laz"}
    report = setup.batch(keep=True).run([_landscape("a", *A)])
    assert report.planned[0].status == "built", report.planned[0].detail
    assert [e[1] for e in FakeFetcher.events if e[0] == "refetch"] == [("t_760_5940.laz",)]
    record = json.loads((setup.tmp / "data" / "a" / "build.json").read_text(encoding="utf-8"))
    assert record["refetched"] == ["t_760_5940.laz"]
    assert len(list((setup.tmp / "ws" / "lidar").rglob("*.laz"))) == 4  # kept
    assert (setup.tmp / "data" / "a" / "mdt_2m.tif").is_file()


def test_the_budget_is_checked_before_the_first_byte(setup) -> None:
    landscapes = [_landscape("a", *A)]
    with pytest.raises(ResourceError, match="to download is above the 1e-06 GB budget"):
        setup.batch(max_download_gb=1e-6).run(landscapes)  # the scene's tiles are tens of kB
    assert not FakeFetcher.events
    assert setup.batch(max_download_gb=1e-6, allow_above_budget=True).run(landscapes).planned[0].status == "built"
    setup.usage.free = 0
    FakeFetcher.events = []
    with pytest.raises(ResourceError, match="Disk: .* GB needed"):
        setup.batch(force=True).run(landscapes)
    assert not FakeFetcher.events


def test_the_disk_check_counts_the_kept_products_of_every_cell(setup) -> None:
    """Above the downloads, the disk a batch needs holds, for every 40 m cell, its row of the table and the
    products the build keeps: 13,000 bytes a cell on arga and 13,600 on palma_tilos (DATA.md), counted with
    room."""
    batch = setup.batch(keep=True)
    report = batch.plan([_landscape("a", *A)])
    cells = int(provider_build.landscape_grid(report.planned[0].landscape).mask.sum())
    total, disk = batch.need(report)
    assert (disk - total) / cells >= 13_600


def test_the_fetcher_of_an_online_index_asks_the_index_again_for_a_used_address(
        setup, monkeypatch: pytest.MonkeyPatch) -> None:
    """The batch gives each fetcher of a provider whose index is read online a new search of the tile's box, past
    the cache (the DGT search gives download addresses that work once); a provider read offline gets none."""
    made: dict[str, object] = {}

    def make(provider, workspace, **kwargs):
        made[provider.id] = kwargs.get("fresh_source")
        return FakeFetcher(provider, workspace, **kwargs)

    batch = setup.batch(make_fetcher=make)
    (provider,) = batch.providers
    batch.fetcher(provider)
    renew = made["xx-test"]
    assert callable(renew)
    asked: list[tuple[object, object, tuple[float, ...]]] = []

    def find(found_provider, survey, bbox, **kwargs):
        asked.append((kwargs.get("cache"), kwargs.get("session"), tuple(bbox)))
        return [Tile(t.name, t.source + "?again", t.bounds, t.survey) for t in setup.tiles]

    monkeypatch.setattr(provider_build, "find_tiles", find)
    tile = setup.tiles[0]
    assert renew(tile, "the session") == tile.source + "?again"
    ((cache, session, bbox),) = asked
    assert cache is None and session == "the session" and -180 < bbox[0] < bbox[2] < 180  # degrees, not metres
    local = parse_entry({**ENTRY, "id": "local-x", "access": {"type": "local", "test": "folder"}, "priority": 100,
                         "coverage": "from-index", "surveys": [{"id": "local", "years": [2023, 2023], "index": {
                             "kind": "folder", "path": str(setup.tmp), "tiles": "x.gpkg"}}]},
                        setup.tmp / "local-x.yaml", origin="user")
    assert Batch(setup.tmp / "data", setup.tmp / "ws", [local], make_fetcher=make, log=lambda text: None,
                 session_for=lambda *a, **k: None).fetcher(local) is not None and made["local-x"] is None


def test_tiles_of_unknown_size_are_named_in_the_log_and_a_warning(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider that gives no size (the shipped Navarra, Catalunya and Euskadi entries): the budget and the disk
    check count only the tiles of known size, and the batch says so instead of "0.00 GB to download"."""
    unsized = [Tile(t.name, t.source, t.bounds, t.survey) for t in setup.tiles]
    monkeypatch.setattr(provider_build, "find_tiles", lambda *args, **kwargs: list(unsized))
    lines: list[str] = []
    report = setup.batch(log=lines.append, max_download_gb=1e-6).run([_landscape("a", *A)])
    assert report.planned[0].status == "built"  # nothing to refuse: no size is known
    assert "1 landscape(s) to build; 0.00 GB to download, and 4 tile(s) of unknown size" in lines
    assert ("xx-test gives no size for 4 tile(s): the download budget and the disk check count only the tiles of "
            "known size; give bytes_per_km2 in its entry to count them") in report.warnings
    lines.clear()
    assert setup.batch(log=lines.append).run([_landscape("a", *A)]).warnings == []  # kept: nothing to fetch


def test_skips_and_failures_are_reported_without_a_download(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    old = _landscape("old", *A, year=2014, year_from="given")
    report = setup.batch().run([old])
    assert report.planned[0].status == "skipped"
    assert report.warnings == ["LiDAR year 2014 of old is before the first embedding year 2017: skipped"]
    assert not FakeFetcher.events
    monkeypatch.setattr(provider_build, "find_tiles", lambda *args, **kwargs: [])
    missing = setup.batch().run([_landscape("far", *A)])
    assert missing.planned[0].status == "failed" and missing.planned[0].detail == "No tile of xx-test covers far"


def test_a_landscape_skipped_for_the_year_of_its_points_stays_skipped_without_a_download(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its survey's years (2016-2018) hold embedding years, so only its points (2016) can skip it."""
    old = _setup(tmp_path, monkeypatch, date=dt.date(2016, 7, 10), years=(2016, 2018))
    warning = "LiDAR year 2016 of a is before the first embedding year 2017: skipped"
    landscapes = [_landscape("a", *A, year=2018)]
    first = old.batch().run(landscapes)
    assert first.planned[0].status == "skipped" and first.warnings == [warning]
    assert [kind for kind, _names, _thread in FakeFetcher.events] == ["fetch", "release"]
    record = json.loads((tmp_path / "data" / "a" / "build.json").read_text(encoding="utf-8"))
    assert (record["status"], record["year"], record["year_source"]) == ("skipped", 2016, "gps-time")
    assert not (tmp_path / "data" / "a" / "table_40m.csv").exists()
    # review M4: its point clouds are released, so what they give is kept all the same (the table can be made
    # once the embeddings of its year exist); the blocks, which duplicate it, go
    folder = tmp_path / "data" / "a"
    for name in ("mdt_2m.tif", "mds_2m.tif", "first_2m.tif", "height_1m.tif", "targets/points_10m.npz",
                 "targets/points_10m.json"):
        assert (folder / name).is_file(), name
    assert not (folder / "targets" / "blocks").exists()
    FakeFetcher.events = []
    again = old.batch().run(landscapes)
    assert again.planned[0].status == "skipped" and again.planned[0].detail == warning
    assert again.warnings == [warning] and again.downloaded == 0 and not FakeFetcher.events
    import geopandas as gpd

    status = write_status(tmp_path / "data", landscapes, again)
    assert list(gpd.read_file(status, layer="landscapes")["status"]) == ["skipped"]
    forced = old.batch(force=True).run(landscapes)  # --force grids it again
    assert forced.planned[0].status == "skipped" and [e[0] for e in FakeFetcher.events][:1] == ["fetch"]


def test_the_warning_of_a_build_without_vegetation_is_reported_and_repeated_while_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unclassified = _setup(tmp_path, monkeypatch, canopy_class=1)  # canopy in class 1, entry with the ASPRS default
    landscapes = [_landscape("a", *A)]
    first = unclassified.batch().run(landscapes)
    assert first.planned[0].status == "built" and len(first.warnings) == 1
    assert first.warnings[0].startswith("a kept no return of the vegetation classes [3, 4, 5]")
    assert first.planned[0].detail == first.warnings[0]
    again = unclassified.batch().run(landscapes)
    assert again.planned[0].status == "kept" and again.warnings == first.warnings


def test_a_missing_account_stops_the_batch(setup) -> None:
    def refuse(provider, accounts, **kwargs):
        raise ConfigError("No account for xx-test: run 0.2 Manage Accounts")

    with pytest.raises(ConfigError, match="run 0.2 Manage Accounts"):
        setup.batch(session_for=refuse).run([_landscape("a", *A)])


def test_a_rerun_keeps_what_was_built(setup) -> None:
    landscapes = [_landscape("a", *A)]
    setup.batch().run(landscapes)
    FakeFetcher.events = []
    again = setup.batch().run(landscapes)
    assert again.planned[0].status == "kept" and not FakeFetcher.events


def test_a_forced_batch_that_is_refused_keeps_every_table_and_product(setup) -> None:
    """Review H2: --force deletes nothing at plan time. A forced batch refused by the download budget leaves
    each landscape's table, rasters, kept products and record as they were; one that runs grids them again
    from its point clouds and writes the new ones in their place."""
    landscapes = [_landscape("a", *A)]
    setup.batch(keep=False).run(landscapes)  # the point clouds released
    folder = setup.tmp / "data" / "a"
    names = ["table_40m.csv", "build.json", "mdt_2m.tif", "mds_2m.tif", "first_2m.tif", "height_1m.tif",
             "targets/points_10m.npz", "targets/points_10m.json"]
    before = {name: (folder / name).read_bytes() for name in names}
    with pytest.raises(ResourceError, match="budget"):
        setup.batch(force=True, max_download_gb=1e-6).run(landscapes)
    assert {name: (folder / name).read_bytes() for name in names} == before
    store = folder / "targets" / "blocks"
    store.mkdir(parents=True, exist_ok=True)
    (store / "stale.npz").write_bytes(b"a block left by a build that failed")
    FakeFetcher.events = []
    forced = setup.batch(force=True).run(landscapes)
    assert forced.planned[0].status == "built" and [e for e in FakeFetcher.events if e[0] == "fetch"]
    assert not store.exists() and (folder / "table_40m.csv").read_bytes() == before["table_40m.csv"]


def test_a_table_is_made_again_from_the_kept_products_without_a_download(setup) -> None:
    """Review M5: a provider landscape whose table is gone, but whose kept products and record follow the rules
    of the package, gets its table again from them, byte for byte, without listing or fetching a tile."""
    landscapes = [_landscape("a", *A)]
    setup.batch(keep=False).run(landscapes)
    table = setup.tmp / "data" / "a" / "table_40m.csv"
    before = table.read_bytes()
    table.unlink()
    FakeFetcher.events = []
    again = setup.batch().run(landscapes)
    assert again.planned[0].status == "built" and not FakeFetcher.events and table.read_bytes() == before
    assert again.planned[0].detail == "made from its kept products, without its point clouds"
    table.unlink()  # a year given since then is not that of its products: gridded again
    FakeFetcher.events = []
    given = setup.batch().run([_landscape("a", *A, year=2024, year_from="given")])
    assert given.planned[0].status == "built" and [e for e in FakeFetcher.events if e[0] == "fetch"]


C = (780.0, 5680.0, 1020.0, 5920.0)  # one tile, t_760_5640.laz, apart from B's


def test_a_disk_that_fills_part_way_stops_the_batch_and_the_rerun_resumes(setup) -> None:
    """5.1.5: the second landscape finds the disk full; the batch ends partial (exit 4) and resumes later."""
    FakeFetcher.full_disk = {1}
    landscapes = [_landscape("b", *B), _landscape("c", *C)]
    data = setup.tmp / "data"
    with pytest.raises(ResourceError, match=r"^Disk: 0\.1 GB needed .*; 1 landscape\(s\) built: run again to "
                                            r"resume$") as stopped:
        setup.batch().run(landscapes)
    assert stopped.value.exit_code == 4
    assert json.loads((data / "b" / "build.json").read_text(encoding="utf-8"))["status"] == "built"
    assert not (data / "c" / "table_40m.csv").exists() and not (data / "c" / "build.json").exists()  # not gridded
    assert [names for kind, names, _thread in FakeFetcher.events if kind == "fetch"] == [
        ("t_1060_5640.laz",), ("t_760_5640.laz",)]
    assert not [e for e in FakeFetcher.events if e[0] == "release" and "t_760_5640.laz" in e[1]]
    built = (data / "b" / "table_40m.csv").read_bytes()
    FakeFetcher.full_disk, FakeFetcher.events = set(), []
    rerun = setup.batch().run(landscapes)
    assert [item.status for item in rerun.planned] == ["kept", "built"] and not rerun.stopped
    assert [names for kind, names, _thread in FakeFetcher.events if kind == "fetch"] == [("t_760_5640.laz",)]
    assert (data / "b" / "table_40m.csv").read_bytes() == built and (data / "c" / "table_40m.csv").is_file()


def test_a_table_that_no_point_build_wrote_is_not_replaced_without_force(setup) -> None:
    """A box landscape built from the published models (no build.json) keeps its table: the batch is refused."""
    old = setup.tmp / "data" / "a" / "table_40m.csv"
    old.parent.mkdir(parents=True)
    old.write_text("cell_id,height_p95\na:r0:c0,12.5\n", encoding="utf-8")
    landscapes = [_landscape("b", *B), _landscape("a", *A)]
    with pytest.raises(ConfigError, match=r"table_40m\.csv: a table that was not built from a provider's points .*"
                                          r"give --force to replace it, or another --data-root"):
        setup.batch().run(landscapes)
    assert old.read_text(encoding="utf-8") == "cell_id,height_p95\na:r0:c0,12.5\n" and not FakeFetcher.events
    assert not (setup.tmp / "data" / "b").exists()  # refused before any landscape is fetched or gridded
    forced = setup.batch(force=True).run(landscapes)
    assert [item.status for item in forced.planned] == ["built", "built"]
    assert json.loads((old.parent / "build.json").read_text(encoding="utf-8"))["status"] == "built"
    assert "a:r0:c0" in old.read_text(encoding="utf-8") and "12.5" not in old.read_text(encoding="utf-8")
    assert [item.status for item in setup.batch().run(landscapes).planned] == ["kept", "kept"]


def test_a_cancel_while_gridding_stops_the_prefetch_and_the_rerun_downloads_nothing(
        setup, monkeypatch: pytest.MonkeyPatch) -> None:
    fetching, cancelled = threading.Event(), threading.Event()
    blocks = setup.tmp / "data" / "a" / "targets" / "blocks"

    def second() -> None:  # b is being fetched when the gridding of a is cancelled
        fetching.set()
        assert cancelled.wait(20), "the gridding of a was not cancelled"

    def check() -> None:
        if threading.current_thread().name.startswith("sfe-prefetch"):
            if cancelled.is_set():
                raise Cancelled("cancelled")  # the prefetch stops at its next check
        elif any(blocks.glob("*.npz")):  # the gridding of a, once its first block is saved
            assert fetching.wait(20), "b was not being fetched while a was gridded"
            cancelled.set()
            raise Cancelled("cancelled")

    FakeFetcher.second = second
    landscapes = [_landscape("a", *A), _landscape("b", *B)]
    with pytest.raises(Cancelled):
        setup.batch(check=check).run(landscapes)
    first_tiles = sorted(t.name for t in setup.tiles)
    assert [len(names) for kind, names, _thread in FakeFetcher.events if kind == "fetch"] == [4, 1]
    assert not [e for e in FakeFetcher.events if e[0] == "release"]  # the tiles stay for the rerun
    assert sorted(FakeFetcher.downloads) == first_tiles
    assert len(list(blocks.glob("*.npz"))) == 1 and not (setup.tmp / "data" / "a" / "table_40m.csv").exists()
    FakeFetcher.events, FakeFetcher.second = [], None
    reused: list[tuple[str, int]] = []
    original = point_targets.grid_landscape

    def spy(landscape, *args, **kwargs):
        found = original(landscape, *args, **kwargs)
        reused.append((landscape.name, found.reused))
        return found

    monkeypatch.setattr(point_targets, "grid_landscape", spy)
    again = setup.batch().run(landscapes)
    assert [item.status for item in again.planned] == ["built", "built"]
    assert again.downloaded == 0 and sorted(FakeFetcher.downloads) == first_tiles  # nothing fetched again
    assert reused == [("a", 1), ("b", 0)]
    assert [kind for kind, _names, _keep in FakeFetcher.events].count("release") == 2


def test_a_cancel_while_gridding_is_not_a_failed_landscape(setup) -> None:
    blocks = setup.tmp / "data" / "a" / "targets" / "blocks"

    def check() -> None:
        if any(blocks.glob("*.npz")):
            raise Cancelled("cancelled")

    with pytest.raises(Cancelled):  # with nothing prefetched, only the gridding itself can stop the run
        setup.batch(check=check).run([_landscape("a", *A)])
    assert not [e for e in FakeFetcher.events if e[0] == "release"] and len(FakeFetcher.downloads) == 4


def test_a_landscape_that_fails_keeps_its_tiles_for_the_rerun(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeFetcher.corrupt = {"t_760_5940.laz"}
    monkeypatch.setattr(FakeFetcher, "refetch", lambda self, tile: self._copy(tile, damaged=True))
    report = setup.batch().run([_landscape("a", *A)])
    assert report.planned[0].status == "failed"
    assert "t_760_5940.laz could not be decoded" in report.planned[0].detail
    assert "fetched again and is still not usable" in report.planned[0].detail
    assert not [e for e in FakeFetcher.events if e[0] == "release"]
    assert len(list((setup.tmp / "ws" / "lidar").rglob("*.laz"))) == 4


def test_a_landscape_built_under_an_earlier_rule_is_built_again(setup) -> None:
    """A rerun without --force keeps a built landscape only when its build.json names the grid rule of the
    package; one of an earlier rule, or with none recorded, is listed, fetched and gridded again (its blocks,
    stamped with the earlier rule, are gridded again too), and the log says so and why."""
    from structure_from_embeddings.lidar.blocks import GRID_RULE

    landscapes = [_landscape("a", *A)]
    setup.batch().run(landscapes)
    record_path = setup.tmp / "data" / "a" / "build.json"
    for earlier in ("mean-ground/highest-first/1", None):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if earlier is None:
            record.pop("grid_rule")
        else:
            record["grid_rule"] = earlier
        record_path.write_bytes(json.dumps(record).encode())
        FakeFetcher.events, lines = [], []
        again = setup.batch(log=lines.append).run(landscapes)
        assert again.planned[0].status == "built"
        assert [names for kind, names, _thread in FakeFetcher.events if kind == "fetch"]  # listed and fetched
        said = f"grid rule {earlier!r}, now {GRID_RULE!r}" if earlier else "no grid rule recorded"
        assert any(line.startswith(f"a: built under an earlier rule ({said}): building it again; the earlier "
                                   "table is kept as ") for line in lines)
        assert json.loads(record_path.read_text(encoding="utf-8"))["grid_rule"] == GRID_RULE
    FakeFetcher.events = []
    assert setup.batch().run(landscapes).planned[0].status == "kept" and not FakeFetcher.events


def test_a_provider_table_of_an_earlier_rule_is_kept_when_it_is_built_again(setup) -> None:
    """Safeguard on the provider batch: the table of an earlier grid rule is kept beside the new one with its
    build.json, whether the rule or --force rebuilds it; a forced rebuild of the current rule keeps nothing."""
    landscapes = [_landscape("a", *A)]
    setup.batch().run(landscapes)
    folder = setup.tmp / "data" / "a"
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    record["grid_rule"] = "mean-ground/highest-first/1"
    (folder / "build.json").write_bytes(json.dumps(record).encode())
    (folder / "table_40m.csv").write_bytes((folder / "table_40m.csv").read_bytes() + b"\n")  # tell them apart
    earlier = (folder / "table_40m.csv").read_bytes()
    lines: list[str] = []
    assert setup.batch(log=lines.append).run(landscapes).planned[0].status == "built"
    kept = folder / "table_40m_legacy.csv"
    assert kept.read_bytes() == earlier
    kept_record = json.loads((folder / "table_40m_legacy.rules.json").read_text(encoding="utf-8"))
    assert kept_record["record"]["grid_rule"] == "mean-ground/highest-first/1"
    assert any(f"the earlier table is kept as {kept}" in line for line in lines)
    setup.batch(force=True).run(landscapes)  # the current rule, forced: nothing more kept
    assert not (folder / "table_40m_legacy_2.csv").exists()
    old = setup.tmp / "data" / "b" / "table_40m.csv"  # a table no point build wrote, replaced with --force
    old.parent.mkdir(parents=True)
    old.write_text("cell_id,height_p95\nb:r0:c0,12.5\n", encoding="utf-8")
    setup.batch(force=True).run([_landscape("b", *B)])
    assert (old.parent / "table_40m_legacy.csv").read_text(encoding="utf-8") == "cell_id,height_p95\nb:r0:c0,12.5\n"
    assert json.loads((old.parent / "table_40m_legacy.rules.json").read_text(encoding="utf-8"))["record"] is None


def test_a_point_build_removes_the_records_of_the_build_it_replaces(setup) -> None:
    """Review R2-1, scenario B: `--from-providers --force` over a table that `data build` wrote from the
    landscape's own source keeps that table with its targets/rules.json and removes the records of that build
    (targets/rules.json, targets/returns.json, dgt_tiles/terrain_products.json): left behind, they would vouch
    for the new table, and its rasters, on the next plain `data build`."""
    from structure_from_embeddings.data.build import NO_RULES, earlier_rule
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    landscape = _landscape("a", *A)
    folder = setup.tmp / "data" / "a"
    (folder / "targets").mkdir(parents=True)
    (folder / "dgt_tiles").mkdir()
    (folder / "table_40m.csv").write_text("cell_id,height_p95\na:r0:c0,12.5\n", encoding="utf-8")
    plain = {"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}
    (folder / "targets" / "rules.json").write_bytes(json.dumps(plain).encode())
    (folder / "targets" / "returns.json").write_bytes(b"{}")
    (folder / "dgt_tiles" / "terrain_products.json").write_bytes(json.dumps({"rule": SURFACE_RULE}).encode())
    assert earlier_rule(landscape, setup.tmp / "data") is None  # the plain build vouches for its table
    assert setup.batch(force=True).run([landscape]).planned[0].status == "built"
    assert json.loads((folder / "table_40m_legacy.rules.json").read_text(encoding="utf-8"))["record"] == plain
    for record in ("targets/rules.json", "targets/returns.json", "dgt_tiles/terrain_products.json"):
        assert not (folder / record).exists(), record
    assert earlier_rule(landscape, setup.tmp / "data") == NO_RULES
    assert json.loads((folder / "build.json").read_text(encoding="utf-8"))["status"] == "built"


def test_a_rebuild_without_the_point_clouds_kept_leaves_no_raster_of_the_earlier_rule(setup) -> None:
    """Review R2-2: the 2 m rasters beside a provider table are those of its build. Rebuilt under the new rule,
    with the point clouds released or kept, a landscape gets the rasters of the new rule in place of those of
    the earlier rule (the reference, covariates, fuels and hillshade read them): since issue #93 every build
    keeps them."""
    landscapes = [_landscape("a", *A)]
    folder = setup.tmp / "data" / "a"
    rasters = [folder / "mdt_2m.tif", folder / "mds_2m.tif"]
    for keep in (False, True):
        setup.batch(keep=True, force=True).run(landscapes)
        earlier = [path.read_bytes() for path in rasters]
        record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
        record["grid_rule"] = "mean-ground/highest-first/1"
        (folder / "build.json").write_bytes(json.dumps(record).encode())
        for path in rasters:  # tell the rasters of the earlier rule apart
            path.write_bytes(path.read_bytes() + b"earlier")
        assert setup.batch(keep=keep).run(landscapes).planned[0].status == "built"
        assert [path.read_bytes() for path in rasters] == earlier


def test_a_rebuild_under_a_new_rule_sets_aside_the_side_tables_it_makes_stale(setup) -> None:
    """Review R2-3: a provider landscape built again under a new grid rule sets aside its side tables that
    depend on the terrain, and, once the new table is written, those of the cells' values that miss one of
    its cells; a table of the cells' values that holds every cell stays."""
    landscapes = [_landscape("a", *A)]
    setup.batch().run(landscapes)
    folder = setup.tmp / "data" / "a"
    cells = pd.read_csv(folder / "table_40m.csv")["cell_id"]
    pd.DataFrame({"cell_id": cells}).to_csv(folder / "baselines_40m.csv", index=False)
    pd.DataFrame({"cell_id": cells[1:]}).to_csv(folder / "extra_40m.csv", index=False)
    pd.DataFrame({"cell_id": cells}).to_parquet(folder / "covariates_40m.parquet")
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    record["grid_rule"] = "mean-ground/highest-first/1"
    (folder / "build.json").write_bytes(json.dumps(record).encode())
    lines: list[str] = []
    assert setup.batch(log=lines.append).run(landscapes).planned[0].status == "built"
    assert (folder / "baselines_40m.csv").is_file()
    assert not (folder / "extra_40m.csv").exists() and (folder / "extra_40m_legacy.csv").is_file()
    assert not (folder / "covariates_40m.parquet").exists() and (folder / "covariates_40m_legacy.parquet").is_file()
    kept = json.loads((folder / "covariates_40m_legacy.rules.json").read_text(encoding="utf-8"))
    assert kept["record"]["grid_rule"] == "mean-ground/highest-first/1"
    assert any(line.startswith("a: side tables of the earlier table set aside: ") for line in lines)
    assert any(f"a: extra_40m.csv misses 1 of the {len(cells)} cells of the main table: set aside as" in line
               for line in lines)


def test_a_provider_rebuild_that_fails_keeps_the_earlier_table_once_and_the_rerun_builds_it(
        setup, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review R2-11, the safeguard of the provider batch when the rebuild fails: the table of the earlier grid
    rule and its build.json stay, the rerun keeps no second copy, and the rerun that succeeds replaces them."""
    from structure_from_embeddings.lidar.blocks import GRID_RULE

    landscapes = [_landscape("a", *A)]
    setup.batch().run(landscapes)
    folder = setup.tmp / "data" / "a"
    record = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    record["grid_rule"] = "mean-ground/highest-first/1"
    (folder / "build.json").write_bytes(json.dumps(record).encode())
    (folder / "table_40m.csv").write_bytes((folder / "table_40m.csv").read_bytes() + b"\n")
    earlier = (folder / "table_40m.csv").read_bytes()
    FakeFetcher.corrupt = {"t_760_5940.laz"}  # fails to decode, and again once fetched again
    with monkeypatch.context() as damaged:
        damaged.setattr(FakeFetcher, "refetch", lambda self, tile: self._copy(tile, damaged=True))
        assert setup.batch().run(landscapes).planned[0].status == "failed"
    assert (folder / "table_40m.csv").read_bytes() == earlier
    assert json.loads((folder / "build.json").read_text(encoding="utf-8"))["grid_rule"] == record["grid_rule"]
    kept = folder / "table_40m_legacy.csv"
    assert kept.read_bytes() == earlier
    for stored in (setup.tmp / "ws" / "lidar").rglob("t_760_5940.laz"):
        stored.unlink()  # the damaged copy kept for the rerun: fetched again whole
    FakeFetcher.corrupt = set()
    assert setup.batch().run(landscapes).planned[0].status == "built"
    assert not (folder / "table_40m_legacy_2.csv").exists() and kept.read_bytes() == earlier
    assert json.loads((folder / "build.json").read_text(encoding="utf-8"))["grid_rule"] == GRID_RULE
    assert (folder / "table_40m.csv").read_bytes() != earlier


def test_a_table_with_the_records_of_both_builds_is_not_replaced_without_force(setup) -> None:
    """Review R2-1: a table that holds a build.json and the targets/rules.json of the other build (left by
    earlier code) is vouched for by neither: the batch refuses it as a table no point build wrote, and with
    --force keeps it with both records."""
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    landscapes = [_landscape("a", *A)]
    setup.batch().run(landscapes)
    folder = setup.tmp / "data" / "a"
    rules = {"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}
    (folder / "targets" / "rules.json").write_bytes(json.dumps(rules).encode())
    built = json.loads((folder / "build.json").read_text(encoding="utf-8"))
    with pytest.raises(ConfigError, match=r"table_40m\.csv: a table that was not built from a provider's points"):
        setup.batch().run(landscapes)
    assert setup.batch(force=True).run(landscapes).planned[0].status == "built"
    kept = json.loads((folder / "table_40m_legacy.rules.json").read_text(encoding="utf-8"))
    assert kept == {"reason": "the records of both builds (build.json and targets/rules.json): neither vouches for it",
                    "record": {"build.json": built, "rules.json": rules}}
    assert not (folder / "targets" / "rules.json").exists()
