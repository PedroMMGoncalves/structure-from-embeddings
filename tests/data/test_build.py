"""End-to-end build on synthetic tiles, with the downloads and embeddings faked."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.catalog.dgt_client import DownloadResult
from structure_from_embeddings.data.landscapes import Landscape

rasterio = pytest.importorskip("rasterio")
laspy = pytest.importorskip("laspy")

from rasterio.transform import from_origin  # noqa: E402

from structure_from_embeddings.data.build import build_landscape  # noqa: E402
from structure_from_embeddings.lidar.surfaces import SURFACE_RULE  # noqa: E402

LEFT, TOP = 1000.0, 5000.0


LANDSCAPE = Landscape("tiny", "Tiny", 2024, (-8.1, 40.0, -8.0, 40.1))


def _write_tile(path: Path, array: np.ndarray, left: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "height": array.shape[0], "width": array.shape[1], "count": 1,
        "dtype": "float32", "crs": "EPSG:3763", "transform": from_origin(left, TOP, 2.0, 2.0),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype("float32"), 1)


def _write_las(path: Path, x, y, z, classification, return_number) -> None:
    _write_las_at(path, x, y, z, classification, return_number, offsets=(LEFT, TOP - 100.0, 0.0))


def _write_las_at(path: Path, x, y, z, classification, return_number, *, offsets) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array(offsets)
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.asarray(x), np.asarray(y), np.asarray(z)
    las.classification = np.asarray(classification, dtype=np.uint8)
    las.return_number = np.asarray(return_number, dtype=np.uint8)
    las.number_of_returns = np.asarray(return_number, dtype=np.uint8)
    las.write(path)


class FakeClient:
    """Serves prepared files in place of the DGT catalogue."""

    def __init__(self, source: Path, fail_laz: bool = False) -> None:
        self.source = source
        self.fail_laz = fail_laz
        self.laz_requests: list[str] = []

    def download(self, bbox, collections, destination, *, area_name="area"):
        for collection in collections:
            shutil.copytree(self.source / collection, Path(destination) / collection)
        return DownloadResult(planned=4, ok=4)

    def collect_assets(self, bbox, collections):
        assert list(collections) == ["LAZ"]
        return {("LAZ", "tile-a", ".las"): ["url-a"], ("LAZ", "tile-b", ".las"): ["url-b"]}

    def download_assets(self, assets, destination_root, *, flat=False):
        ((_, item, extension),) = assets.keys()
        self.laz_requests.append(item)
        if self.fail_laz:
            return DownloadResult(planned=1, failed=1)
        Path(destination_root).mkdir(parents=True, exist_ok=True)
        shutil.copy(self.source / "LAZ" / f"{item}{extension}", Path(destination_root))
        return DownloadResult(planned=1, ok=1)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Two 80 m tiles side by side: a landscape of 2 x 4 cells at 40 m."""
    root = tmp_path / "source"
    ground = np.full((40, 40), 100.0)
    forest = ground + 12.0
    _write_tile(root / "MDT-2m" / "a.tif", ground, LEFT)
    _write_tile(root / "MDT-2m" / "b.tif", ground, LEFT + 80.0)
    _write_tile(root / "MDS-2m" / "a.tif", forest, LEFT)  # west half: 12 m canopy
    _write_tile(root / "MDS-2m" / "b.tif", ground, LEFT + 80.0)  # east half: bare
    rng = np.random.default_rng(0)
    n = 4000
    # tile a: cell (0, 0) only; 3 canopy returns for each ground return, plus noise class 7
    x = LEFT + rng.uniform(1, 39, n)
    y = TOP - rng.uniform(1, 39, n)
    is_canopy = np.arange(n) % 4 != 0
    z = np.where(is_canopy, 110.0, 100.1)
    classification = np.where(is_canopy, 5, 2)
    classification[:8] = 7
    _write_las(root / "LAZ" / "tile-a.las", x, y, z, classification, np.where(is_canopy, 1, 2))
    # tile b: cell (0, 2) in the bare half; ground and 1 m shrub, all first returns
    xb = LEFT + 80.0 + rng.uniform(1, 39, n)
    zb = np.where(np.arange(n) % 2 == 0, 101.0, 100.0)
    _write_las(root / "LAZ" / "tile-b.las", xb, y, zb, np.where(zb > 100.5, 3, 2), np.ones(n))
    return root


@pytest.fixture
def fake_embeddings(monkeypatch):
    calls = []

    def embedding_table(rows, cols, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"ae_00": rows * 1.0, "te_000": cols * 1.0})

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    return calls


def test_build_landscape_end_to_end(source, tmp_path, fake_embeddings) -> None:
    """The published surface says 12 m of canopy; the point rule (highest first return over the mean
    ground return) gives the 9.9 m of the points, and the 1 m shrub of the bare half. The published
    tiles give the grid (2 x 4 cells); only the two cells with returns have a surface."""
    data_root = tmp_path / "data"
    client = FakeClient(source)
    path = build_landscape(LANDSCAPE, data_root, client=client, log=lambda _text: None)
    table = pd.read_csv(path).set_index("cell_id")
    assert list(table.index) == ["tiny:r0:c0", "tiny:r0:c2"]
    west, bare = table.loc["tiny:r0:c0"], table.loc["tiny:r0:c2"]
    assert west["height_p95"] == pytest.approx(9.9, abs=0.01)
    assert bare["height_p95"] == pytest.approx(1.0, abs=0.01)
    assert bare["cover_chm_2m"] == 0.0
    # noise points (class 7) are not counted
    assert west["n_all_0_0p5"] + west["n_all_8_16"] == 4000 - 8
    assert west["n_all_8_16"] == pytest.approx(3 * west["n_all_0_0p5"], rel=0.02)
    assert west["n_first_0_0p5"] == 0  # the ground returns in tile a are second returns
    assert bare["n_all_0p5_2"] == 2000 and bare["n_all_0_0p5"] == 2000
    assert bare["ae_00"] == 0.0 and bare["te_000"] == 2.0
    assert fake_embeddings[0]["year"] == 2024
    assert (fake_embeddings[0]["n_rows"], fake_embeddings[0]["n_cols"]) == (2, 4)
    # point clouds are deleted after counting; the kept products stay, the caches of the files go
    assert not list((data_root / "tiny" / "dgt_tiles" / "LAZ").glob("*.las"))
    assert not list((data_root / "tiny" / "targets" / "laz_counts").glob("*.npz"))
    assert (data_root / "tiny" / "targets" / "points_10m.npz").is_file()


def test_build_resumes_from_saved_counts_without_downloading_again(
    source, tmp_path, fake_embeddings, monkeypatch
) -> None:
    """A build stopped after counting (here by the embeddings) resumes, from its kept products; a build made
    again once the table is written makes it from them: neither downloads again, and both leave the table
    and the records of a build made in one go (review L9)."""
    import structure_from_embeddings.data.embeddings

    data_root = tmp_path / "data"
    working = structure_from_embeddings.data.embeddings.embedding_table

    def stopped(*args, **kwargs):
        raise DataError("the embedding service did not answer")

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", stopped)
    with pytest.raises(DataError, match="did not answer"):
        build_landscape(LANDSCAPE, data_root, client=FakeClient(source), log=lambda _t: None)
    assert len(list((data_root / "tiny" / "targets" / "laz_counts").glob("*.npz"))) == 2
    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", working)
    resumed = FakeClient(source, fail_laz=True)
    first = pd.read_csv(build_landscape(LANDSCAPE, data_root, client=resumed, log=lambda _t: None))
    assert resumed.laz_requests == []
    again = FakeClient(source, fail_laz=True)
    messages: list[str] = []
    second = pd.read_csv(build_landscape(LANDSCAPE, data_root, client=again, log=messages.append))
    assert again.laz_requests == [] and any("the table is made from them" in m for m in messages)
    pd.testing.assert_frame_equal(first, second)
    at_once = tmp_path / "at_once"
    build_landscape(LANDSCAPE, at_once, client=FakeClient(source), log=lambda _t: None)
    for name in ("table_40m.csv", "targets/rules.json", "targets/returns.json", "targets/points_10m.json",
                 "targets/points_10m.npz"):
        assert (data_root / "tiny" / name).read_bytes() == (at_once / "tiny" / name).read_bytes(), name


def test_build_keeps_point_clouds_when_asked(source, tmp_path, fake_embeddings) -> None:
    data_root = tmp_path / "data"
    build_landscape(LANDSCAPE, data_root, client=FakeClient(source), keep_laz=True, log=lambda _t: None)
    assert len(list((data_root / "tiny" / "dgt_tiles" / "LAZ").glob("*.las"))) == 2


def test_build_stops_on_a_failed_point_cloud_tile(source, tmp_path, fake_embeddings) -> None:
    with pytest.raises(DataError, match="failed to download"):
        build_landscape(
            LANDSCAPE, tmp_path / "data", client=FakeClient(source, fail_laz=True), log=lambda _t: None
        )
    assert not (tmp_path / "data" / "tiny" / "table_40m.csv").exists()


def test_build_from_local_point_clouds_grids_its_own_terrain(tmp_path, fake_embeddings) -> None:
    from structure_from_embeddings.geo.grid import box_grid

    box = (-8.1000, 40.0000, -8.0990, 40.0008)
    crs = "EPSG:3763"
    left, top, n_rows, n_cols = box_grid(box, crs)
    rng = np.random.default_rng(1)
    n = 20_000
    x = left + rng.uniform(0, n_cols * 40.0, n)
    y = top - rng.uniform(0, n_rows * 40.0, n)
    west = x < left + 40.0  # the first column of cells carries a 12 m canopy
    ground = np.arange(n) % 2 == 0
    z = np.where(ground, 50.0, np.where(west, 62.0, 50.2))
    classification = np.where(ground, 2, np.where(west, 5, 3))
    folder = tmp_path / "clouds"
    half = n // 2
    for name, part in (("one", slice(0, half)), ("two", slice(half, n))):
        _write_las_at(
            folder / f"{name}.las", x[part], y[part], z[part], classification[part],
            np.where(ground[part], 2, 1), offsets=(left, top - n_rows * 40.0, 0.0),
        )
    landscape = Landscape("isle", "Isle", 2023, box, crs=crs, source="local", laz_dir=str(folder))
    path = build_landscape(landscape, tmp_path / "data", log=lambda _t: None)
    table = pd.read_csv(path)
    assert len(table) == n_rows * n_cols
    first_column = table[table["col"] == 0]
    rest = table[table["col"] > 0]
    assert first_column["height_p95"].between(11.5, 12.5).all()
    assert (rest["height_p95"] < 1.0).all()
    assert (first_column["n_all_8_16"] > 0).all() and (rest["n_all_8_16"] == 0).all()
    assert table[[c for c in table.columns if c.startswith("n_all_")]].to_numpy().sum() == n
    assert fake_embeddings[0]["crs"] == crs and fake_embeddings[0]["year"] == 2023
    assert len(list(folder.glob("*.las"))) == 2  # the user's files are never deleted
    assert (tmp_path / "data" / "isle" / "mdt_2m.tif").is_file()


def test_local_build_reports_a_missing_folder_or_files(tmp_path, fake_embeddings) -> None:
    from structure_from_embeddings.base.errors import ConfigError

    box = (-8.1, 40.0, -8.099, 40.001)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataError, match="no LAS/LAZ"):
        build_landscape(
            Landscape("isle", "Isle", 2023, box, source="local", laz_dir=str(empty)),
            tmp_path / "data", log=lambda _t: None,
        )
    with pytest.raises(ConfigError, match="laz_dir"):
        build_landscape(
            Landscape("isle", "Isle", 2023, box, source="local"), tmp_path / "data", log=lambda _t: None
        )


def test_local_build_reads_only_the_files_that_overlap_the_box(
    tmp_path, fake_embeddings, monkeypatch
) -> None:
    from structure_from_embeddings.geo.grid import box_grid
    from structure_from_embeddings.lidar import surfaces

    box = (-8.1000, 40.0000, -8.0990, 40.0008)
    left, top, n_rows, n_cols = box_grid(box, "EPSG:3763")
    bottom = top - n_rows * 40.0
    rng = np.random.default_rng(2)
    n = 4000
    folder = tmp_path / "island"

    def cloud(name: str, x0: float, y0: float) -> None:
        x = x0 + rng.uniform(0, n_cols * 40.0, n)
        y = y0 + rng.uniform(0, n_rows * 40.0, n)
        _write_las_at(
            folder / name, x, y, np.full(n, 50.0), np.full(n, 2), np.ones(n), offsets=(x0, y0, 0.0)
        )

    cloud("inside.las", left, bottom)
    cloud("FAR_AWAY.LAS", left + 50_000.0, bottom)  # another part of the island
    cloud("other_zone.las", left + 500_000.0, bottom)  # coordinates of another UTM zone
    opened: list[str] = []
    original = surfaces.surfaces_from_laz

    def spy(paths, **kwargs):
        paths = list(paths)
        opened.extend(Path(p).name for p in paths)
        return original(paths, **kwargs)

    monkeypatch.setattr(surfaces, "surfaces_from_laz", spy)
    messages: list[str] = []
    landscape = Landscape("isle", "Isle", 2023, box, source="local", laz_dir=str(folder))
    table = pd.read_csv(build_landscape(landscape, tmp_path / "data", log=messages.append))
    assert opened == ["inside.las"]
    assert any("1 of 3 file(s) overlap" in m for m in messages)
    assert table[[c for c in table.columns if c.startswith("n_all_")]].to_numpy().sum() == n
    record = json.loads((tmp_path / "data" / "isle" / "targets" / "points_10m.json").read_text(encoding="utf-8"))
    assert record["survey"]["files"] == 1  # the one file read

    elsewhere = Landscape(
        "none", "None", 2023, (-7.0, 39.0, -6.999, 39.001), source="local", laz_dir=str(folder)
    )
    with pytest.raises(DataError, match="overlaps the box"):
        build_landscape(elsewhere, tmp_path / "data", log=lambda _t: None)


# ---------------------------------------------------------------------- B29: the DGT branch follows the point rule


class PointRuleClient:
    """The DGT catalogue of one 40 m cell: MDT and MDS tiles made by one product's rule, and its point cloud."""

    def __init__(self, source: Path) -> None:
        self.source = source
        self.laz_requests: list[str] = []

    def download(self, bbox, collections, destination, *, area_name="area"):
        for collection in collections:
            shutil.copytree(self.source / collection, Path(destination) / collection, dirs_exist_ok=True)
        return DownloadResult(planned=2, ok=2)

    def collect_assets(self, bbox, collections):
        return {("LAZ", "tile", ".las"): ["url"]}

    def download_assets(self, assets, destination_root, *, flat=False):
        self.laz_requests.extend(item for _collection, item, _extension in assets)
        Path(destination_root).mkdir(parents=True, exist_ok=True)
        shutil.copy(self.source / "LAZ" / "tile.las", Path(destination_root))
        return DownloadResult(planned=1, ok=1)


def _tagged_tile(path: Path, array: np.ndarray, tag: str) -> None:
    _write_tile(path, array, LEFT)
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(AREA_OR_POINT=tag)


def _point_rule_cell():
    """One 40 m cell of 20 x 20 pixels (review G01). Ground at 99.7 and 100.3 in every pixel (mean 100,
    lowest 99.7); in the west half first returns at 110 and 106 (highest 110, mean 108); in the east half
    shrub first returns at 100.9, 0.9 m above the mean ground."""
    cx, cy = np.meshgrid(np.arange(20) * 2.0 + 1.0, np.arange(20) * 2.0 + 1.0)
    cx, cy = cx.ravel() + LEFT, TOP - cy.ravel()
    west = cx < LEFT + 20.0
    xs, ys, zs, cl, rn = [], [], [], [], []
    for dz in (-0.3, 0.3):  # two ground returns per pixel
        xs.append(cx + 0.4 * dz)
        ys.append(cy)
        zs.append(np.full(cx.size, 100.0 + dz))
        cl.append(np.full(cx.size, 2))
        rn.append(np.where(west, 2, 1))
    for z_top in (110.0, 106.0):  # two canopy first returns
        xs.append(cx[west] + (0.3 if z_top > 108 else -0.3))
        ys.append(cy[west])
        zs.append(np.full(west.sum(), z_top))
        cl.append(np.full(west.sum(), 5))
        rn.append(np.ones(west.sum()))
    xs.append(cx[~west])
    ys.append(cy[~west] + 0.3)
    zs.append(np.full((~west).sum(), 100.9))
    cl.append(np.full((~west).sum(), 3))
    rn.append(np.ones((~west).sum()))
    return tuple(np.concatenate(a) for a in (xs, ys, zs, cl, rn))


def _point_rule_source(root: Path, rule: str) -> Path:
    x, y, z, cl, rn = _point_rule_cell()
    _write_las(root / "LAZ" / "tile.las", x, y, z, cl, rn)
    west = np.tile(np.arange(20) < 10, (20, 1))
    if rule == "Area":  # as DGT publishes 20 landscapes: mean ground, mean first return
        mdt = np.full((20, 20), 100.0)
        mds = np.where(west, 108.0, (99.7 + 100.3 + 100.9) / 3)
    else:  # as DGT publishes Arga, Geres, Alvao, Montesinho and Barroso: lowest ground, highest first return
        mdt = np.full((20, 20), 99.7)
        mds = np.where(west, 110.0, 100.9)
    _tagged_tile(root / "MDT-2m" / "t.tif", mdt, rule)
    _tagged_tile(root / "MDS-2m" / "t.tif", mds, rule)
    return root


@pytest.mark.parametrize("rule", ["Area", "Point"], ids=["area", "point"])
def test_dgt_build_follows_the_point_rule(rule, tmp_path, fake_embeddings) -> None:
    """Review G01: whatever rule the published MDT and MDS tiles follow, a DGT landscape gets the height and
    layers of the point rule (mean ground return, highest first return) of every other source."""
    source = _point_rule_source(tmp_path / "source", rule)
    path = build_landscape(LANDSCAPE, tmp_path / "data", client=PointRuleClient(source), log=lambda _t: None)
    cell = pd.read_csv(path).set_index("cell_id").loc["tiny:r0:c0"]
    assert cell["height_p95"] == pytest.approx(10.0, abs=0.05)  # highest first return minus mean ground
    assert cell["n_all_0p5_2"] == 200  # the shrub returns of the east half only
    assert cell["n_all_0_0p5"] == 800  # every ground return
    products = json.loads((tmp_path / "data" / "tiny" / "dgt_tiles" / "terrain_products.json").read_text())
    assert products["rule"] == SURFACE_RULE
    assert products["published"] == {"MDT-2m": {"t.tif": rule}, "MDS-2m": {"t.tif": rule}}
    assert products["point_clouds"] == ["tile.las"]


def test_dgt_build_reads_the_point_clouds_of_laz_root(tmp_path, fake_embeddings) -> None:
    source = _point_rule_source(tmp_path / "source", "Area")
    downloaded = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "a", client=PointRuleClient(source),
                                             log=lambda _t: None))
    laz_root = tmp_path / "laz"
    (laz_root / "tiny").mkdir(parents=True)
    shutil.copy(source / "LAZ" / "tile.las", laz_root / "tiny" / "tile.las")
    _write_las_at(laz_root / "tiny" / "far.las", [LEFT + 9000.0], [TOP], [100.0], [2], [1],
                  offsets=(LEFT + 9000.0, TOP - 100.0, 0.0))  # a tile of the folder off the grid
    client = PointRuleClient(source)
    messages: list[str] = []
    local = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "b", client=client, laz_root=laz_root,
                                        log=messages.append))
    assert client.laz_requests == []  # nothing downloaded
    pd.testing.assert_frame_equal(local, downloaded)
    assert any("1 of 2 file(s) overlap" in m for m in messages)
    assert sorted(p.name for p in (laz_root / "tiny").iterdir()) == ["far.las", "tile.las"]  # never deleted
    products = json.loads((tmp_path / "b" / "tiny" / "dgt_tiles" / "terrain_products.json").read_text())
    assert products["point_clouds"] == ["tile.las"]
    with pytest.raises(DataError, match="no LAS/LAZ"):
        build_landscape(LANDSCAPE, tmp_path / "c", client=PointRuleClient(source), laz_root=tmp_path / "none",
                        log=lambda _t: None)


def test_dgt_build_grids_a_published_terrain_again(tmp_path, fake_embeddings) -> None:
    """A data root copied from one built over the published models (their mosaics as mdt_2m.tif and
    mds_2m.tif, counts made over them, no terrain_products.json) is gridded and counted again."""
    from structure_from_embeddings.geo.rasters import mosaic

    source = _point_rule_source(tmp_path / "source", "Point")
    clean = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "clean", client=PointRuleClient(source),
                                        log=lambda _t: None))
    folder = tmp_path / "copied" / "tiny"
    for collection, name in (("MDT-2m", "mdt_2m.tif"), ("MDS-2m", "mds_2m.tif")):
        shutil.copytree(source / collection, folder / "dgt_tiles" / collection)
        mosaic(source / collection, folder / name, "EPSG:3763")
    (folder / "targets" / "laz_counts").mkdir(parents=True)
    np.savez_compressed(folder / "targets" / "laz_counts" / "tile.npz", all=np.zeros((1, 6), np.int64),
                        first=np.zeros((1, 6), np.int64))
    again = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "copied", client=PointRuleClient(source),
                                        log=lambda _t: None))
    pd.testing.assert_frame_equal(again, clean)
    assert not list((folder / "dgt_tiles" / "LAZ").glob("*.las"))  # downloaded for both passes, then deleted
    record = json.loads((folder / "dgt_tiles" / "terrain_products.json").read_text())
    record["rule"] = "another rule"
    (folder / "dgt_tiles" / "terrain_products.json").write_bytes(json.dumps(record).encode())
    client = PointRuleClient(source)
    build_landscape(LANDSCAPE, tmp_path / "copied", client=client, log=lambda _t: None)
    assert client.laz_requests == ["tile"]  # another rule: gridded again


# ---------------------------------------------------------------------- B30: a count cache names its counting rule


def _stale_counts(path: Path, rules: int | None, subcells: int | None = 4) -> None:
    """The cache of a file holding nothing, of another counting rule (or of none, as before B30), or of the
    40 m cells (``subcells`` None, as before issue #93); the products kept beside it go, so that the build
    reads the caches."""
    from structure_from_embeddings.data.products import PRODUCT_RULES, forget_products
    from structure_from_embeddings.data.tile_counts import TileCounts, save_tile
    from structure_from_embeddings.lidar.extract import Extraction, PixelProducts

    lost = {"kept": 0, "by_class": {}, "return_numbers": True, "later": 0, "owned": 0}
    save_tile(path, TileCounts(Extraction(4, 4), PixelProducts(20, 20), (0, 0), lost, []))
    with np.load(path) as stored:
        arrays = {key: stored[key] for key in stored.files}
    arrays.pop("rules")
    if rules is not None:
        arrays["rules"] = np.array([rules])
    if subcells is None:
        arrays.pop("subcells")
    arrays["product_rules"] = np.array([PRODUCT_RULES])
    np.savez_compressed(path, **arrays)
    forget_products(path.parents[2])


def test_counts_of_another_rule_are_recounted(tmp_path, fake_embeddings) -> None:
    """A tile's counts are reused only when their cache holds the counting rule of the package
    (COUNT_RULES): a cache by name alone would keep counts made by an older rule. So is a cache of the 40 m
    cells, made before the counts were kept on their 10 m sub-cells (issue #93)."""
    from structure_from_embeddings.lidar.layers import COUNT_RULES

    source = _point_rule_source(tmp_path / "source", "Area")
    clean = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "data", client=PointRuleClient(source),
                                        log=lambda _t: None))
    cache = tmp_path / "data" / "tiny" / "targets" / "laz_counts" / "tile.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    counts = [c for c in clean.columns if c.startswith("n_")]
    for rules, subcells in ((None, 4), (COUNT_RULES - 1, 4), (COUNT_RULES, None)):
        _stale_counts(cache, rules, subcells)
        LANDSCAPE.table_path(tmp_path / "data").unlink()
        client = PointRuleClient(source)
        again = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "data", client=client, log=lambda _t: None))
        assert client.laz_requests == ["tile"]  # downloaded and counted again
        pd.testing.assert_frame_equal(again, clean)
    _stale_counts(cache, COUNT_RULES)  # the rule of the package: the cache is used as it is
    LANDSCAPE.table_path(tmp_path / "data").unlink()
    client = PointRuleClient(source)
    kept = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "data", client=client, log=lambda _t: None))
    assert client.laz_requests == [] and (kept[counts] == 0).all().all()

    laz_root = tmp_path / "laz"  # the same through _count_local, the counting of local files
    (laz_root / "tiny").mkdir(parents=True)
    shutil.copy(source / "LAZ" / "tile.las", laz_root / "tiny" / "tile.las")
    _stale_counts(cache, None)
    LANDSCAPE.table_path(tmp_path / "data").unlink()
    local = pd.read_csv(build_landscape(LANDSCAPE, tmp_path / "data", client=PointRuleClient(source),
                                        laz_root=laz_root, log=lambda _t: None))
    pd.testing.assert_frame_equal(local, clean)


# ---------------------------------------------------------------------- a table built under an earlier rule


def _local_isle(tmp_path: Path) -> Landscape:
    """A local landscape of 2 x 3 cells whose first column carries a 12 m canopy (two LAS files)."""
    from structure_from_embeddings.geo.grid import box_grid

    box = (-8.1000, 40.0000, -8.0990, 40.0008)
    left, top, n_rows, n_cols = box_grid(box, "EPSG:3763")
    rng = np.random.default_rng(1)
    n = 20_000
    x = left + rng.uniform(0, n_cols * 40.0, n)
    y = top - rng.uniform(0, n_rows * 40.0, n)
    west = x < left + 40.0
    ground = np.arange(n) % 2 == 0
    z = np.where(ground, 50.0, np.where(west, 62.0, 50.2))
    folder = tmp_path / "clouds"
    for name, part in (("one", slice(0, n // 2)), ("two", slice(n // 2, n))):
        _write_las_at(folder / f"{name}.las", x[part], y[part], z[part],
                      np.where(ground, 2, np.where(west, 5, 3))[part], np.where(ground[part], 2, 1),
                      offsets=(left, top - n_rows * 40.0, 0.0))
    return Landscape("isle", "Isle", 2023, box, crs="EPSG:3763", source="local", laz_dir=str(folder))


def test_a_build_records_its_rules_and_an_earlier_rule_is_named(tmp_path, fake_embeddings) -> None:
    """``targets/rules.json`` names the rules a table was built by; a table without it, or with other rules,
    was built under an earlier rule, and ``earlier_rule`` says why."""
    from structure_from_embeddings.data.build import RULES_FILE, earlier_rule
    from structure_from_embeddings.lidar.layers import COUNT_RULES

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    assert earlier_rule(landscape, data) == "no record of the rules it was built by"
    build_landscape(landscape, data, log=lambda _t: None)
    record_path = landscape.directory(data) / "targets" / RULES_FILE
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record == {"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES, "cell_size_m": 40.0}
    assert earlier_rule(landscape, data) is None
    record_path.write_bytes(json.dumps({**record, "cell_size_m": 10.0}).encode())  # issue #93
    assert earlier_rule(landscape, data) == "cells of 10 m in a data root of 40 m cells"
    record_path.write_bytes(json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}).encode())
    assert earlier_rule(landscape, data) is None  # a record of before issue #93: 40 m cells
    record_path.write_bytes(json.dumps({"surface_rule": "mean-ground/highest-first", "count_rules": 2}).encode())
    assert earlier_rule(landscape, data) == (
        f"terrain and surface by 'mean-ground/highest-first', now {SURFACE_RULE!r}; "
        f"heights and layers by counting rule 2, now {COUNT_RULES}")
    record_path.unlink()
    assert earlier_rule(landscape, data) == "no record of the rules it was built by"


def test_a_build_removes_the_record_of_a_provider_build_it_replaces(tmp_path, fake_embeddings) -> None:
    """Review R2-1: a table is vouched for only by the record of the path that wrote it. A build from the
    landscape's own source replaces a table of the provider registry (with --force) and removes its build.json,
    which would vouch for the new table on the next `--from-providers` run."""
    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    folder = landscape.directory(data)
    folder.mkdir(parents=True)
    (folder / "build.json").write_bytes(json.dumps({"status": "built", "grid_rule": "any"}).encode())
    build_landscape(landscape, data, log=lambda _t: None)
    assert not (folder / "build.json").exists() and (folder / "targets" / "rules.json").is_file()


def test_a_build_sets_aside_a_table_of_the_cells_values_that_misses_one_of_its_cells(tmp_path, fake_embeddings) -> None:
    """Review R2-3: once the table is written, a table of the cells' values (here the extra features) built on
    other cells is set aside, as the safeguard keeps tables; one that holds every cell stays."""
    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    cells = pd.read_csv(build_landscape(landscape, data, log=lambda _t: None))["cell_id"]
    folder = landscape.directory(data)
    pd.DataFrame({"cell_id": cells}).to_csv(folder / "baselines_40m.csv", index=False)
    pd.DataFrame({"cell_id": cells[:1]}).to_csv(folder / "extra_40m.csv", index=False)
    build_landscape(landscape, data, log=lambda _t: None)
    assert (folder / "baselines_40m.csv").is_file() and not (folder / "extra_40m.csv").exists()
    assert len(pd.read_csv(folder / "extra_40m_legacy.csv")) == 1


def test_local_surfaces_of_an_earlier_rule_are_gridded_again(tmp_path, fake_embeddings, monkeypatch) -> None:
    """Rasters of a local landscape are reused only when they were gridded by the rule of the package: with
    another surface rule, or none recorded, they are gridded again and the tiles counted again."""
    from structure_from_embeddings.data.build import RULES_FILE
    from structure_from_embeddings.lidar import surfaces

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    clean = pd.read_csv(build_landscape(landscape, data, log=lambda _t: None))
    folder = landscape.directory(data)
    calls: list[int] = []
    original = surfaces.surfaces_from_laz

    def spy(paths, **kwargs):
        calls.append(1)
        return original(paths, **kwargs)

    monkeypatch.setattr(surfaces, "surfaces_from_laz", spy)
    from structure_from_embeddings.geo.rasters import read_surfaces, write_raster

    dtm, _dsm, left, top, _pixel = read_surfaces(folder)  # a surface of an earlier rule: without the canopy
    write_raster(np.full(dtm.shape, 50.0, np.float32), folder / "mds_2m.tif", left=left, top=top, crs="EPSG:3763")
    for rule in (None, "mean-ground/highest-first"):
        record = folder / "targets" / RULES_FILE
        if rule is None:
            record.unlink()
        else:
            record.write_bytes(json.dumps({"surface_rule": rule, "count_rules": 3}).encode())
        messages: list[str] = []
        again = pd.read_csv(build_landscape(landscape, data, log=messages.append))
        assert len(calls) == (1 if rule is None else 2)
        assert any("terrain and surface of an earlier rule" in m for m in messages)
        pd.testing.assert_frame_equal(again, clean)
    build_landscape(landscape, data, log=lambda _t: None)
    assert len(calls) == 2  # the rule of the package: reused


def test_a_failed_regrid_never_leaves_published_rasters_as_point_rasters(tmp_path, fake_embeddings) -> None:
    """Review R2: the record names the rule, one raster is missing and the point clouds then fail to
    download. The published models must not be left where the gridded ones go with a record that vouches
    for them: the next build grids again (height_p95 10.0, not the 10.30 of the published Point models)."""
    from structure_from_embeddings.data.build import PRODUCTS_FILE

    class Failing(PointRuleClient):
        def download_assets(self, assets, destination_root, *, flat=False):
            return DownloadResult(planned=1, failed=1)

    source = _point_rule_source(tmp_path / "source", "Point")
    data = tmp_path / "data"
    clean = pd.read_csv(build_landscape(LANDSCAPE, data, client=PointRuleClient(source), log=lambda _t: None))
    folder = LANDSCAPE.directory(data)
    point_terrain = (folder / "mdt_2m.tif").read_bytes()
    (folder / "mds_2m.tif").unlink()
    with pytest.raises(DataError, match="failed to download"):
        build_landscape(LANDSCAPE, data, client=Failing(source), log=lambda _t: None)
    assert not (folder / "dgt_tiles" / PRODUCTS_FILE).exists()  # no record vouches for what is there
    assert (folder / "mdt_2m.tif").read_bytes() == point_terrain  # the published terrain never took its place
    again = pd.read_csv(build_landscape(LANDSCAPE, data, client=PointRuleClient(source), log=lambda _t: None))
    assert again.set_index("cell_id").loc["tiny:r0:c0", "height_p95"] == pytest.approx(10.0, abs=0.05)
    pd.testing.assert_frame_equal(again, clean)


def test_a_build_records_and_warns_of_kept_returns_whose_first_return_was_dropped(tmp_path, fake_embeddings) -> None:
    """Issue #85: 400 pulses whose first return is high noise (class 18, dropped) keep their two later
    returns: up to 800 of 20,800 kept returns (3.8%) lack their first. The build records both bounds in
    targets/returns.json and warns, naming the class, when the lower is above 2%; the targets do not change.
    (The ground returns of this cloud are numbered 2 of 2 with no first return in any file: the lower bound
    is clamped to the upper.)"""
    from structure_from_embeddings.geo.grid import box_grid

    landscape = _local_isle(tmp_path)
    clean = pd.read_csv(build_landscape(landscape, tmp_path / "clean", log=lambda _t: None))
    left, top, n_rows, n_cols = box_grid(landscape.bbox, "EPSG:3763")
    rng = np.random.default_rng(9)
    x = np.repeat(left + rng.uniform(0, n_cols * 40.0, 400), 3)
    y = np.repeat(top - rng.uniform(0, n_rows * 40.0, 400), 3)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([left, top - n_rows * 40.0, 0.0])
    noise = laspy.LasData(header)
    noise.x, noise.y, noise.z = x, y, np.tile([90.0, 50.1, 50.05], 400)
    noise.classification = np.tile([18, 3, 3], 400).astype(np.uint8)
    noise.return_number = np.tile([1, 2, 3], 400).astype(np.uint8)
    noise.number_of_returns = np.full(1200, 3, np.uint8)  # pulses of three returns
    noise.write(Path(landscape.laz_dir) / "noise.las")
    messages: list[str] = []
    noisy = pd.read_csv(build_landscape(landscape, tmp_path / "noisy", log=messages.append))
    record = json.loads((tmp_path / "noisy" / "isle" / "targets" / "returns.json").read_text(encoding="utf-8"))
    assert record == {"kept_returns": 20_800, "later_returns": 10_800, "later_owned_by_kept": 0,
                      "lost_first_lower": pytest.approx(800 / 20_800), "lost_first_upper": pytest.approx(800 / 20_800),
                      "lost_first_by_class": {"18": 800}, "return_numbers": True,
                      "sparse_first": {"below": 0.5, "cells": 0, "of": len(noisy), "share": 0.0}}
    assert any(m.startswith("isle: at least 3.8% (at most 3.8%) of the kept returns belong to pulses whose first "
                            "return was dropped; the dropped first returns are of class 18") for m in messages)
    assert "isle: 3.85% to 3.85% of the 20,800 kept returns belong to pulses whose first return was dropped" \
        in messages
    counts = [c for c in clean.columns if c.startswith("n_first_")]
    assert (noisy[counts] == clean[counts]).all().all()  # first returns: those of the clean cloud
    assert noisy["n_all_0_0p5"].sum() == clean["n_all_0_0p5"].sum() + 800  # the later returns are counted


def test_a_count_cache_without_the_lost_first_record_is_counted_again(tmp_path, fake_embeddings) -> None:
    """A cache of the counting rule but without the bound of #85 (written before it) is counted again, so that
    the bound of the landscape covers every tile."""
    source = _point_rule_source(tmp_path / "source", "Area")
    build_landscape(LANDSCAPE, tmp_path / "data", client=PointRuleClient(source), log=lambda _t: None)
    cache = tmp_path / "data" / "tiny" / "targets" / "laz_counts" / "tile.npz"
    _stale_counts(cache, None)
    with np.load(cache) as stored:
        arrays = {key: stored[key] for key in stored.files if key not in ("later", "owned")}
    from structure_from_embeddings.lidar.layers import COUNT_RULES

    np.savez_compressed(cache, **arrays, rules=np.array([COUNT_RULES]))
    client = PointRuleClient(source)
    build_landscape(LANDSCAPE, tmp_path / "data", client=client, log=lambda _t: None)
    assert client.laz_requests == ["tile"]
    record = json.loads((tmp_path / "data" / "tiny" / "targets" / "returns.json").read_text(encoding="utf-8"))
    assert {key: record[key] for key in ("kept_returns", "lost_first_upper", "lost_first_by_class")} == {
        "kept_returns": 1400, "lost_first_upper": 0.0, "lost_first_by_class": {}}
    assert record["lost_first_lower"] == 0.0 and record["sparse_first"]["of"] == 1


def test_the_return_numbers_of_a_landscape_are_those_of_any_of_its_tiles() -> None:
    """Review R2-8: one tile without return numbers (an empty file, a format without them) does not make the
    landscape one without return numbers: the flag is that of any tile, in either order, as on the block path."""
    from structure_from_embeddings.data.tile_counts import tally as _tally

    for order in ((True, False), (False, True)):
        total: dict = {}
        for numbered in order:
            _tally(total, {"kept": 10 if numbered else 0, "by_class": {}, "return_numbers": numbered, "later": 0,
                           "owned": 0})
        assert total["return_numbers"] is True and total["kept"] == 10
    none: dict = {}
    _tally(none, {"kept": 0, "by_class": {}, "return_numbers": False, "later": 0, "owned": 0})
    assert none["return_numbers"] is False


def test_a_build_records_and_warns_of_cells_with_few_pixels_of_first_return(tmp_path, fake_embeddings,
                                                                             monkeypatch) -> None:
    """Review R2-9 on the plain path: targets/returns.json records the cells of the table whose
    first_return_fraction is below the bound, and the build warns above 5% of the cells."""
    from structure_from_embeddings.lidar import layers

    landscape = _local_isle(tmp_path)
    monkeypatch.setattr(layers, "SPARSE_FIRST", 1.01)  # every cell is below it
    messages: list[str] = []
    table = pd.read_csv(build_landscape(landscape, tmp_path / "data", log=messages.append))
    record = json.loads((tmp_path / "data" / "isle" / "targets" / "returns.json").read_text(encoding="utf-8"))
    assert record["sparse_first"] == {"below": 1.01, "cells": len(table), "of": len(table), "share": 1.0}
    assert any(m.startswith(f"isle: {len(table)} of the {len(table)} cells kept (100.0%) have a first return in "
                            "fewer than half") for m in messages)


def test_a_build_keeps_the_counts_of_its_10_m_sub_cells_and_its_table_is_that_of_the_cells(tmp_path,
                                                                                          fake_embeddings) -> None:
    """Issue #93: every build keeps the 2 m terrain and surface, the pixel rasters and the extraction of the
    10 m sub-cells of its 40 m cells (targets/points_10m.npz). Its table is the table of the present build,
    byte for byte: heights and fractions from the rasters on the 40 m cells, counts those of the 40 m cells,
    which are the sums of the kept histograms."""
    from structure_from_embeddings.data.products import PIXEL_RASTERS, read_products
    from structure_from_embeddings.data.tables import write_table
    from structure_from_embeddings.geo.grid import grid_shape
    from structure_from_embeddings.geo.rasters import read_surfaces
    from structure_from_embeddings.lidar.layers import (
        LAYER_NAMES,
        canopy_height_cells,
        count_laz_returns,
    )

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    built = build_landscape(landscape, data, log=lambda _t: None)
    folder = landscape.directory(data)
    dtm, dsm, left, top, pixel = read_surfaces(folder)
    n_rows, n_cols = grid_shape(dtm.shape, pixel)
    present = canopy_height_cells("isle", dtm, dsm, left=left, top=top, pixel_m=pixel)
    grid = {"left": left, "top": top, "pixel_m": pixel, "n_rows": n_rows, "n_cols": n_cols}
    files = sorted(Path(landscape.laz_dir).glob("*.las"))
    all_counts, first_counts = (sum(parts) for parts in zip(*(count_laz_returns(f, dtm, **grid) for f in files),
                                                            strict=True))
    flat = present["row"].to_numpy() * n_cols + present["col"].to_numpy()
    for prefix, counts in (("n_all_", all_counts), ("n_first_", first_counts)):
        for i, layer in enumerate(LAYER_NAMES):
            present[f"{prefix}{layer}"] = counts[flat, i]
    present["ae_00"], present["te_000"] = present["row"] * 1.0, present["col"] * 1.0
    expected = write_table(present, tmp_path / "present.csv")
    assert built.read_bytes() == expected.read_bytes()
    kept = read_products(folder)
    assert kept is not None and (kept.extraction.rows, kept.extraction.cols) == (n_rows * 4, n_cols * 4)
    for whole, kind in ((all_counts, "all"), (first_counts, "first")):
        fine = kept.extraction.layers(kind).reshape(n_rows * 4, n_cols * 4, -1)
        sums = fine.reshape(n_rows, 4, n_cols, 4, -1).sum(axis=(1, 3)).reshape(n_rows * n_cols, -1)
        np.testing.assert_array_equal(sums, whole)
    assert (kept.left, kept.top, kept.cell_m) == (left, top, 10.0)
    assert all((folder / name).is_file() for name in PIXEL_RASTERS)
    with rasterio.open(folder / "returns_2m.tif") as src:
        assert src.read(1).sum() == all_counts.sum() and src.res == (2.0, 2.0)
    with rasterio.open(folder / "height_1m.tif") as src:
        assert src.res == (1.0, 1.0) and src.nodata == 65535


def test_a_table_at_another_cell_size_is_built_without_the_point_clouds(tmp_path, fake_embeddings) -> None:
    """Issue #93: a landscape built at 40 m keeps its products; with its point clouds gone, its tables of 20
    and 10 m cells are made from them, in the data roots of those sizes, and the record names the cell size.
    Expected from the points themselves (review L9), not from the functions that made the table: on a flat
    terrain at 50 m, the ground (0 m) and the low returns of the east (0.2 m) in the lowest layer, the canopy
    of the west (12 m, first returns) in the 8-16 m layer, each in the cell of its coordinates; the height of
    a cell 12 m in the west and 0.2 m in the east. The embeddings are read on the grid of the cells."""
    import laspy

    from structure_from_embeddings.data.cell_tables import build_cell_table
    from structure_from_embeddings.data.products import read_products
    from structure_from_embeddings.data.tables import root_cell_size, table_cell_size
    from structure_from_embeddings.geo.grid import box_grid

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    forty = pd.read_csv(build_landscape(landscape, data, log=lambda _t: None))
    points = [laspy.read(path) for path in sorted(Path(landscape.laz_dir).glob("*.las"))]
    x, y = np.concatenate([np.asarray(p.x) for p in points]), np.concatenate([np.asarray(p.y) for p in points])
    z = np.concatenate([np.asarray(p.z) for p in points])
    first = np.concatenate([np.asarray(p.return_number) for p in points]) == 1
    shutil.rmtree(landscape.laz_dir)  # the point clouds are gone
    kept = read_products(landscape.directory(data))
    left, top, _rows, _cols = box_grid(landscape.bbox, landscape.crs)
    canopy = z > 55.0
    for cell_m, factor in ((20.0, 2), (10.0, 4)):
        path = build_cell_table(landscape, data, cell_m, log=lambda _t: None)
        root = data / f"cells_{cell_m:g}m"
        assert path == root / "isle" / f"table_{cell_m:g}m.parquet" and root_cell_size(root) == cell_m
        assert table_cell_size(landscape, root) == cell_m
        table = pd.read_parquet(path)
        assert len(table) > 2 * len(forty) and np.allclose(np.diff(np.unique(table["x_center"])), cell_m)
        row, col = np.floor((top - y) / cell_m).astype(int), np.floor((x - left) / cell_m).astype(int)
        at = {(r, c): i for i, (r, c) in enumerate(zip(table["row"], table["col"], strict=True))}
        expected = np.zeros((len(table), 4), np.int64)  # all low, all canopy, first low, first canopy
        for r, c, high, is_first in zip(row, col, canopy, first, strict=True):
            if (r, c) in at:
                expected[at[r, c], int(high)] += 1
                expected[at[r, c], 2 + int(high)] += int(is_first)
        found = table[["n_all_0_0p5", "n_all_8_16", "n_first_0_0p5", "n_first_8_16"]].to_numpy()
        np.testing.assert_array_equal(found, expected)
        others = [c for c in table.columns if c.startswith(("n_all_", "n_first_")) and not c.endswith(("_0_0p5",
                                                                                                         "_8_16"))]
        assert not table[others].to_numpy().any()
        west = table["x_center"].to_numpy() < left + 40.0
        np.testing.assert_allclose(table["height_p95"], np.where(west, 12.0, 0.2), atol=1e-4)
        read = fake_embeddings[-1]
        rows40, cols40 = kept.cells_40m
        assert (read["cell_m"], read["n_rows"], read["n_cols"]) == (cell_m, rows40 * factor, cols40 * factor)
        assert (read["left"], read["top"]) == (left, top)
    with pytest.raises(ValueError, match="10, 20, 40 m, not 15"):
        build_cell_table(landscape, data, 15.0)


def test_kept_products_of_an_earlier_rule_or_none_give_no_table_at_another_cell_size(tmp_path,
                                                                                     fake_embeddings) -> None:
    """Issue #93: kept counts of another counting rule, or none (a landscape built before they were kept),
    give no 10 m table: the landscape is built again at 40 m from its point clouds, as other earlier-rule
    builds, and the error says so."""
    from structure_from_embeddings.base.errors import DataError
    from structure_from_embeddings.data.cell_tables import build_cell_table
    from structure_from_embeddings.data.products import points_path
    from structure_from_embeddings.lidar.layers import COUNT_RULES

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    build_landscape(landscape, data, log=lambda _t: None)
    path = points_path(landscape.directory(data))
    record_path = path.with_name("points_10m.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record_path.write_bytes(json.dumps({**record, "count_rules": COUNT_RULES - 1}).encode())
    with pytest.raises(DataError, match=rf"isle: kept products of an earlier rule \(counts by counting rule "
                                        rf"{COUNT_RULES - 1}, now {COUNT_RULES}\); build it again at 40 m"):
        build_cell_table(landscape, data, 10.0)
    path.unlink()
    with pytest.raises(DataError, match=r"no kept products \(the landscape was built before they were kept\)"):
        build_cell_table(landscape, data, 20.0)
    assert not (data / "cells_10m").exists() and not (data / "cells_20m").exists()


def test_a_survey_without_some_attributes_builds_and_its_record_says_which(tmp_path, fake_embeddings) -> None:
    """Issue #93: a point format without GPS time (0), files with no intensity, no scan angle, no point source
    and no vegetation class build as any other; the record of the kept products names what was absent."""
    from structure_from_embeddings.data.products import product_record, read_products
    from structure_from_embeddings.geo.grid import box_grid

    box = (-8.1000, 40.0000, -8.0990, 40.0008)
    left, top, n_rows, n_cols = box_grid(box, "EPSG:3763")
    rng = np.random.default_rng(2)
    n = 8_000
    header = laspy.LasHeader(point_format=0, version="1.2")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([left, top - n_rows * 40.0, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = left + rng.uniform(0, n_cols * 40.0, n), top - rng.uniform(0, n_rows * 40.0, n)
    ground = np.arange(n) % 4 != 0
    las.z = np.where(ground, 50.0, 50.3)
    las.classification = np.where(ground, 2, 1).astype(np.uint8)  # the rest unclassified: no vegetation class
    las.return_number = np.ones(n, np.uint8)
    las.number_of_returns = np.ones(n, np.uint8)
    (tmp_path / "bare").mkdir()
    las.write(tmp_path / "bare" / "bare.las")
    landscape = Landscape("bare", "Bare", 2023, box, crs="EPSG:3763", source="local", laz_dir=str(tmp_path / "bare"))
    table = pd.read_csv(build_landscape(landscape, tmp_path / "data", log=lambda _t: None))
    assert len(table) > 0 and (table["height_p95"] < 0.5).all()
    record = product_record(landscape.directory(tmp_path / "data"))
    assert record is not None
    assert set(record["absent"]) == {"gps_time", "intensity", "scan_angle", "point_source_ids", "vegetation_classes"}
    assert record["survey"]["point_formats"] == ["0"] and record["survey"]["gps_time"] == []
    kept = read_products(landscape.directory(tmp_path / "data"))
    assert kept is not None and kept.extraction.dropped[1].sum() == n // 4  # the unclassified returns, dropped


def test_a_regrid_that_fails_keeps_the_products_it_was_to_replace(tmp_path, fake_embeddings, monkeypatch) -> None:
    """Review H2: nothing kept is deleted before its replacement is written. A landscape whose terrain is of an
    earlier rule is gridded again; when that fails (a file that does not decode), its kept products are still
    there, as they were."""
    from structure_from_embeddings.data.build import RULES_FILE
    from structure_from_embeddings.lidar import surfaces

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    build_landscape(landscape, data, log=lambda _t: None)
    folder = landscape.directory(data)
    names = ["targets/points_10m.npz", "targets/points_10m.json", "first_2m.tif", "height_1m.tif"]
    before = {name: (folder / name).read_bytes() for name in names}
    rules = folder / "targets" / RULES_FILE
    rules.write_text(json.dumps({**json.loads(rules.read_text(encoding="utf-8")), "surface_rule": "earlier"}),
                     encoding="utf-8")

    def fails(*args, **kwargs):
        raise OSError("a file that does not decode")

    monkeypatch.setattr(surfaces, "surfaces_from_laz", fails)
    with pytest.raises(OSError, match="does not decode"):
        build_landscape(landscape, data, log=lambda _t: None)
    assert {name: (folder / name).read_bytes() for name in names} == before


def test_a_table_is_made_again_from_the_kept_products_without_the_point_clouds(tmp_path, source, fake_embeddings,
                                                                              monkeypatch) -> None:
    """Review M5: the kept products are looked at before the point clouds on every source: a local landscape
    whose files are gone, and a DGT landscape without a client (no login), make their tables again from them,
    byte for byte; an index landscape downloads nothing."""
    from structure_from_embeddings.catalog import dgt_client
    from structure_from_embeddings.data import build

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    first = build_landscape(landscape, data, log=lambda _t: None).read_bytes()
    shutil.rmtree(landscape.laz_dir)
    landscape.table_path(data).unlink()
    said: list[str] = []
    assert build_landscape(landscape, data, log=said.append).read_bytes() == first
    assert any("made from them, without its point clouds" in line for line in said)

    def no_login(*args, **kwargs):
        raise AssertionError("the kept products need no login")

    dgt_table = build_landscape(LANDSCAPE, data, client=FakeClient(source), log=lambda _t: None)
    before = dgt_table.read_bytes()
    dgt_table.unlink()
    monkeypatch.setattr(dgt_client, "DgtCddClient", no_login)
    assert build_landscape(LANDSCAPE, data, log=lambda _t: None).read_bytes() == before
    index = Landscape("isle", "Isle", 2023, landscape.bbox, crs="EPSG:3763", source="index", laz_dir=landscape.laz_dir)
    monkeypatch.setattr(build, "_index_files", no_login)
    index.table_path(data).unlink()
    assert build_landscape(index, data, log=lambda _t: None).read_bytes() == first


def test_force_reads_the_point_clouds_again(tmp_path, fake_embeddings) -> None:
    """Review L3: --force builds from the point clouds even when the kept products follow the rules (and so
    needs them); without it the products are used."""
    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    first = build_landscape(landscape, data, log=lambda _t: None).read_bytes()
    said: list[str] = []
    assert build_landscape(landscape, data, force=True, log=said.append).read_bytes() == first
    assert any("file 1/2" in line for line in said) and not any("without its point clouds" in line for line in said)
    shutil.rmtree(landscape.laz_dir)
    with pytest.raises(DataError):
        build_landscape(landscape, data, force=True, log=lambda _t: None)
    assert build_landscape(landscape, data, log=lambda _t: None).read_bytes() == first


def test_a_table_of_10_m_cells_of_other_products_is_made_again_and_refused_when_read(tmp_path,
                                                                                     fake_embeddings) -> None:
    """Review M6: the record of a 10 or 20 m table holds the stamp of the products and embeddings it was made
    from, their year and the origin of the grid. When the 40 m build has kept other products since, the table
    is not kept as current (it is made again, the earlier one set aside), and reading it before that is a data
    error, not a silent join."""
    from structure_from_embeddings.data.cell_tables import build_cell_table, cell_table_skip
    from structure_from_embeddings.data.embedding_product import save_embeddings
    from structure_from_embeddings.data.products import read_products, save_products
    from structure_from_embeddings.data.tables import cell_root, read_main_table
    from structure_from_embeddings.lidar.extract import PixelProducts

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    build_landscape(landscape, data, log=lambda _t: None)
    folder = landscape.directory(data)
    rng = np.random.default_rng(0)
    kept = read_products(folder)
    rows, cols = kept.extraction.rows, kept.extraction.cols
    codes = rng.integers(-127, 128, (64, rows, cols))
    from structure_from_embeddings.catalog.alphaearth import dequantize_embeddings

    save_embeddings(folder / "embeddings_10m.npz", dequantize_embeddings(codes).astype(np.float32),
                    np.ones((128, rows, cols), np.float32), left=kept.left, top=kept.top, year=2023)
    build_cell_table(landscape, data, 10.0, log=lambda _t: None)
    root = cell_root(data, 10.0)
    assert read_main_table(landscape, root).shape[1] > 192
    assert cell_table_skip(landscape, data, 10.0, force=False, log=lambda _t: None) is not None  # current
    save_embeddings(folder / "embeddings_10m.npz", dequantize_embeddings(codes).astype(np.float32),
                    np.ones((128, rows, cols), np.float32), left=kept.left, top=kept.top, year=2024)
    with pytest.raises(DataError, match="other kept products or embeddings"):
        read_main_table(landscape, root)
    said: list[str] = []
    assert cell_table_skip(landscape, data, 10.0, force=False, log=said.append) is None  # made again
    assert any("other kept products or embeddings" in line for line in said)
    build_cell_table(landscape, data, 10.0, log=lambda _t: None)
    assert read_main_table(landscape, root).shape[1] > 192
    kept.extraction.kept[0, 0] += 1  # products kept since by another build
    save_products(folder, kept.extraction, PixelProducts(rows * 5, cols * 5), left=kept.left, top=kept.top,
                  crs="EPSG:3763", survey={"made_by": "data build"})
    with pytest.raises(DataError, match="other kept products or embeddings"):
        read_main_table(landscape, root)


def test_the_record_of_the_returns_comes_back_from_the_kept_products(tmp_path, fake_embeddings) -> None:
    """Review L2: the counts of the returns that lost their first are kept with the products, so a build
    stopped after its products were written, and made again from them, still writes targets/returns.json."""
    from structure_from_embeddings.data.build import RETURNS_FILE

    landscape = _local_isle(tmp_path)
    data = tmp_path / "data"
    build_landscape(landscape, data, log=lambda _t: None)
    returns = landscape.directory(data) / "targets" / RETURNS_FILE
    before = json.loads(returns.read_text(encoding="utf-8"))
    returns.unlink()
    landscape.table_path(data).unlink()
    build_landscape(landscape, data, log=lambda _t: None)
    assert json.loads(returns.read_text(encoding="utf-8")) == before
