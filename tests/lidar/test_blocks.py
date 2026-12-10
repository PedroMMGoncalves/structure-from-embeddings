"""T13: the gridding rule of SPEC_v1 5.4 on a synthetic cloud, block by block."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("laspy")

from structure_from_embeddings.lidar.blocks import (  # noqa: E402
    BUFFER_M,
    ClassRule,
    CloudReadError,
    PointFile,
    cell_frame,
    grid_block,
    landscape_blocks,
)
from structure_from_embeddings.lidar.layers import LAYER_NAMES  # noqa: E402

from .scene import LEFT, LOW, SIDE, TALL, TOP, plane, write_scene, write_tile  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "src" / "structure_from_embeddings"
RULE = ClassRule(ground=(2,), exclude=(7, 18), withheld="drop")
N = round(SIDE / 40.0)


def _grid(files, *, block_m: float = 1000.0, keep_rasters: bool = False, rule: ClassRule = RULE):
    blocks = landscape_blocks(LEFT, TOP, N, N, block_m=block_m)
    results = [grid_block(files, block, rule, keep_rasters=keep_rasters) for block in blocks]
    cells = {key: np.concatenate([r.cells[key] for r in results]) for key in results[0].cells}
    return blocks, results, cell_frame("scene", cells, left=LEFT, top=TOP).sort_values("cell_id").reset_index(
        drop=True)


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> list[PointFile]:
    return [PointFile(path) for path in write_scene(tmp_path_factory.mktemp("scene"))]


def test_blocks_are_cut_at_the_kilometre_lines() -> None:
    blocks = landscape_blocks(LEFT, TOP, N, N)
    assert [(b.row0, b.col0, b.rows, b.cols) for b in blocks] == [(0, 0, 5, 5), (0, 5, 5, 8), (5, 0, 8, 5),
                                                                  (5, 5, 8, 8)]
    assert blocks[1].bounds() == (1000.0, 6000.0, 1320.0, 6200.0)
    assert blocks[1].bounds(BUFFER_M) == (980.0, 5980.0, 1340.0, 6220.0)
    whole = landscape_blocks(0.0, 2000.0, 50, 50)
    assert len(whole) == 4 and {(b.rows, b.cols) for b in whole} == {(25, 25)}
    mask = np.zeros((N, N), bool)
    mask[7, 7] = True
    assert [(b.row0, b.col0) for b in landscape_blocks(LEFT, TOP, N, N, mask=mask)] == [(5, 5)]
    with pytest.raises(Exception, match="whole number"):
        landscape_blocks(LEFT, TOP, N, N, block_m=1010.0)


def test_the_rule_gives_the_terrain_surface_cover_and_height_of_the_scene(scene) -> None:
    blocks, results, table = _grid(scene, keep_rasters=True)
    by_cell = table.set_index(["row", "col"])
    # the tall disc stands at the centre of cell (1, 2); no ground return under it: the gap is filled as a plane
    row, col = int((TOP - TALL.y) // 40), int((TALL.x - LEFT) // 40)
    tall = by_cell.loc[(row, col)]
    assert tall["height_p95"] == pytest.approx(TALL.height, abs=1e-3)
    west, north = LEFT + 40 * col, TOP - 40 * row
    inside = sum(1 for i in range(20) for j in range(20)
                 if (west + 2 * j + 1 - TALL.x) ** 2 + (north - 2 * i - 1 - TALL.y) ** 2 <= TALL.radius ** 2)
    assert tall["cover_chm_2m"] == pytest.approx(inside / 400)
    assert tall["n_all_8_16"] == inside and tall["n_all_0_0p5"] == 400 - inside  # ground only outside the disc
    assert tall["n_first_8_16"] == inside
    # a cell in the open: no canopy; the noise far above it (classes 7 and 18, withheld) is not counted
    open_cell = by_cell.loc[(9, 0)]
    assert open_cell["height_p95"] == pytest.approx(0.0, abs=1e-3) and open_cell["cover_chm_2m"] == 0.0
    assert open_cell[[f"n_all_{layer}" for layer in LAYER_NAMES]].sum() == 400 == open_cell["n_all_0_0p5"]
    # the low disc's ground returns are second returns: all returns hold them, first returns do not
    low = by_cell.loc[(round((TOP - LOW.y) // 40) - 1, round((LOW.x - LEFT) // 40) - 1)]  # north-west of its centre
    assert low["height_p95"] == pytest.approx(LOW.height, abs=1e-3)
    assert low["n_all_4_8"] > 0 and low["n_all_0_0p5"] == 400
    assert low["n_first_0_0p5"] == 400 - low["n_first_4_8"]
    # the terrain of the first block is the plane, also where the tall disc left no ground return
    first = results[0]
    assert first.terrain is not None and first.surface is not None
    centres_x = LEFT + 1.0 + 2.0 * np.arange(first.terrain.shape[1])
    centres_y = TOP - 1.0 - 2.0 * np.arange(first.terrain.shape[0])
    expected = plane(centres_x[np.newaxis, :], centres_y[:, np.newaxis])
    np.testing.assert_allclose(first.terrain, expected, atol=2e-3)
    assert np.nanmax(first.surface - first.terrain) == pytest.approx(TALL.height, abs=2e-3)  # never the noise
    assert first.points["withheld"] > 0 and first.points["excluded"] > 0
    assert len(table) == N * N
    # the months count the kept points of each block's own cells, never those of its buffer
    counted = int(table[[f"n_all_{layer}" for layer in LAYER_NAMES]].to_numpy().sum())
    assert sum(r.months["2023-07"] for r in results) == counted
    assert {month for r in results for month in r.months} == {"2023-07"}


def test_two_blocks_equal_one(scene) -> None:
    _blocks, _results, by_four = _grid(scene)
    one_blocks, _results, by_one = _grid(scene, block_m=4000.0)
    assert len(one_blocks) == 1
    assert by_four.equals(by_one)


def test_a_las_file_and_a_laz_file_give_the_same_cells(tmp_path: Path, scene) -> None:
    las = [PointFile(p) for p in write_scene(tmp_path / "las", suffix=".las")]
    assert _grid(las)[2].equals(_grid(scene)[2])


def test_a_block_without_points_or_without_ground_has_no_cell(tmp_path: Path) -> None:
    far = [PointFile(write_tile(tmp_path / "far.laz", 50_000.0, 50_000.0, 100.0, ()))]
    (block,) = landscape_blocks(LEFT, TOP, 2, 2)
    result = grid_block(far, block, RULE)
    assert result.n_cells == 0 and result.points["read"] == 0
    noise_only = ClassRule(ground=(2,), exclude=(2, 7, 18))
    assert grid_block([PointFile(write_tile(tmp_path / "near.laz", LEFT, TOP - 80.0, 80.0, ()))], block,
                      noise_only).n_cells == 0


def test_the_kept_classes_are_ground_and_vegetation_less_the_excluded() -> None:
    assert ClassRule(ground=(2,), exclude=(7, 18)).kept == (2, 3, 4, 5)
    assert ClassRule(ground=(2, 8), exclude=(3,)).kept == (2, 4, 5, 8)
    assert ClassRule(ground=(2, 8), exclude=(3,)).canopy == (4, 5)
    assert ClassRule.from_entry({"ground": [2], "exclude": [7, 12, 18], "withheld": "keep"}).withheld == "keep"
    named = ClassRule.from_entry({"ground": [2], "vegetation": [1], "exclude": [7, 18]})
    assert (named.vegetation, named.kept, named.canopy) == ((1,), (1, 2), (1,))
    assert named.record()["vegetation"] == [1] and ClassRule((2,)).record()["vegetation"] == [3, 4, 5]


def test_the_vegetation_classes_of_the_entry_hold_the_canopy(tmp_path: Path, scene) -> None:
    """Canopy in class 1 under ``vegetation: [1]`` grids as canopy in class 5 under the ASPRS default."""
    unclassified = [PointFile(p) for p in write_scene(tmp_path / "class1", canopy_class=1)]
    _blocks, results, table = _grid(unclassified, rule=ClassRule(ground=(2,), exclude=(7, 18), vegetation=(1,)))
    assert table.equals(_grid(scene)[2])
    assert sum(r.classes[1] for r in results) > 0 and not any(r.classes[5] for r in results)  # withheld 5 left out
    _blocks, default, bare = _grid(unclassified)  # the default rule drops the canopy: no height, no cover
    assert (bare["height_p95"].abs().max(), bare["cover_chm_2m"].max()) == (pytest.approx(0.0, abs=1e-3), 0.0)
    assert sum(r.classes[1] for r in default) == sum(r.classes[1] for r in results)


def test_a_file_cut_part_way_is_a_read_error(tmp_path: Path) -> None:
    path = write_tile(tmp_path / "cut.laz", LEFT, TOP - 200.0, 200.0, ())
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    (block,) = landscape_blocks(LEFT, TOP, 5, 5)
    with pytest.raises(CloudReadError, match="cut.laz"):
        grid_block([PointFile(path)], block, RULE)


def test_no_published_raster_in_the_build_path() -> None:
    """The point path never reads a published terrain or surface model (T13).

    It may write its own 2 m rasters (when point clouds are kept) but imports
    no reader of published models: neither the DGT catalogue and its terrain
    collections, nor the mosaic and the surface readers of ``geo.rasters``.
    """
    modules = ["lidar/blocks.py", "data/point_targets.py", "data/provider_build.py"]
    banned_modules = {"catalog.dgt", "catalog.dgt_client", "catalog.height_map", "catalog.tile_index"}
    banned_names = {"mosaic", "read_surfaces", "surfaces_exist", "read_grid", "TERRAIN_COLLECTIONS", "DgtCddClient"}
    seen = 0
    for name in modules:
        path = ROOT / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        seen += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                module = node.module.lstrip(".")
                assert not any(module == m or module == m.split(".")[-1] or module.endswith("." + m.split(".")[-1])
                               and m.split(".")[0] in module for m in banned_modules), f"{name} imports {module}"
                assert not banned_names & {alias.name for alias in node.names}, f"{name} imports a reader"
            if isinstance(node, ast.Name | ast.Attribute):
                text = node.id if isinstance(node, ast.Name) else node.attr
                assert text not in banned_names, f"{name} uses {text}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "MDT-2m" not in node.value and "MDS-2m" not in node.value, f"{name}: {node.value!r}"
    assert seen == len(modules)


def test_ground_returns_count_in_the_lowest_layer_of_a_block(tmp_path: Path) -> None:
    """Review F02 on the block path: two ground returns in every pixel, 0.6 m below and above their mean
    (the terrain); the upper one is ground, not 0.5-2 m vegetation."""
    import laspy

    cx, cy = (a.ravel() for a in np.meshgrid(LEFT + 1.0 + 2.0 * np.arange(20), TOP - 1.0 - 2.0 * np.arange(20)))
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([LEFT, TOP - 40.0, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = np.r_[cx - 0.3, cx + 0.3], np.r_[cy, cy]
    las.z = np.r_[np.full(cx.size, 99.4), np.full(cx.size, 100.6)]
    las.classification = np.full(2 * cx.size, 2, np.uint8)
    las.return_number = np.ones(2 * cx.size, np.uint8)
    las.number_of_returns = np.ones(2 * cx.size, np.uint8)
    las.write(tmp_path / "ground.las")
    (block,) = landscape_blocks(LEFT, TOP, 1, 1)
    cells = grid_block([PointFile(tmp_path / "ground.las")], block, RULE).cells
    assert cells["n_all_0_0p5"].tolist() == [800] and cells["n_all_0p5_2"].tolist() == [0]


def test_heights_on_a_slope_are_above_the_bilinear_terrain_across_block_lines(tmp_path: Path) -> None:
    """Review G02 on the block path: grass 0.3 m above a 35 degree slope, in a landscape across the
    1000 m lines of x and y; the cloud reaches 20 m past the grid, as tiles reach past a landscape.
    Measured against the pixel that holds them, the grass returns reach the 0.5-2 m layer and the
    surface reads tan(35) m too high; against the bilinear terrain they stay below 0.5 m, and four
    blocks give what one does."""
    import laspy

    rng = np.random.default_rng(5)
    left, top, side = 940.0, 6060.0, 120.0
    n = int(10 * (side + 40.0) ** 2)
    xg, yg = rng.uniform(left - 20.0, left + side + 20.0, n), rng.uniform(top - side - 20.0, top + 20.0, n)
    xv, yv = rng.uniform(left - 20.0, left + side + 20.0, n), rng.uniform(top - side - 20.0, top + 20.0, n)
    slope = np.tan(np.radians(35.0))
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([left - 20.0, top - side - 20.0, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = np.r_[xg, xv], np.r_[yg, yv]
    las.z = np.r_[300.0 + slope * (xg - left), 300.3 + slope * (xv - left)]
    las.classification = np.r_[np.full(n, 2), np.full(n, 3)].astype(np.uint8)
    las.return_number = np.ones(2 * n, np.uint8)
    las.number_of_returns = np.ones(2 * n, np.uint8)
    las.write(tmp_path / "slope.las")
    files = [PointFile(tmp_path / "slope.las")]
    tables = []
    for block_m in (1000.0, 4000.0):
        blocks = landscape_blocks(left, top, 3, 3, block_m=block_m)
        results = [grid_block(files, block, RULE) for block in blocks]
        cells = {key: np.concatenate([r.cells[key] for r in results]) for key in results[0].cells}
        tables.append(cell_frame("slope", cells, left=left, top=top).sort_values("cell_id").reset_index(drop=True))
    four, one = tables
    assert len(landscape_blocks(left, top, 3, 3)) == 4 and len(four) == 9
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(four, one)
    counts = four[[f"n_all_{layer}" for layer in LAYER_NAMES]].to_numpy()
    assert counts[:, 1].sum() / counts.sum() < 0.01
    assert four["height_p95"].between(0.2, 0.45).all() and (four["cover_chm_2m"] == 0).all()


def test_the_block_path_gives_the_targets_of_the_plain_path(tmp_path: Path) -> None:
    """Review T1: the block path of provider landscapes and the plain path of local landscapes
    (``surfaces_from_laz``, ``canopy_height_cells`` and ``count_laz_returns`` over the whole grid) give the
    same targets, on a 25 degree slope with ground, shrubs and trees and a cloud that reaches 30 m past a grid
    across the 1000 m lines (four blocks). They differ only where the grid ends, where the plain path ignores
    the points past it and the block path reads its buffer, and by the float32 elevations and the positions in
    1/65536 of a pixel that the blocks keep: measured, at most 2 returns of about 19,000 per cell and layer
    and 4.7 mm of height; the test allows 5 returns and 1 cm."""
    import laspy

    from structure_from_embeddings.lidar.layers import canopy_height_cells, count_laz_returns
    from structure_from_embeddings.lidar.surfaces import surfaces_from_laz

    left, top, n, margin, side = 920.0, 6080.0, 4, 30.0, 160.0
    rng = np.random.default_rng(7)
    count = int(12 * (side + 2 * margin) ** 2)
    x = rng.uniform(left - margin, left + side + margin, count)
    y = rng.uniform(top - side - margin, top + margin, count)
    kind = rng.random(count)
    height = np.where(kind < 0.4, 0.0, np.where(kind < 0.6, rng.uniform(0.2, 1.8, count),
                                                 rng.uniform(2.0, 18.0, count)))
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([left - margin, top - side - margin, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = x, y
    las.z = 300.0 + np.tan(np.radians(25.0)) * (x - left) + 0.1 * (y - top) + height
    las.classification = np.where(kind < 0.4, 2, np.where(kind < 0.6, 3, 5)).astype(np.uint8)
    las.return_number = np.where((kind >= 0.4) | (rng.random(count) < 0.5), 1, 2).astype(np.uint8)
    las.number_of_returns = np.full(count, 2, np.uint8)
    las.write(tmp_path / "slope.las")
    path = tmp_path / "slope.las"

    dtm, dsm = surfaces_from_laz([path], left=left, top=top, n_rows=n * 20, n_cols=n * 20)
    plain = canopy_height_cells("s", dtm, dsm, left=left, top=top, pixel_m=2.0).set_index(["row", "col"])
    all_counts, first_counts = count_laz_returns(path, dtm, left=left, top=top, pixel_m=2.0, n_rows=n, n_cols=n)
    blocks = landscape_blocks(left, top, n, n)
    results = [grid_block([PointFile(path)], block, ClassRule(ground=(2,), withheld="keep")) for block in blocks]
    cells = {key: np.concatenate([r.cells[key] for r in results]) for key in results[0].cells}
    gridded = cell_frame("s", cells, left=left, top=top).set_index(["row", "col"]).loc[plain.index]
    assert len(blocks) == 4 and len(plain) == len(gridded) == n * n
    np.testing.assert_allclose(gridded["height_p95"], plain["height_p95"], atol=0.01, rtol=0)
    np.testing.assert_allclose(gridded["cover_chm_2m"], plain["cover_chm_2m"], atol=0.005, rtol=0)
    np.testing.assert_allclose(gridded["valid_fraction"], plain["valid_fraction"], atol=0, rtol=0)
    np.testing.assert_allclose(gridded["first_return_fraction"], plain["first_return_fraction"], atol=0.005, rtol=0)
    flat = (plain.index.get_level_values(0) * n + plain.index.get_level_values(1)).to_numpy()
    for i, layer in enumerate(LAYER_NAMES):
        assert np.abs(gridded[f"n_all_{layer}"].to_numpy() - all_counts[flat, i]).max() <= 5, layer
        assert np.abs(gridded[f"n_first_{layer}"].to_numpy() - first_counts[flat, i]).max() <= 5, layer
    assert all_counts.sum(axis=1).min() > 15_000  # every cell holds the cloud


def _noise_first_tile(path: Path, left: float, top: float, *, pulses: int = 5, singles: int = 180) -> Path:
    """``singles`` single ground returns and ``pulses`` pulses of 3 returns whose first return is high noise
    (class 18) and whose two later returns are kept vegetation, all inside the 200 m square at (left, top)."""
    import laspy

    rng = np.random.default_rng(11)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([left, top - 200.0, 0.0])
    las = laspy.LasData(header)
    las.x = np.r_[rng.uniform(left + 10, left + 190, singles), np.repeat(rng.uniform(left + 10, left + 190, pulses), 3)]
    las.y = np.r_[rng.uniform(top - 190, top - 10, singles), np.repeat(rng.uniform(top - 190, top - 10, pulses), 3)]
    las.z = np.r_[np.full(singles, 100.0), np.tile([130.0, 104.0, 101.0], pulses)]
    las.classification = np.r_[np.full(singles, 2), np.tile([18, 5, 3], pulses)].astype(np.uint8)
    las.return_number = np.r_[np.ones(singles), np.tile([1, 2, 3], pulses)].astype(np.uint8)
    las.number_of_returns = np.r_[np.ones(singles), np.full(3 * pulses, 3)].astype(np.uint8)
    las.write(path)
    return path


def test_a_block_reports_kept_returns_whose_first_return_was_dropped(tmp_path: Path) -> None:
    """Issue #85 on the block path: 190 kept returns of the block's own cells, 10 of them in pulses whose first
    return (class 18, excluded) was dropped; the counts do not change."""
    tile = _noise_first_tile(tmp_path / "noise.las", LEFT, TOP)
    (block,) = [b for b in landscape_blocks(LEFT, TOP, N, N) if (b.row0, b.col0) == (0, 0)]
    result = grid_block([PointFile(tile)], block, RULE)
    assert result.points["kept_own"] == 190 and dict(result.lost) == {18: 10}
    assert result.points["return_numbers"] == 1


def test_points_flagged_as_overlap_are_dropped(tmp_path: Path) -> None:
    """Issue #86 on the block path: a second flight line flagged as overlap leaves the cells unchanged."""
    from .test_surfaces import _single_line_and_overlap

    single, overlap = _single_line_and_overlap(tmp_path)
    (block,) = landscape_blocks(0.0, 40.0, 1, 1)
    one = grid_block([PointFile(single)], block, RULE)
    two = grid_block([PointFile(overlap)], block, RULE)
    assert all(np.array_equal(one.cells[k], two.cells[k]) for k in one.cells)
    assert two.points["overlap"] == 8_000 and one.points["overlap"] == 0


def test_a_block_gives_return_numbers_when_any_of_its_points_has_one(tmp_path: Path) -> None:
    """Review R2-8 on the block path: the return numbers are read over every point, as on the plain path; a
    block of a second flight line only (every point flagged as overlap) still gives them."""
    import laspy

    from .test_surfaces import _single_line_and_overlap

    single, _overlap = _single_line_and_overlap(tmp_path)
    las = laspy.read(single)
    las.overlap = np.ones(len(las.points), bool)
    las.write(tmp_path / "flagged.las")
    (block,) = landscape_blocks(0.0, 40.0, 1, 1)
    result = grid_block([PointFile(tmp_path / "flagged.las")], block, RULE)
    assert result.points["kept_own"] == 0 and result.points["return_numbers"] == 1


def _sparse_cloud(path: Path, left: float, top: float, side: float) -> Path:
    """A sparse cloud inside a 4 x 4 cell grid (0.3 returns per m², so about a third of the 2 m pixels hold no
    return): a hole without returns over cell (1, 1) and the west half of cell (1, 2); a 10 m strip without
    returns across cell (2, 2); cell (3, 3) reached only by later returns (no first return); elsewhere ground,
    first returns of trees and later returns of shrubs alone, so that many pixels hold later returns only."""
    import laspy

    rng = np.random.default_rng(23)
    count = int(0.3 * side * side)
    x = rng.uniform(left + 0.01, left + side - 0.01, count)
    y = rng.uniform(top - side + 0.01, top - 0.01, count)
    col, row = (x - left) // 40.0, (top - y) // 40.0
    hole = ((row == 1) & ((col == 1) | ((col == 2) & (x - left < 100.0)))) | (
        (row == 2) & (col == 2) & ((top - y) % 40.0 > 15.0) & ((top - y) % 40.0 < 25.0))
    x, y, row, col = x[~hole], y[~hole], row[~hole], col[~hole]
    kind = rng.random(x.size)
    ground, shrub = kind < 0.35, (kind >= 0.35) & (kind < 0.6)
    height = np.where(ground, 0.0, np.where(shrub, rng.uniform(0.3, 1.8, x.size), rng.uniform(3.0, 16.0, x.size)))
    later = shrub | (ground & (rng.random(x.size) < 0.5)) | ((row == 3) & (col == 3))
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([left, top - side, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = x, y
    las.z = 200.0 + 0.2 * (x - left) + height
    las.classification = np.where(ground, 2, np.where(shrub, 3, 5)).astype(np.uint8)
    las.return_number = np.where(later, 2, 1).astype(np.uint8)
    las.number_of_returns = np.full(x.size, 2, np.uint8)
    las.write(path)
    return path


def test_the_block_path_gives_the_targets_of_the_plain_path_on_a_sparse_cloud(tmp_path: Path) -> None:
    """Review R2-11: the pin above holds about 48 returns per pixel, so the support and the first-return
    fraction are 1 in every cell there. Here a sparse cloud (pixels without a first return, pixels without any
    return, a hole, a cell of later returns only) gives both below 1, and the two paths keep the same cells
    with the same support, first-return fraction and cover. The cloud stays inside the grid, where the plain
    path, which ignores points past the grid, and the block path, which reads its buffer, see the same returns.

    Height and counts differ a little: two thirds of the pixels hold no ground return and take the terrain of
    the gap fill (``surfaces.fill_gaps``), a triangulation of the known pixels of the window, which is the
    grid on the plain path and the buffered block on the block path. Measured: the terrain is the same on
    every pixel with ground and differs by more than 1 cm on 364 of the 3,907 filled pixels (up to 0.22 m),
    height_p95 by up to 0.064 m (5 of 13 cells above 1 mm) and the counts by 1 return; the test allows 0.1 m
    and 2 returns."""
    from structure_from_embeddings.lidar.layers import canopy_height_cells, count_laz_returns
    from structure_from_embeddings.lidar.surfaces import surfaces_from_laz

    left, top, n = 920.0, 6080.0, 4
    path = _sparse_cloud(tmp_path / "sparse.las", left, top, n * 40.0)
    dtm, dsm = surfaces_from_laz([path], left=left, top=top, n_rows=n * 20, n_cols=n * 20)
    plain = canopy_height_cells("s", dtm, dsm, left=left, top=top, pixel_m=2.0).set_index(["row", "col"])
    all_counts, first_counts = count_laz_returns(path, dtm, left=left, top=top, pixel_m=2.0, n_rows=n, n_cols=n)
    blocks = landscape_blocks(left, top, n, n)
    results = [grid_block([PointFile(path)], block, ClassRule(ground=(2,), withheld="keep")) for block in blocks]
    cells = {key: np.concatenate([r.cells[key] for r in results]) for key in results[0].cells}
    gridded = cell_frame("s", cells, left=left, top=top).set_index(["row", "col"]).sort_index()
    plain = plain.sort_index()
    assert len(blocks) == 4 and list(gridded.index) == list(plain.index)
    kept = set(plain.index)
    assert not {(1, 1), (1, 2), (3, 3)} & kept and (2, 2) in kept  # the hole, the half hole, later returns only
    assert plain.loc[(2, 2), "valid_fraction"] < 0.95 and plain["first_return_fraction"].max() < 0.9
    np.testing.assert_allclose(gridded["valid_fraction"], plain["valid_fraction"], atol=0, rtol=0)
    np.testing.assert_allclose(gridded["first_return_fraction"], plain["first_return_fraction"], atol=0, rtol=0)
    np.testing.assert_allclose(gridded["cover_chm_2m"], plain["cover_chm_2m"], atol=0, rtol=0)
    np.testing.assert_allclose(gridded["height_p95"], plain["height_p95"], atol=0.1, rtol=0)
    flat = (plain.index.get_level_values(0) * n + plain.index.get_level_values(1)).to_numpy()
    for i, layer in enumerate(LAYER_NAMES):
        assert np.abs(gridded[f"n_all_{layer}"].to_numpy() - all_counts[flat, i]).max() <= 2, layer
        assert np.abs(gridded[f"n_first_{layer}"].to_numpy() - first_counts[flat, i]).max() <= 2, layer


def test_the_grid_rule_moves_with_the_surface_rule_and_with_the_counting_rule() -> None:
    """Review R2-13: the grid rule of provider landscapes (``build.json`` and the stamp of every block) named
    only the counting rule, so a new surface rule without a new counting rule would have reused the blocks and
    tables of the earlier one. It is made of both."""
    from structure_from_embeddings.lidar import blocks
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    assert blocks.grid_rule(SURFACE_RULE, COUNT_RULES) == blocks.GRID_RULE
    assert SURFACE_RULE in blocks.GRID_RULE and blocks.GRID_RULE.endswith(f"/count-{COUNT_RULES}")
    assert blocks.grid_rule(f"{SURFACE_RULE}/next", COUNT_RULES) != blocks.GRID_RULE
    assert blocks.grid_rule(SURFACE_RULE, COUNT_RULES + 1) != blocks.GRID_RULE


def test_the_two_paths_keep_the_same_products(tmp_path: Path) -> None:
    """Issue #93: the block path and the plain path keep the same products of a cloud (the dense slope of the
    pin above, with attributes: intensity, scan angle, two flight lines, GPS time and a dropped class). The
    statistics of every kept return, the dropped classes and the 2 m counts are equal; the histograms hold
    the same returns per cell and group, binned on the heights of each path's terrain (they differ by up to
    4.7 mm, pin above), so a return near a bin edge can change bins: measured, 0.18% of the vegetation
    returns of a cell inside the grid and 4.6% of a cell on its edge, where the terrains differ most; the test
    allows 1% and 5%. The ground returns lie on the terrain, millimetres either side of the 0 m edge, so only
    their counts are pinned."""
    import laspy

    from structure_from_embeddings.lidar.extract import Extraction, PixelProducts
    from structure_from_embeddings.lidar.layers import count_laz_returns
    from structure_from_embeddings.lidar.surfaces import surfaces_from_laz

    left, top, n, side = 920.0, 6080.0, 4, 160.0
    rng = np.random.default_rng(31)
    count = int(10 * side * side)
    x, y = rng.uniform(left, left + side, count), rng.uniform(top - side, top, count)
    kind = rng.random(count)
    height = np.where(kind < 0.4, 0.0, np.where(kind < 0.6, rng.uniform(0.2, 1.8, count), rng.uniform(2.0, 18.0, count)))
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([left, top - side, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = x, y
    las.z = 300.0 + 0.3 * (x - left) + height
    las.classification = np.where(kind < 0.4, 2, np.where(kind < 0.6, 3, np.where(kind < 0.97, 5, 6))).astype(np.uint8)
    las.return_number = np.where((kind >= 0.4) | (rng.random(count) < 0.5), 1, 2).astype(np.uint8)
    las.number_of_returns = np.full(count, 2, np.uint8)
    las.intensity = rng.integers(0, 4000, count).astype(np.uint16)
    las.scan_angle = rng.integers(-3000, 3000, count).astype(np.int16)
    las.point_source_id = np.where(x < left + 70.0, 11, 12).astype(np.uint16)
    las.gps_time = rng.uniform(3.0e8, 3.0e8 + 600.0, count)
    las.write(tmp_path / "slope.las")
    path = tmp_path / "slope.las"

    dtm, _dsm = surfaces_from_laz([path], left=left, top=top, n_rows=n * 20, n_cols=n * 20)
    plain, plain_pixels = Extraction(n * 4, n * 4), PixelProducts(n * 20, n * 20)
    count_laz_returns(path, dtm, left=left, top=top, pixel_m=2.0, n_rows=n, n_cols=n, subcells=4,
                      extraction=plain, pixels=plain_pixels)
    blocks, block_pixels = Extraction(n * 4, n * 4), PixelProducts(n * 20, n * 20)
    for block in landscape_blocks(left, top, n, n):
        result = grid_block([PointFile(path)], block, ClassRule(ground=(2,), withheld="keep"))
        assert result.extraction is not None and result.pixels is not None
        blocks.paste(result.extraction, block.row0 * 4, block.col0 * 4)
        block_pixels.paste(result.pixels, block.row0 * 20, block.col0 * 20)
    plain.finish()
    blocks.finish()
    for name in ("kept", "return_number", "pulse_returns", "withheld", "overlap"):
        np.testing.assert_array_equal(getattr(blocks, name), getattr(plain, name), err_msg=name)
    np.testing.assert_allclose(blocks.scan_sum, plain.scan_sum, rtol=1e-12)
    np.testing.assert_array_equal(blocks.scan_max, plain.scan_max)
    np.testing.assert_array_equal(blocks.gps_min, plain.gps_min)
    np.testing.assert_array_equal(blocks.source_counts(), plain.source_counts())
    assert set(blocks.dropped) == set(plain.dropped) == {6}
    np.testing.assert_array_equal(blocks.dropped[6], plain.dropped[6])
    for name in ("first", "returns", "ground", "intensity"):
        np.testing.assert_array_equal(getattr(block_pixels, name), getattr(plain_pixels, name), err_msg=name)
    vegetation = ("class_3", "class_4", "class_5", "other")
    for kind in ("all", "first", "last", "single"):
        np.testing.assert_array_equal(blocks.histogram(kind).sum(axis=1), plain.histogram(kind).sum(axis=1))
        np.testing.assert_array_equal(blocks.histogram(kind, ("ground",)).sum(axis=1),
                                      plain.histogram(kind, ("ground",)).sum(axis=1))
        a, b = blocks.histogram(kind, vegetation), plain.histogram(kind, vegetation)
        moved = (np.abs(a - b).sum(axis=1) / 2 / np.maximum(b.sum(axis=1), 1)).reshape(n * 4, n * 4)
        edge = np.zeros_like(moved, bool)
        edge[[0, -1], :] = edge[:, [0, -1]] = True
        assert moved[~edge].max() <= 0.01 and moved[edge].max() <= 0.05, kind
    assert plain.kept[:, 0].min() > 800 and set(plain.source_counts()) == {1, 2}
