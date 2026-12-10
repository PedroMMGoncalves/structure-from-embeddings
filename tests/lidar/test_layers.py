"""The canopy-height cells at their boundaries: a non-uniform p95, the valid share, cover on finite pixels."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.lidar.layers import MIN_VALID_FRACTION, canopy_height_cells

GRID = {"left": 0.0, "top": 40.0, "pixel_m": 2.0}  # one 40 m cell of 20 x 20 pixels


def _cell(dsm: np.ndarray):
    return canopy_height_cells("t", np.zeros((20, 20)), dsm, **GRID)


def test_a_non_uniform_cell_takes_the_interpolated_95th_percentile() -> None:
    heights = np.arange(400).reshape(20, 20) / 20.0  # 0, 0.05, ..., 19.95 m
    cells = _cell(heights)
    assert len(cells) == 1
    # the 95th percentile of 400 values lies at rank 379.05: 18.95 + 0.05 * 0.05
    assert cells["height_p95"].iloc[0] == pytest.approx(18.9525)
    assert cells["cover_chm_2m"].iloc[0] == 359 / 400  # 2.05 m and above; 2.0 m is not above 2 m


def test_a_cell_needs_four_fifths_of_its_pixels() -> None:
    """The valid fraction is the share of pixels on the support of the data, where the terrain has a value;
    a pixel without a surface (no first return) still counts as valid (#84)."""
    assert MIN_VALID_FRACTION == 0.8
    surface = np.full((20, 20), 5.0)
    kept = np.zeros((20, 20))
    kept[:4, :] = np.nan  # 80 of 400 pixels outside the support: 0.8 valid
    assert list(canopy_height_cells("t", kept, surface, **GRID)["valid_fraction"]) == [0.8]
    dropped = np.zeros((20, 20))
    dropped[:5, :] = np.nan  # 100 outside: 0.75 valid
    assert canopy_height_cells("t", dropped, surface, **GRID).empty
    no_first = np.full((20, 20), 5.0)
    no_first[:10, :] = np.nan  # half the pixels without a first return: still valid
    (cell,) = _cell(no_first).to_dict("records")
    assert cell["valid_fraction"] == 1.0 and cell["first_return_fraction"] == 0.5 and cell["height_p95"] == 5.0


def test_cover_counts_the_finite_pixels_and_is_strictly_above_two_metres() -> None:
    dsm = np.full((20, 20), 1.0)
    dsm[:4, :] = np.nan  # 320 finite pixels
    dsm[4:12, :] = 6.0  # 160 of them above 2 m
    assert _cell(dsm)["cover_chm_2m"].iloc[0] == 0.5  # 160 / 320, not 160 / 400
    assert _cell(np.full((20, 20), 2.0))["cover_chm_2m"].iloc[0] == 0.0
    assert _cell(np.full((20, 20), 2.0))["height_p95"].iloc[0] == 2.0


def _write_ground(path, x, y, z) -> None:
    laspy = pytest.importorskip("laspy")
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([1000.0, 4900.0, 0.0])
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = np.full(len(x), 2, np.uint8)  # every return is ground: there is no vegetation
    las.return_number = np.ones(len(x), np.uint8)
    las.number_of_returns = np.ones(len(x), np.uint8)
    las.write(path)


def test_bare_ground_has_no_shrub_layer_whatever_the_terrain_offset(tmp_path) -> None:
    """Review F02: class-2 returns are ground wherever they lie above the terrain model. Three cells of
    bare ground: one return at 0.6 m among 2,999 at 0 m; ground 0.45 +- 0.25 m above a terrain model
    lower than the returns (as the lowest-ground DGT models are); ground 0 +- 0.25 m. None has a shrub
    layer (the second gave 1337 returns in 0.5-2 m, a share of 0.446 and shrub 0.59)."""
    from structure_from_embeddings.data.targets import derive_targets
    from structure_from_embeddings.lidar.layers import LAYER_NAMES, count_laz_returns

    rng = np.random.default_rng(0)
    n = 3000
    x0, y0 = rng.uniform(1001, 1039, n), rng.uniform(4961, 4999, n)
    z0 = np.full(n, 100.0)
    z0[0] = 100.6
    x = np.concatenate([x0, x0 + 40, x0 + 80])
    z = np.concatenate([z0, 100.0 + rng.normal(0.45, 0.25, n), 100.0 + rng.normal(0.0, 0.25, n)])
    _write_ground(tmp_path / "bare.las", x, np.concatenate([y0, y0, y0]), z)
    all_counts, first_counts = count_laz_returns(
        tmp_path / "bare.las", np.full((20, 60), 100.0), left=1000.0, top=5000.0, pixel_m=2.0, n_rows=1, n_cols=3
    )
    table = pd.DataFrame(all_counts, columns=[f"n_all_{k}" for k in LAYER_NAMES])
    table[[f"n_first_{k}" for k in LAYER_NAMES]] = first_counts
    table["height_p95"] = 0.0
    table["cell_id"] = ["one return at 0.6 m", "terrain 0.45 m low", "terrain at the ground"]
    derived = derive_targets(table, min_returns=2000)
    assert list(derived["n_all_0p5_2"]) == [0, 0, 0]
    assert list(derived["share_0p5_2"]) == [0.0, 0.0, 0.0]
    assert list(derived["shrub"]) == [0.0, 0.0, 0.0]
    assert list(derived["n_all_0_0p5"]) == [n, n, n] and list(derived["cover"]) == [0.0, 0.0, 0.0]


def test_ground_counts_in_the_lowest_layer_and_vegetation_by_its_height() -> None:
    from structure_from_embeddings.lidar.layers import count_returns

    x = np.array([5.0, 6.0, 7.0, 8.0])
    z = np.array([100.7, 103.0, 100.7, 103.0])  # 0.7 and 3 m above a flat terrain
    is_ground = np.array([True, True, False, False])
    grid = {"left": 0.0, "top": 40.0, "pixel_m": 2.0, "n_rows": 1, "n_cols": 1}
    dtm = np.full((20, 20), 100.0)
    all_counts, first_counts = count_returns(x, np.full(4, 35.0), z, np.ones(4, bool), dtm, is_ground=is_ground,
                                             **grid)
    assert all_counts.tolist() == [[2, 1, 1, 0, 0, 0]] == first_counts.tolist()
    unmarked, _first = count_returns(x, np.full(4, 35.0), z, np.ones(4, bool), dtm, **grid)
    assert unmarked.tolist() == [[0, 2, 2, 0, 0, 0]]  # without the ground flag every return is binned by height


# ---------------------------------------------------------------------- review G02: heights above a bilinear terrain

SIDE, PIX = 120.0, 2.0  # 3 x 3 cells of 40 m
N_PIX = int(SIDE / PIX)


def bare_plane(deg: float, azim: float, density: float = 20.0, seed: int = 0):
    """Ground returns on a plane of slope ``deg`` and aspect ``azim``, ``density`` per m2."""
    rng = np.random.default_rng(seed)
    n = int(density * SIDE**2)
    x, y = rng.uniform(0, SIDE, n), rng.uniform(0, SIDE, n)
    t, a = np.tan(np.radians(deg)), np.radians(azim)
    return x, y, 500.0 + t * (x * np.cos(a) + y * np.sin(a))


@pytest.mark.parametrize("azim", [0.0, 45.0])
def test_ground_on_a_35_degree_plane_stays_in_the_lowest_layer(azim: float) -> None:
    """Review G02: measured against the 2 m pixel that holds it, a return on a 35 degree plane is up
    to tan(35) x 1.4 m above the pixel's value; 0.142 (aspect 0) and 0.122 (45) of the returns of a
    bare plane were in the 0.5-2 m layer. The terrain is the exact plane at the pixel centres, the best
    a 2 m model can be, and the returns are not marked as ground: only the terrain under each point
    keeps them low."""
    from structure_from_embeddings.lidar.layers import count_returns

    x, y, z = bare_plane(35.0, azim)
    centres = (np.arange(N_PIX) + 0.5) * PIX
    cx, cy = np.meshgrid(centres, SIDE - centres)
    t, a = np.tan(np.radians(35.0)), np.radians(azim)
    dtm = (500.0 + t * (cx * np.cos(a) + cy * np.sin(a))).astype(np.float32)
    all_counts, _first = count_returns(x, y, z, np.ones(x.size, bool), dtm, left=0.0, top=SIDE, pixel_m=PIX,
                                       n_rows=3, n_cols=3)
    assert all_counts[:, 1].sum() / all_counts.sum() < 0.01
    assert all_counts.sum() == x.size  # every return counted, the edges of the grid included


def test_the_terrain_under_a_return_is_bilinear_between_pixel_centres() -> None:
    from structure_from_embeddings.lidar.layers import terrain_at

    dtm = np.array([[10.0, 12.0], [14.0, 16.0]])  # centres at x 1 and 3, y 3 and 1
    grid = {"left": 0.0, "top": 4.0, "pixel_m": 2.0}
    x = np.array([1.0, 2.0, 2.0, 3.0, 0.0, 3.9, 2.0, -0.5])
    y = np.array([3.0, 2.0, 3.0, 1.0, 2.0, 2.0, 4.0, 2.0])
    found = terrain_at(dtm, x, y, **grid)
    # a centre gives its pixel; between centres the bilinear mean; past the outer centres the same planes
    # extended over the last half pixel; outside the grid nothing
    np.testing.assert_allclose(found[:7], [10.0, 13.0, 11.0, 16.0, 11.0, 14.9, 9.0])  # the plane 10 + (x - 1) + 2 (3 - y)
    assert np.isnan(found[7])
    holes = np.array([[10.0, np.nan], [14.0, 16.0]])
    # a neighbour without a value: the pixel that holds the return
    np.testing.assert_allclose(terrain_at(holes, np.array([2.0, 1.0]), np.array([2.0, 3.0]), **grid), [16.0, 10.0])
    assert np.isnan(terrain_at(holes, np.array([3.0]), np.array([3.0]), **grid)[0])  # a NoData pixel


def _pulses_with_noise_first(path, *, return_numbers: bool = True) -> None:
    """180 single ground returns, and 5 pulses of 3 returns whose first return is high noise (class 18) and
    whose two later returns are kept (classes 3 and 5): 190 kept returns, 10 of them without their first."""
    laspy = pytest.importorskip("laspy")
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([1000.0, 4900.0, 0.0])
    las = laspy.LasData(header)
    rng = np.random.default_rng(3)
    x = np.r_[rng.uniform(1001, 1039, 180), np.repeat(rng.uniform(1001, 1039, 5), 3)]
    y = np.r_[rng.uniform(4961, 4999, 180), np.repeat(rng.uniform(4961, 4999, 5), 3)]
    las.x, las.y = x, y
    las.z = np.r_[np.full(180, 100.0), np.tile([130.0, 104.0, 101.0], 5)]
    las.classification = np.r_[np.full(180, 2), np.tile([18, 5, 3], 5)].astype(np.uint8)
    if return_numbers:
        las.return_number = np.r_[np.ones(180), np.tile([1, 2, 3], 5)].astype(np.uint8)
        las.number_of_returns = np.r_[np.ones(180), np.full(15, 3)].astype(np.uint8)
    las.write(path)


def test_counts_report_kept_returns_whose_first_return_was_dropped(tmp_path) -> None:
    """Issue #85 (review G04): a pulse whose first return is in a dropped class keeps later returns without a
    first. The count gives the upper bound of their share, 10 of 190 kept returns, by the class of the dropped
    first return; the counts themselves do not change. Without return numbers no bound is given."""
    from structure_from_embeddings.lidar.layers import count_laz_returns

    _pulses_with_noise_first(tmp_path / "noise.las")
    grid = {"left": 1000.0, "top": 5000.0, "pixel_m": 2.0, "n_rows": 1, "n_cols": 1}
    dtm = np.full((20, 20), 100.0)
    plain = count_laz_returns(tmp_path / "noise.las", dtm, **grid)
    found: dict = {}
    counted = count_laz_returns(tmp_path / "noise.las", dtm, **grid, lost_first=found)
    assert all(np.array_equal(a, b) for a, b in zip(plain, counted, strict=True))
    assert found == {"kept": 190, "by_class": {18: 10}, "return_numbers": True, "later": 10, "owned": 0}
    _pulses_with_noise_first(tmp_path / "flat.las", return_numbers=False)
    none: dict = {}
    count_laz_returns(tmp_path / "flat.las", dtm, **grid, lost_first=none)
    assert none == {"kept": 190, "by_class": {}, "return_numbers": False, "later": 0, "owned": 0}


def test_a_file_gives_return_numbers_when_any_of_its_points_has_one(tmp_path) -> None:
    """Review R2-8: the return numbers are read over every point of a file, flagged as overlap or not: a file
    of a second flight line only (every point flagged, none kept) still gives them."""
    laspy = pytest.importorskip("laspy")
    from structure_from_embeddings.lidar.layers import count_laz_returns

    _pulses_with_noise_first(tmp_path / "noise.las")
    las = laspy.read(tmp_path / "noise.las")
    las.overlap = np.ones(len(las.points), bool)
    las.write(tmp_path / "overlap.las")
    found: dict = {}
    count_laz_returns(tmp_path / "overlap.las", np.full((20, 20), 100.0), left=1000.0, top=5000.0, pixel_m=2.0,
                      n_rows=1, n_cols=1, lost_first=found)
    assert found == {"kept": 0, "by_class": {}, "return_numbers": True, "later": 0, "owned": 0}


def test_cells_with_a_first_return_in_fewer_than_half_their_pixels_are_counted_and_warned_of() -> None:
    """Review R2-9: a cell is kept with a single pixel of first return (1 of 400 gives its height). The build
    records the share of kept cells with ``first_return_fraction`` below 0.5 and warns above 5%, naming the
    number and the column to filter on."""
    from structure_from_embeddings.lidar.layers import sparse_first

    record, message = sparse_first("isle", np.r_[np.ones(38), 0.0025, 0.4])
    assert record == {"below": 0.5, "cells": 2, "of": 40, "share": 0.05} and message is None  # 5%: no warning
    record, message = sparse_first("isle", np.r_[np.ones(37), 0.0025, 0.4, 0.49])
    assert record == {"below": 0.5, "cells": 3, "of": 40, "share": 0.075}
    assert message == ("isle: 3 of the 40 cells kept (7.5%) have a first return in fewer than half of their "
                       "pixels, so their height_p95 and cover_chm_2m rest on few pixels; filter on "
                       "first_return_fraction to leave them out")
    assert sparse_first("none", np.array([]))[0] == {"below": 0.5, "cells": 0, "of": 0, "share": 0.0}


def test_counts_on_sub_cells_nest_in_the_cells_and_add_up_to_them_exactly() -> None:
    """Issue #93: returns counted on 10 m sub-cells of the 40 m cells (``subcells=4``). Each return is placed in
    its 40 m cell as before and then in the sub-cell of that cell it falls in, so the sums of the sub-cells are
    the counts of the cells exactly, also for returns on a cell edge."""
    from structure_from_embeddings.lidar.layers import count_heights

    rng = np.random.default_rng(5)
    n = 5_000
    x = np.r_[rng.uniform(0.0, 80.0, n), [40.0, 39.999999999, 10.0, 0.0]]
    y = np.r_[rng.uniform(-40.0, 0.0, n), [-20.0, -0.0, -10.000000001, -39.99]]
    height = np.r_[rng.uniform(-1.0, 30.0, n), [1.0, 5.0, 12.0, 0.2]]
    first = rng.random(x.size) < 0.6
    ground = rng.random(x.size) < 0.3
    grid = {"left": 0.0, "top": 0.0, "n_rows": 1, "n_cols": 2, "cell_m": 40.0, "is_ground": ground}
    cells = count_heights(x, y, height, first, **grid)
    sub = count_heights(x, y, height, first, **grid, subcells=4)
    assert sub[0].shape == (4 * 8, 6)
    for whole, fine in zip(cells, sub, strict=True):
        sums = fine.reshape(1, 4, 2, 4, 6).sum(axis=(1, 3))  # (row, sub-row, column, sub-column, layer)
        np.testing.assert_array_equal(sums.reshape(2, 6), whole)
    tenth = count_heights(x, y, height, first, left=0.0, top=0.0, n_rows=4, n_cols=8, cell_m=10.0, is_ground=ground)
    np.testing.assert_array_equal(sub[0], tenth[0])  # away from float edges, the sub-cells are the 10 m cells


def test_a_file_counted_on_sub_cells_gives_the_counts_of_its_cells_as_sums(tmp_path) -> None:
    """Issue #93: ``count_laz_returns`` on the 10 m sub-cells of a 40 m grid adds up to its 40 m counts."""
    from structure_from_embeddings.lidar.layers import count_laz_returns

    _pulses_with_noise_first(tmp_path / "noise.las")
    grid = {"left": 1000.0, "top": 5000.0, "pixel_m": 2.0, "n_rows": 1, "n_cols": 1}
    dtm = np.full((20, 20), 100.0)
    cells = count_laz_returns(tmp_path / "noise.las", dtm, **grid)
    sub = count_laz_returns(tmp_path / "noise.las", dtm, **grid, subcells=4)
    for whole, fine in zip(cells, sub, strict=True):
        assert fine.shape == (16, 6) and (fine.sum(axis=1) > 0).all()  # every sub-cell holds returns
        np.testing.assert_array_equal(fine.sum(axis=0, keepdims=True), whole)


def test_the_lost_first_bounds_leave_out_a_second_flight_line_dropped_whole(tmp_path) -> None:
    """Pilot of issue #82 (palma_tilos): class 12 holds the whole second flight line, every return of its
    pulses, so none of their later returns is kept and none is lost, yet the upper bound counted all of them
    (15.8%). The count records the kept later returns and the later returns the kept first returns can own:
    lower bound max(0, later - owned), upper bound min(later, owned by the dropped first returns). The warning
    is on the lower bound and names the classes of the dropped first returns."""
    laspy = pytest.importorskip("laspy")
    from structure_from_embeddings.lidar.layers import (
        count_laz_returns,
        lost_first_bounds,
        lost_first_message,
    )

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([1000.0, 4900.0, 0.0])
    las = laspy.LasData(header)
    rng = np.random.default_rng(4)
    kept_pulses, line_pulses = 400, 200  # pulses of 2 returns of the first line, of 3 returns of the second
    las.x = np.r_[np.repeat(rng.uniform(1001, 1039, kept_pulses), 2), np.repeat(rng.uniform(1001, 1039, line_pulses), 3)]
    las.y = np.r_[np.repeat(rng.uniform(4961, 4999, kept_pulses), 2), np.repeat(rng.uniform(4961, 4999, line_pulses), 3)]
    las.z = np.r_[np.tile([112.0, 100.0], kept_pulses), np.tile([112.0, 104.0, 100.0], line_pulses)]
    las.classification = np.r_[np.tile([5, 2], kept_pulses), np.full(3 * line_pulses, 12)].astype(np.uint8)
    las.return_number = np.r_[np.tile([1, 2], kept_pulses), np.tile([1, 2, 3], line_pulses)].astype(np.uint8)
    las.number_of_returns = np.r_[np.full(2 * kept_pulses, 2), np.full(3 * line_pulses, 3)].astype(np.uint8)
    las.write(tmp_path / "two_lines.las")
    found: dict = {}
    count_laz_returns(tmp_path / "two_lines.las", np.full((20, 20), 100.0), left=1000.0, top=5000.0, pixel_m=2.0,
                      n_rows=1, n_cols=1, lost_first=found)
    assert found == {"kept": 800, "by_class": {12: 400}, "return_numbers": True, "later": 400, "owned": 400}
    lower, upper = lost_first_bounds(found["kept"], found["later"], found["owned"], found["by_class"])
    assert (lower, upper) == (0.0, 0.5)  # nothing lost; at most 400 of 800 by the earlier bound
    assert lost_first_message("palma", found["kept"], found["by_class"], True, later=400, owned=400) is None
    noise: dict = {}  # the pulses of a dropped noise first return keep their two later returns: lost
    _pulses_with_noise_first(tmp_path / "noise.las")
    count_laz_returns(tmp_path / "noise.las", np.full((20, 20), 100.0), left=1000.0, top=5000.0, pixel_m=2.0,
                      n_rows=1, n_cols=1, lost_first=noise)
    assert (noise["later"], noise["owned"]) == (10, 0)
    assert lost_first_bounds(190, 10, 0, noise["by_class"]) == (10 / 190, 10 / 190)
    message = lost_first_message("isle", 190, noise["by_class"], True, later=10, owned=0)
    assert message is not None and message.startswith(
        "isle: at least 5.3% (at most 5.3%) of the kept returns belong to pulses whose first return was dropped; "
        "the dropped first returns are of class 18")


def test_the_bounds_are_read_from_records_of_both_shapes() -> None:
    """A returns.json or a build.json of before the lower bound holds only the upper one: read as (None, upper)."""
    from structure_from_embeddings.lidar.layers import lost_first_record

    assert lost_first_record({"lost_first_lower": 0.01, "lost_first_upper": 0.15}) == (0.01, 0.15)
    assert lost_first_record({"lost_first_bound": 0.158}) == (None, 0.158)
    assert lost_first_record({"lower": 0.0, "upper": 0.2}) == (0.0, 0.2)
    assert lost_first_record({"bound": 0.05, "kept_returns": 9}) == (None, 0.05)
    assert lost_first_record({}) == (None, None)


def test_the_cells_of_10_and_20_m_name_their_size_in_their_ids() -> None:
    """Review L6: ``arga:r5:c7`` names a 40 m cell only; the cells of 10 and 20 m are ``arga:10m:r5:c7``."""
    dtm = np.zeros((40, 40))
    dsm = dtm + 5.0
    for cell_m, tag in ((40.0, "t:r0:c0"), (20.0, "t:20m:r0:c0"), (10.0, "t:10m:r0:c0")):
        cells = canopy_height_cells("t", dtm, dsm, left=0.0, top=80.0, pixel_m=2.0, cell_m=cell_m)
        assert cells["cell_id"].iloc[0] == tag
