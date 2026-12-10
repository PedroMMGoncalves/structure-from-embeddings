"""Review G02: the surface of a slope is the terrain plus the highest first return above the bilinear terrain."""

from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.lidar.layers import canopy_height_cells
from structure_from_embeddings.lidar.surfaces import surfaces_from_laz

from .test_layers import N_PIX, PIX, SIDE, bare_plane


def _write_las(path: Path, x, y, z, classification, return_number) -> None:
    laspy = pytest.importorskip("laspy")
    header = laspy.LasHeader(point_format=1, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([0.0, 0.0, 0.0])
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = np.asarray(classification, np.uint8)
    las.return_number = np.asarray(return_number, np.uint8)
    las.number_of_returns = np.asarray(return_number, np.uint8)
    las.write(str(path))


@pytest.mark.parametrize("azim", [0.0, 45.0])
def test_canopy_height_of_a_bare_35_degree_plane_is_near_zero(tmp_path: Path, azim: float) -> None:
    """The highest absolute first return of a pixel sits at its upslope edge, about tan(35) m above the
    mean ground of the pixel: a bare plane read 0.77 m (aspect 0) and 0.98 m (aspect 45) of canopy."""
    x, y, z = bare_plane(35.0, azim)
    ones = np.ones(x.size)
    _write_las(tmp_path / "plane.las", x, y, z, 2 * ones, ones)
    dtm, dsm = surfaces_from_laz([tmp_path / "plane.las"], left=0.0, top=SIDE, n_rows=N_PIX, n_cols=N_PIX)
    cells = canopy_height_cells("s", dtm, dsm, left=0.0, top=SIDE, pixel_m=PIX)
    assert len(cells) == 9
    assert cells["height_p95"].max() < 0.25
    assert cells["cover_chm_2m"].max() == 0.0


def test_a_canopy_on_a_slope_keeps_its_height(tmp_path: Path) -> None:
    """A flat-topped canopy 15 m above a 35 degree plane reads 15 m, not 15 m plus the slope."""
    rng = np.random.default_rng(3)
    xg, yg, zg = bare_plane(35.0, 0.0, density=4.0, seed=4)
    n = int(16 * SIDE**2)
    xc, yc = rng.uniform(0, SIDE, n), rng.uniform(0, SIDE, n)
    zc = 500.0 + np.tan(np.radians(35.0)) * xc + 15.0
    _write_las(tmp_path / "forest.las", np.r_[xg, xc], np.r_[yg, yc], np.r_[zg, zc],
               np.r_[np.full(xg.size, 2), np.full(n, 5)], np.r_[np.full(xg.size, 2), np.ones(n)])
    dtm, dsm = surfaces_from_laz([tmp_path / "forest.las"], left=0.0, top=SIDE, n_rows=N_PIX, n_cols=N_PIX)
    cells = canopy_height_cells("s", dtm, dsm, left=0.0, top=SIDE, pixel_m=PIX)
    assert cells["height_p95"].between(14.8, 15.35).all()  # 15.85 m with the highest absolute return


def _pixels(kinds: dict[tuple[int, int], str]):
    """Points of one 40 m cell of 20 x 20 pixels on flat ground at 100 m, by kind of pixel: ``first`` a canopy
    first return at 20 m over a ground last return; ``later`` a canopy return at 20 m that is not the first of
    its pulse, over a ground last return; ``empty`` nothing."""
    xs, ys, zs, cls, rns = [], [], [], [], []
    for (r, c), kind in kinds.items():
        x, y = c * 2 + 1.0, 40.0 - r * 2 - 1.0
        if kind in ("first", "later"):
            xs += [x, x + 0.3]
            ys += [y, y]
            zs += [120.0, 100.0]
            cls += [5, 2]
            rns += [1 if kind == "first" else 2, 3]
    return (np.asarray(v, float) for v in (xs, ys, zs, cls, rns))


def _cell(tmp_path: Path, kinds: dict[tuple[int, int], str]):
    x, y, z, cls, rns = _pixels(kinds)
    _write_las(tmp_path / "cell.las", x, y, z, cls, rns)
    dtm, dsm = surfaces_from_laz([tmp_path / "cell.las"], left=0.0, top=40.0, n_rows=20, n_cols=20)
    return dtm, dsm, canopy_height_cells("t", dtm, dsm, left=0.0, top=40.0, pixel_m=2.0)


def test_canopy_seen_only_by_later_returns_is_not_bare_ground(tmp_path: Path) -> None:
    """Review F05 (#84): 10 pixels see the 20 m canopy with a first return, 390 only with later returns. The
    pixels without a first return are left out, so the cell has the height of its first returns (it was 0.0:
    those pixels took the terrain)."""
    order = np.random.default_rng(0).permutation(400)
    kinds = {(int(i) // 20, int(i) % 20): ("first" if j < 10 else "later") for j, i in enumerate(order)}
    _dtm, _dsm, cells = _cell(tmp_path, kinds)
    (cell,) = cells.to_dict("records")
    assert cell["height_p95"] == pytest.approx(20.0, abs=1e-3)
    assert cell["cover_chm_2m"] == 1.0  # of the pixels with a first return
    assert cell["valid_fraction"] == 1.0  # measured on the support of the data, as before
    assert cell["first_return_fraction"] == pytest.approx(10 / 400)


def test_a_pixel_without_a_first_return_is_left_out_not_set_to_the_terrain(tmp_path: Path) -> None:
    """300 pixels with a first return, 60 with later returns only and 40 empty, scattered: the surface is
    missing where a pixel has no first return; the support (a return or next to one) still counts for the
    valid fraction; the terrain is missing only outside the support."""
    order = np.random.default_rng(1).permutation(400)
    kinds = {(int(i) // 20, int(i) % 20): ("first" if j < 300 else "later" if j < 360 else "empty")
             for j, i in enumerate(order)}
    dtm, dsm, cells = _cell(tmp_path, kinds)
    later = [p for p, k in kinds.items() if k == "later"]
    empty = [p for p, k in kinds.items() if k == "empty"]
    assert np.isnan([dsm[p] for p in later]).all() and np.isnan([dsm[p] for p in empty]).all()
    assert np.isfinite(dsm[[p for p, k in kinds.items() if k == "first"][0]])
    assert np.isfinite(dtm).all()  # every empty pixel lies next to a return here
    (cell,) = cells.to_dict("records")
    assert cell["valid_fraction"] == 1.0 and cell["first_return_fraction"] == pytest.approx(0.75)
    assert cell["height_p95"] == pytest.approx(20.0, abs=1e-3) and cell["cover_chm_2m"] == 1.0


def test_the_terrain_is_missing_outside_the_support_of_the_data(tmp_path: Path) -> None:
    """Returns only in the west half of a cell: the pixels two or more away from a return have no terrain and
    no surface, so the cell's valid fraction is that of today's rule (the cells kept do not change), and a
    cell without any first return has no height and is left out."""
    kinds = {(r, c): ("first" if c < 10 else "empty") for r in range(20) for c in range(20)}
    dtm, _dsm, cells = _cell(tmp_path, kinds)
    assert np.isfinite(dtm[:, :11]).all() and np.isnan(dtm[:, 11:]).all()
    assert cells.empty  # 11 of 20 columns: 0.55 of the pixels, below the 80% of a valid cell
    (tmp_path / "later").mkdir()
    _dtm, dsm, cells = _cell(tmp_path / "later", {(r, c): "later" for r in range(20) for c in range(20)})
    assert np.isnan(dsm).all() and cells.empty  # no first return at all: no height, the cell left out


def _single_line_and_overlap(folder: Path) -> tuple[Path, Path]:
    """One 40 m cell of ground, shrubs and a 15 m canopy from one flight line (``single.las``), and the same
    with a second line flagged as overlap (LAS 1.4 bit): its returns 0.5 m higher and twice as many
    (``overlap.las``)."""
    laspy = pytest.importorskip("laspy")
    rng = np.random.default_rng(12)
    n = 4_000
    x, y = rng.uniform(0.1, 39.9, n), rng.uniform(0.1, 39.9, n)
    kind = rng.random(n)
    z = 100.0 + np.where(kind < 0.4, 0.0, np.where(kind < 0.6, 1.0, 15.0))
    cls = np.where(kind < 0.4, 2, np.where(kind < 0.6, 3, 5))
    paths = []
    for name, copies in (("single.las", 0), ("overlap.las", 2)):
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.scales = np.array([0.001, 0.001, 0.001])
        header.offsets = np.array([0.0, 0.0, 0.0])
        las = laspy.LasData(header)
        las.x = np.r_[x, np.tile(x, copies)]
        las.y = np.r_[y, np.tile(y, copies)]
        las.z = np.r_[z, np.tile(z + 0.5, copies)]
        las.classification = np.r_[cls, np.tile(cls, copies)].astype(np.uint8)
        las.return_number = np.ones(n * (1 + copies), np.uint8)
        las.number_of_returns = np.ones(n * (1 + copies), np.uint8)
        las.overlap = np.r_[np.zeros(n, bool), np.ones(n * copies, bool)]
        las.write(folder / name)
        paths.append(folder / name)
    return paths[0], paths[1]


def test_points_flagged_as_overlap_are_dropped(tmp_path: Path) -> None:
    """Issue #86 (review G05): the returns of a second flight line flagged as overlap are left out of the
    terrain, the surface, the counts and the fuel strata: the cell has exactly the single-line values."""
    from structure_from_embeddings.lidar.fuelstrata import count_laz_strata
    from structure_from_embeddings.lidar.layers import count_laz_returns

    single, overlap = _single_line_and_overlap(tmp_path)
    grid = {"left": 0.0, "top": 40.0, "n_rows": 20, "n_cols": 20}
    results = []
    for path in (single, overlap):
        dtm, dsm = surfaces_from_laz([path], **grid)
        cells = canopy_height_cells("t", dtm, dsm, left=0.0, top=40.0, pixel_m=PIX)
        counts = count_laz_returns(path, dtm, left=0.0, top=40.0, pixel_m=PIX, n_rows=1, n_cols=1)
        strata = count_laz_strata(path, dtm, left=0.0, top=40.0, pixel_m=PIX, n_rows=1, n_cols=1)
        results.append((dtm, dsm, cells, counts, strata))
    (dtm1, dsm1, cells1, counts1, strata1), (dtm2, dsm2, cells2, counts2, strata2) = results
    np.testing.assert_array_equal(dtm1, dtm2)
    np.testing.assert_array_equal(dsm1, dsm2)
    assert cells1.equals(cells2)
    assert all(np.array_equal(a, b) for a, b in zip(counts1, counts2, strict=True))
    assert all(np.array_equal(strata1[k], strata2[k]) for k in strata1)
