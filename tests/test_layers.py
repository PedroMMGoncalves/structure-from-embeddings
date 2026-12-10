import numpy as np
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.lidar.layers import (
    LAYER_NAMES,
    canopy_height_cells,
    count_returns,
)

GRID = {"left": 1000.0, "top": 5000.0, "pixel_m": 2.0}


def test_canopy_height_cells_geometry_and_values() -> None:
    dtm = np.zeros((40, 60), dtype=float)
    dsm = np.zeros_like(dtm)
    dsm[:20, :20] = 10.0  # cell (0, 0): uniform 10 m canopy
    dsm[:20, 20:30] = 4.0  # cell (0, 1): half covered by 4 m vegetation
    cells = canopy_height_cells("t", dtm, dsm, **GRID)
    assert len(cells) == 6
    first = cells.set_index("cell_id").loc["t:r0:c0"]
    assert first["height_p95"] == pytest.approx(10.0)
    assert first["cover_chm_2m"] == pytest.approx(1.0)
    assert (first["x_center"], first["y_center"]) == (1020.0, 4980.0)
    half = cells.set_index("cell_id").loc["t:r0:c1"]
    assert half["cover_chm_2m"] == pytest.approx(0.5)
    assert cells.set_index("cell_id").loc["t:r1:c2", "height_p95"] == pytest.approx(0.0)


def test_canopy_height_cells_drops_nodata_and_towers() -> None:
    dtm = np.zeros((40, 40), dtype=float)
    dsm = np.zeros_like(dtm)
    dsm[:20, :20] = np.nan  # cell (0, 0): no valid pixels
    dsm[20:, 20:] = 90.0  # cell (1, 1): a tower
    dsm[:20, 20:] = -3.0  # surface below terrain is clipped to zero height
    cells = canopy_height_cells("t", dtm, dsm, **GRID)
    assert set(cells["cell_id"]) == {"t:r0:c1", "t:r1:c0"}
    assert cells.set_index("cell_id").loc["t:r0:c1", "height_p95"] == 0.0


def test_canopy_height_cells_rejects_mismatched_rasters() -> None:
    with pytest.raises(DataError, match="differ"):
        canopy_height_cells("t", np.zeros((40, 40)), np.zeros((40, 20)), **GRID)


def test_count_returns_puts_each_point_in_its_cell_and_layer() -> None:
    dtm = np.full((40, 40), 100.0)
    # one point per layer in cell (0, 0), heights 0.1, 1, 3, 6, 12, 20 m
    heights = np.array([0.1, 1.0, 3.0, 6.0, 12.0, 20.0])
    x = np.full(6, 1010.0)
    y = np.full(6, 4990.0)
    is_first = np.array([True, False, False, False, False, True])
    all_counts, first_counts = count_returns(
        x, y, 100.0 + heights, is_first, dtm, n_rows=2, n_cols=2, **GRID
    )
    assert all_counts.shape == (4, len(LAYER_NAMES))
    assert all_counts[0].tolist() == [1, 1, 1, 1, 1, 1]
    assert first_counts[0].tolist() == [1, 0, 0, 0, 0, 1]
    assert all_counts[1:].sum() == 0


def test_count_returns_layer_edges_belong_to_the_upper_layer() -> None:
    dtm = np.zeros((40, 40))
    heights = np.array([0.5, 2.0, 4.0, 8.0, 16.0])
    x, y = np.full(5, 1010.0), np.full(5, 4990.0)
    all_counts, _ = count_returns(x, y, heights, np.ones(5, bool), dtm, n_rows=2, n_cols=2, **GRID)
    assert all_counts[0].tolist() == [0, 1, 1, 1, 1, 1]


def test_count_returns_ignores_points_outside_grid_nodata_and_bad_heights() -> None:
    dtm = np.zeros((40, 40))
    dtm[0, 0] = np.nan
    x = np.array([1001.0, 900.0, 1010.0, 1010.0, 1050.0])
    y = np.array([4999.0, 4990.0, 4990.0, 4990.0, 4950.0])
    z = np.array([1.0, 1.0, 80.0, -5.0, 1.0])  # nodata pixel, outside, too high, too low, valid
    all_counts, first_counts = count_returns(
        x, y, z, np.ones(5, bool), dtm, n_rows=2, n_cols=2, **GRID
    )
    assert all_counts.sum() == 1
    assert all_counts[3, 1] == 1  # cell (1, 1), layer 0.5-2 m
    assert first_counts.sum() == 1


def test_count_returns_handles_no_points() -> None:
    empty = np.array([])
    all_counts, first_counts = count_returns(
        empty, empty, empty, empty.astype(bool), np.zeros((40, 40)), n_rows=2, n_cols=2, **GRID
    )
    assert all_counts.sum() == 0 and first_counts.sum() == 0
