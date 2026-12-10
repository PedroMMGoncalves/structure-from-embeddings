import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.geo.grid import (
    box_grid,
    cell_ids,
    cell_maximum,
    cell_means,
    cell_stats,
    embedding_grid,
    grid_shape,
)

BOX = (-8.10, 40.00, -8.09, 40.01)
CRS = "EPSG:3763"  # the grid CRS is always given


def test_grid_shape_counts_whole_cells_and_rejects_bad_ratio() -> None:
    assert grid_shape((100, 85), 2.0) == (5, 4)
    with pytest.raises(DataError, match="multiple"):
        grid_shape((100, 100), 3.0)


def test_box_grid_covers_the_box_and_snaps_to_cells() -> None:
    pytest.importorskip("rasterio")
    left, top, n_rows, n_cols = box_grid(BOX, CRS)
    assert left % 40.0 == 0.0 and top % 40.0 == 0.0
    assert 15 <= n_cols <= 30 and 20 <= n_rows <= 35  # about 0.85 km by 1.1 km
    again = box_grid(BOX, CRS)
    assert again == (left, top, n_rows, n_cols)
    with pytest.raises(ConfigError):
        box_grid((-8.0, 40.0, -8.1, 40.1), CRS)


def test_cell_ids_and_the_embedding_grid_of_a_cell_grid() -> None:
    assert cell_ids("a", np.array([0, 2]), np.array([1, 3])) == ["a:r0:c1", "a:r2:c3"]
    # review L6: a cell of 10 or 20 m names its size, so that one id names one cell (40 m ids unchanged)
    assert cell_ids("a", [5], [7], cell_m=10.0) == ["a:10m:r5:c7"] and cell_ids("a", [5], [7], cell_m=40.0) == [
        "a:r5:c7"]
    rasterio = pytest.importorskip("rasterio")
    transform, height, width, bounds, factor = embedding_grid(1000.0, 5000.0, 2, 3, 40.0)
    assert transform == rasterio.transform.Affine(10.0, 0.0, 1000.0, 0.0, -10.0, 5000.0)
    assert (height, width, factor) == (8, 12, 4)
    assert bounds == (1000.0, 4920.0, 1120.0, 5000.0)


def test_cell_means_ignore_missing_pixels() -> None:
    grid = np.arange(2 * 4 * 8, dtype=float).reshape(2, 4, 8)
    grid[0, 0, 0] = np.nan
    means = cell_means(grid, np.array([0, 1]), np.array([0, 3]), factor=2)
    assert means.shape == (2, 2)
    assert means[0, 0] == pytest.approx(np.mean([1.0, 8.0, 9.0]))  # NaN pixel ignored
    assert means[1, 1] == pytest.approx(grid[1, 2:4, 6:8].mean())
    all_nan = np.full((1, 2, 2), np.nan)
    assert np.isnan(cell_means(all_nan, np.array([0]), np.array([0]), factor=2)).all()
    with pytest.raises(DataError, match="outside"):
        cell_means(grid, np.array([5]), np.array([0]), factor=2)


def test_cell_stats_mean_and_spread_ignore_missing_pixels() -> None:
    grid = np.arange(2 * 4 * 4, dtype=float).reshape(2, 4, 4)
    grid[0, 0, 0] = np.nan
    mean, std = cell_stats(grid, np.array([0, 1]), np.array([0, 1]), factor=2)
    assert mean.shape == std.shape == (2, 2)
    assert mean[0, 0] == pytest.approx(np.mean([1.0, 4.0, 5.0]))
    assert std[0, 0] == pytest.approx(np.std([1.0, 4.0, 5.0]))
    assert std[1, 1] == pytest.approx(np.std(grid[1, 2:4, 2:4]))
    with pytest.raises(DataError):
        cell_stats(grid, np.array([3]), np.array([0]), factor=2)
    rows, cols = np.array([0, 1, 1]), np.array([1, 0, 1])
    assert np.array_equal(cell_stats(grid, rows, cols, 2)[0], cell_means(grid, rows, cols, 2), equal_nan=True)


def test_cell_maximum_ignores_missing_pixels() -> None:
    grid = np.array([[1.0, np.nan, 5.0, 6.0], [3.0, 2.0, np.nan, np.nan]])
    out = cell_maximum(grid, np.array([0, 0]), np.array([0, 1]), factor=2)
    assert out.tolist() == [3.0, 6.0]
    empty = np.full((2, 2), np.nan)
    assert np.isnan(cell_maximum(empty, np.array([0]), np.array([0]), factor=2)[0])
