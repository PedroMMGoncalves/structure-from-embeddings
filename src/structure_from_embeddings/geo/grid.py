"""The analysis grid and the per-cell reducers of pixel grids.

Cells are squares of ``CELL_SIZE_M`` made of whole 2 m terrain pixels, row 0
at the top (north) and column 0 at the left; only whole cells are kept. The
embeddings are read on a 10 m grid aligned with the cells.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Any

import numpy as np

from ..base.errors import ConfigError, DataError

CELL_SIZE_M = 40.0
PIXEL_M = 2.0
EMBEDDING_PIXEL_M = 10.0


def grid_shape(
    raster_shape: tuple[int, int], pixel_m: float, cell_m: float = CELL_SIZE_M
) -> tuple[int, int]:
    """Number of whole cells (rows, cols) that fit in a raster."""
    block = round(cell_m / pixel_m)
    if block < 1 or abs(block * pixel_m - cell_m) > 1e-6:
        raise DataError(f"cell size {cell_m} m is not a multiple of the pixel size {pixel_m} m")
    return raster_shape[0] // block, raster_shape[1] // block


def box_grid(
    bbox: tuple[float, float, float, float], crs: str, cell_m: float = CELL_SIZE_M
) -> tuple[float, float, int, int]:
    """Left, top, rows and columns of the cell grid covering a WGS84 box.

    The grid is snapped outward to multiples of the cell size, so two boxes
    in the same CRS share cell boundaries.
    """
    from rasterio.warp import transform_bounds  # noqa: PLC0415

    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise ConfigError("bbox must be min_lon, min_lat, max_lon, max_lat")
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox)
    left = np.floor(west / cell_m) * cell_m
    top = np.ceil(north / cell_m) * cell_m
    n_cols = int(np.ceil((east - left) / cell_m))
    n_rows = int(np.ceil((top - south) / cell_m))
    if n_rows < 1 or n_cols < 1:
        raise ConfigError("bbox is smaller than one cell")
    return float(left), float(top), n_rows, n_cols


def embedding_grid(
    left: float, top: float, n_rows: int, n_cols: int, cell_m: float
) -> tuple[Any, int, int, tuple[float, float, float, float], int]:
    """The 10 m embedding grid of a cell grid: transform, height, width, bounds and pixels per cell side."""
    from rasterio.transform import Affine  # noqa: PLC0415

    factor = round(cell_m / EMBEDDING_PIXEL_M)
    transform = Affine(EMBEDDING_PIXEL_M, 0.0, left, 0.0, -EMBEDDING_PIXEL_M, top)
    bounds = (left, top - n_rows * cell_m, left + n_cols * cell_m, top)
    return transform, n_rows * factor, n_cols * factor, bounds, factor


def cell_ids(name: str, rows: Iterable[int], cols: Iterable[int], cell_m: float = CELL_SIZE_M) -> list[str]:
    """The ``<landscape>:r<row>:c<col>`` id of each 40 m cell, and ``<landscape>:<size>m:r<row>:c<col>`` of a
    cell of another size (``arga:10m:r5:c7``), so that one id names one cell."""
    size = "" if float(cell_m) == CELL_SIZE_M else f"{float(cell_m):g}m:"
    return [f"{name}:{size}r{r}:c{c}" for r, c in zip(rows, cols, strict=True)]


def _cell_blocks(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, factor: int) -> np.ndarray:
    """A ``(bands, H, W)`` grid as ``(bands, n_rows, factor, n_cols, factor)`` blocks, after the checks."""
    if grid.ndim != 3:
        raise DataError(f"expected a (bands, H, W) grid, got shape {grid.shape}")
    bands, height, width = grid.shape
    n_rows, n_cols = height // factor, width // factor
    if rows.size and (rows.max() >= n_rows or cols.max() >= n_cols):
        raise DataError("cell index outside the embedding grid")
    blocks = grid[:, : n_rows * factor, : n_cols * factor]
    return blocks.reshape(bands, n_rows, factor, n_cols, factor)


def cell_means(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, factor: int = 4) -> np.ndarray:
    """Average a ``(bands, H, W)`` grid over ``factor x factor`` blocks.

    Returns ``(n_cells, bands)`` for the cells at ``rows``/``cols``. NaN pixels
    are ignored; a cell with no valid pixel is NaN.
    """
    blocks = _cell_blocks(grid, rows, cols, factor)
    with warnings.catch_warnings():
        # an all-NaN block is a legitimate "no data" cell, not a warning
        warnings.simplefilter("ignore", category=RuntimeWarning)
        means = np.nanmean(blocks, axis=(2, 4))
    return np.asarray(means[:, rows, cols].T)


def cell_stats(
    grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, factor: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each cell's ``factor x factor`` pixels.

    Returns two ``(n_cells, bands)`` arrays. NaN pixels are ignored; a cell
    with no valid pixel is NaN in both.
    """
    blocks = _cell_blocks(grid, rows, cols, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(blocks, axis=(2, 4))
        std = np.nanstd(blocks, axis=(2, 4))
    return mean[:, rows, cols].T, std[:, rows, cols].T


def cell_maximum(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, factor: int = 4) -> np.ndarray:
    """Maximum of a ``(H, W)`` grid over each cell's block of pixels."""
    n_rows, n_cols = grid.shape[0] // factor, grid.shape[1] // factor
    blocks = grid[: n_rows * factor, : n_cols * factor].reshape(n_rows, factor, n_cols, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.asarray(np.nanmax(blocks, axis=(1, 3))[rows, cols])


__all__ = [
    "CELL_SIZE_M",
    "EMBEDDING_PIXEL_M",
    "PIXEL_M",
    "box_grid",
    "cell_ids",
    "cell_maximum",
    "cell_means",
    "cell_stats",
    "embedding_grid",
    "grid_shape",
]
