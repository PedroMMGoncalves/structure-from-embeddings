"""The tiles of a study area (SPEC_v1 5.3): squares of 250 x 250 cells on the lattice of the grid CRS.

A study area of any size is mapped one tile at a time, so that the
embeddings held in memory never exceed one tile (10 km of 40 m cells). The
tiles lie on the lattice anchored at the origin of the grid CRS, as the cells
do: a tile is the same square for every area in that CRS, which lets the
embedding cache (``data.embedding_cache``) serve any later run. A tile with
no cell inside the area is skipped; the others are visited from the top row
of tiles down, each row from the left.

Each tile is a unit of work of the run folder (``base.jobs``): its
predictions are kept in ``<run>/tiles/<tile>.parquet`` and its state in
``state/``, so a stopped run resumes at the tiles not done.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..base.errors import ConfigError
from ..geo.area import Grid

TILE_CELLS = 250  # the side of a tile in cells: 10 km of 40 m cells


@dataclass(frozen=True)
class Tile:
    """One tile: its window in the area's grid (``row0``, ``col0``, ``rows``, ``cols``) and the cells inside."""

    name: str
    row0: int
    col0: int
    rows: int
    cols: int
    cells: int  # cells of the window whose centre lies inside the area

    def window(self, mask: np.ndarray) -> np.ndarray:
        """The part of the area mask that falls in this tile."""
        return mask[self.row0:self.row0 + self.rows, self.col0:self.col0 + self.cols]

    def inside(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns, in the grid, of the tile's cells inside the area, in row-major order."""
        rows, cols = np.nonzero(self.window(mask))
        return rows + self.row0, cols + self.col0


def _km(metres: float) -> str:
    return f"{metres / 1000.0 + 0.0:g}"  # + 0.0: no "-0" for the tile at the origin


def tile_name(left: float, bottom: float) -> str:
    """The name of a tile from its lower-left corner in the grid CRS: ``x40_y4500`` (kilometres)."""
    return f"x{_km(left)}_y{_km(bottom)}"


def area_tiles(grid: Grid, mask: np.ndarray, size_cells: int = TILE_CELLS) -> list[Tile]:
    """The tiles of ``size_cells`` that hold a cell of the area (``mask`` True), on the lattice of ``grid.crs``.

    The grid's corner must lie on the cell lattice, as ``geo.area.area_grid``
    puts it. Every cell inside the area lies in exactly one tile.
    """
    if size_cells < 1:
        raise ConfigError(f"a tile needs at least one cell, not {size_cells}")
    if mask.shape != (grid.rows, grid.cols):
        raise ConfigError(f"the area mask is {mask.shape}, the grid {grid.rows} x {grid.cols}")
    first_col = round(grid.left / grid.cell_m)  # the grid's corner as indices of the lattice
    first_row = round(-grid.top / grid.cell_m)  # rows count down from y = 0
    if abs(first_col * grid.cell_m - grid.left) > 1e-6 or abs(-first_row * grid.cell_m - grid.top) > 1e-6:
        raise ConfigError(f"the grid corner ({grid.left}, {grid.top}) is not on the {grid.cell_m:g} m lattice")
    tile_m = size_cells * grid.cell_m
    found = []
    for tile_row in range(math.floor(first_row / size_cells), math.floor((first_row + grid.rows - 1) / size_cells) + 1):
        row0 = max(tile_row * size_cells - first_row, 0)
        row1 = min((tile_row + 1) * size_cells - first_row, grid.rows)
        for tile_col in range(math.floor(first_col / size_cells),
                              math.floor((first_col + grid.cols - 1) / size_cells) + 1):
            col0 = max(tile_col * size_cells - first_col, 0)
            col1 = min((tile_col + 1) * size_cells - first_col, grid.cols)
            cells = int(mask[row0:row1, col0:col1].sum())
            if cells:
                bottom = -(tile_row + 1) * tile_m
                found.append(Tile(tile_name(tile_col * tile_m, bottom), row0, col0, row1 - row0, col1 - col0, cells))
    return found


__all__ = ["TILE_CELLS", "Tile", "area_tiles", "tile_name"]
