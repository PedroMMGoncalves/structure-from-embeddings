"""T12: the tiles of a study area lie on the lattice of the grid CRS and hold each cell inside once."""

from __future__ import annotations

import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.geo.area import Grid
from structure_from_embeddings.maps.tiles import TILE_CELLS, area_tiles, tile_name


def _grid(left: float, top: float, rows: int, cols: int) -> Grid:
    return Grid(left, top, rows, cols, "EPSG:3763")


def test_a_10_km_square_on_the_lattice_is_one_tile_of_250_cells() -> None:
    grid = _grid(40_000.0, 60_000.0, 250, 250)
    (tile,) = area_tiles(grid, np.ones((250, 250), dtype=bool))
    assert TILE_CELLS == 250 and (tile.row0, tile.col0, tile.rows, tile.cols, tile.cells) == (0, 0, 250, 250, 62_500)
    assert tile.name == "x40_y50"  # the lower-left corner in km


def test_a_square_across_two_tile_lines_gives_four_tiles_on_the_lattice() -> None:
    # 12 x 12 km from (5, 45) km to (17, 57) km: the tile lines x = 10 km and y = 50 km cross it
    grid = _grid(5_000.0, 57_000.0, 300, 300)
    tiles = area_tiles(grid, np.ones((300, 300), dtype=bool))
    assert [t.name for t in tiles] == ["x0_y50", "x10_y50", "x0_y40", "x10_y40"]  # top row first, then left
    assert [(t.row0, t.col0, t.rows, t.cols) for t in tiles] == [
        (0, 0, 175, 125), (0, 125, 175, 175), (175, 0, 125, 125), (175, 125, 125, 175)]
    assert sum(t.cells for t in tiles) == 300 * 300


def test_each_cell_inside_lies_in_exactly_one_tile_and_empty_tiles_are_skipped() -> None:
    rng = np.random.default_rng(7)
    grid = _grid(-12_000.0, 4_503_000.0, 410, 380)  # off the tile lines, west of the origin, north of 4500 km
    mask = np.zeros((410, 380), dtype=bool)
    mask[:120, :90] = rng.random((120, 90)) < 0.5  # cells in the top-left corner only
    mask[300:, 300:] = True
    tiles = area_tiles(grid, mask)
    seen = np.zeros_like(mask, dtype=int)
    for tile in tiles:
        rows, cols = tile.inside(mask)
        seen[rows, cols] += 1
        assert tile.cells == rows.size > 0 and tile.rows <= TILE_CELLS and tile.cols <= TILE_CELLS
        x = grid.left + (cols + 0.5) * grid.cell_m
        y = grid.top - (rows + 0.5) * grid.cell_m
        assert len({(int(a), int(b)) for a, b in zip(np.floor(x / 10_000), np.floor(y / 10_000), strict=True)}) == 1
    assert (seen == mask.astype(int)).all()
    every = area_tiles(grid, np.ones_like(mask))
    assert len(tiles) < len(every)  # the tiles without a cell inside are not visited
    assert tiles[0].name == "x-20_y4500"


def test_small_tiles_and_refusals() -> None:
    grid = _grid(0.0, 400.0, 10, 10)  # y from 0 to 400 m; tiles of 160 m: 320-480, 160-320 and 0-160 m
    tiles = area_tiles(grid, np.ones((10, 10), dtype=bool), size_cells=4)
    assert len(tiles) == 9 and tiles[0].name == "x0_y0.32" and tiles[-1].name == "x0.32_y0"
    assert (tiles[0].rows, tiles[0].cols, tiles[-1].rows, tiles[-1].cols) == (2, 4, 4, 2)
    assert tile_name(-0.0, -0.0) == "x0_y0"
    with pytest.raises(ConfigError, match="not on the 40 m lattice"):
        area_tiles(_grid(20.0, 400.0, 10, 10), np.ones((10, 10), dtype=bool))
    with pytest.raises(ConfigError, match="the area mask is"):
        area_tiles(grid, np.ones((9, 10), dtype=bool))
    with pytest.raises(ConfigError, match="at least one cell"):
        area_tiles(grid, np.ones((10, 10), dtype=bool), size_cells=0)
