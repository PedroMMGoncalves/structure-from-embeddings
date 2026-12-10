import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.base.palette import HAZARD, TERRAIN_SWATCH
from structure_from_embeddings.figures import terrain
from structure_from_embeddings.figures.terrain import (
    FLAT_SHADE,
    NO_DATA,
    TERRAIN_ONLY,
    UNCHANGED,
    cell_rows_cols,
    compose,
    flat_terrain,
    hillshade,
    landscape_terrain,
    on_grid,
)

from .conftest import N_CELLS, PIXELS, write_terrain

pytest.importorskip("matplotlib")


def test_hillshade_covers_the_whole_cells_at_4_m(terrain_folder) -> None:
    terrain = hillshade(terrain_folder / "mdt_2m.tif")
    assert terrain.shape == (N_CELLS, N_CELLS) and terrain.up == 10  # 40 m cells of 4 m pixels
    assert terrain.shade.shape == (N_CELLS * 10, N_CELLS * 10)
    assert terrain.extent == (500_000.0, 500_400.0, 4_499_600.0, 4_500_000.0)
    assert np.isfinite(terrain.shade).all() and 0.0 <= terrain.shade.min() < terrain.shade.max() <= 1.0


def test_landscape_terrain_is_flat_without_a_terrain_model(tmp_path, terrain_folder) -> None:
    rows, cols = np.array([0, 4]), np.array([2, 6])
    flat = landscape_terrain(tmp_path / "none", rows, cols)
    assert flat.shape == (5, 7) and flat.up == 1
    assert np.all(flat.shade == FLAT_SHADE) and flat.extent == (0.0, 280.0, 0.0, 200.0)
    assert landscape_terrain(terrain_folder, rows, cols).up == 10
    with pytest.raises(DataError, match="outside the grid"):
        landscape_terrain(terrain_folder, np.array([N_CELLS]), np.array([0]))


def test_cell_ids_give_rows_and_columns() -> None:
    rows, cols = cell_rows_cols(pd.Series(["north:r0:c3", "north:r12:c0"]))
    assert rows.tolist() == [0, 12] and cols.tolist() == [3, 0]
    with pytest.raises(DataError, match=":r<row>:c<col>"):
        cell_rows_cols(["north_0_3"])


def test_compose_tints_classes_over_the_shade() -> None:
    terrain = flat_terrain(1, 4)
    classes = on_grid(np.array([0, 0, 0]), np.array([0, 1, 2]), np.array([0, NO_DATA, UNCHANGED]), (1, 4),
                      TERRAIN_ONLY)
    assert classes.tolist() == [[0, NO_DATA, UNCHANGED, TERRAIN_ONLY]]
    rgb = compose(terrain, classes, HAZARD)
    tint = 0.80 + 0.20 * FLAT_SHADE
    expected_class = np.array([int(HAZARD[0][i:i + 2], 16) for i in (1, 3, 5)]) / 255 * tint
    assert np.allclose(rgb[0, 0], expected_class)
    assert np.allclose(rgb[0, 1], 1.0)  # no data: white
    assert np.allclose(rgb[0, 3] * 255, TERRAIN_SWATCH, atol=0.6)  # terrain only: the swatch of the legends
    assert rgb[0, 2].min() > 0.9  # the light wash


def test_terrain_without_a_value_takes_the_nearest_so_its_edge_casts_no_cliff(tmp_path) -> None:
    """Review R2-12: the terrain has no value off the data (a reservoir, the edge of the survey). Filled with
    the landscape's median it cast a cliff along every such edge; filled with the nearest value, the shade of
    the pixels that have a value is that of the whole slope, give or take the flat fill next to them."""
    from scipy import ndimage

    from structure_from_embeddings.geo.rasters import write_raster

    x = np.arange(200) * 2.0
    slope = np.tile(100.0 + 0.5 * x, (200, 1)).astype(np.float32)  # rising to the east, 100 to 299 m
    holed = slope.copy()
    holed[60:140, 20:80] = np.nan  # a reservoir in the low west, far below the median
    for name, dem in (("whole", slope), ("holed", holed)):
        write_raster(dem, tmp_path / name / "mdt_2m.tif", left=500_000.0, top=4_500_000.0, crs="EPSG:3763")
    whole, filled = (hillshade(tmp_path / name / "mdt_2m.tif").shade for name in ("whole", "holed"))
    hole = np.zeros((100, 100), bool)
    hole[30:70, 10:40] = True  # the reservoir at 4 m
    ring = ndimage.binary_dilation(hole, iterations=2) & ~ndimage.binary_dilation(hole)  # pixels with a value
    assert np.isfinite(filled).all()
    assert np.abs(filled[ring] - whole[ring]).max() < 0.02  # 0.005 measured; the median gave 0.16


def test_the_multidirectional_relief_of_the_map_sheet(tmp_path) -> None:
    pytest.importorskip("rasterio")
    path = write_terrain(tmp_path / "north")
    shade, extent, pixel = terrain.relief(path)
    assert shade.shape == (PIXELS, PIXELS) and pixel == 2.0
    assert extent == (500_000.0, 500_000.0 + 2.0 * PIXELS, 4_500_000.0 - 2.0 * PIXELS, 4_500_000.0)
    assert np.isnan(shade[:3, :3]).all()  # the pixels without a value
    inside = shade[np.isfinite(shade)]
    assert inside.min() >= 0.0 and inside.max() <= 1.0 and inside.std() > 0.0
    half, _, _ = terrain.relief(path, max_pixels=PIXELS // 2)
    assert half.shape == (PIXELS // 2, PIXELS // 2)
    flat = terrain.multidirectional_shade(np.zeros((5, 5)), 2.0)
    assert np.allclose(flat, np.cos(np.radians(terrain.MULTI_ALTITUDE)))
