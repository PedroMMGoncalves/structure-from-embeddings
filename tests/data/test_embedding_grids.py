"""The cell order of the embedding reads: grids whose values are their own coordinates (review 7.1).

The build tests replace ``embedding_table``; here the grid path behind every ``ae_`` and ``te_``
column runs on local tiles: rows go north to south, columns west to east, cells in input order.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.data import embeddings
from structure_from_embeddings.geo.grid import embedding_grid

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("geopandas")
from rasterio.transform import from_origin  # noqa: E402

CRS = "EPSG:3763"
LEFT, TOP = 1000.0, 5000.0  # a grid of 1 x 2 cells of 40 m: 4 x 8 pixels of 10 m
ROW, COL = np.mgrid[0:4, 0:8]


def _tile(path: Path, values: np.ndarray) -> Path:
    with rasterio.open(path, "w", driver="GTiff", height=4, width=8, count=64, dtype="int8", crs=CRS,
                       transform=from_origin(LEFT, TOP, 10.0, 10.0), nodata=-128) as dst:
        dst.write(np.broadcast_to(values, (64, 4, 8)).astype(np.int8))
    return path


def test_alphaearth_keeps_row_and_column_order_and_fills_a_half_empty_tile(tmp_path, monkeypatch) -> None:
    from structure_from_embeddings.catalog import alphaearth, alphaearth_reader

    position = 10 * ROW + COL  # 0 ... 37
    first = _tile(tmp_path / "first.tif", np.where(COL < 4, -128, position))  # its west half empty
    second = _tile(tmp_path / "second.tif", np.full((4, 8), 100))
    tiles = {"gs://first": first, "gs://second": second}

    class Reader:
        def cogs(self, aoi, year):
            return list(tiles)

        def open(self, uri):
            return rasterio.open(tiles[uri])

    monkeypatch.setattr(alphaearth_reader, "active_reader", lambda: Reader())
    transform, height, width, bounds, _factor = embedding_grid(LEFT, TOP, 1, 2, 40.0)
    grid = embeddings.alphaearth_grid(bounds, 2024, transform, height, width, CRS)
    assert grid.shape == (64, 4, 8)
    expected = alphaearth.dequantize_embeddings(np.where(COL < 4, 100, position)).astype(np.float32)
    for band in (0, 63):
        assert np.array_equal(grid[band], expected), band  # the first tile wins; the second fills its gaps


def test_tessera_keeps_row_and_column_order_and_moves_the_band_axis_first(monkeypatch) -> None:
    stores: list[str] = []

    class Zarr:
        def __init__(self, store_url):
            stores.append(store_url)

        def read_region(self, bbox, year):
            bands = np.arange(128)[None, None, :]
            values = (1000.0 * bands + 10.0 * ROW[:, :, None] + COL[:, :, None]).astype(np.float32)
            return values, from_origin(LEFT, TOP, 10.0, 10.0), CRS  # (H, W, bands), as the store gives it

    # a stand-in module: geotessera is an optional extra that CI does not install
    monkeypatch.setitem(sys.modules, "geotessera", types.SimpleNamespace(GeoTesseraZarr=Zarr))
    transform, height, width, bounds, _factor = embedding_grid(LEFT, TOP, 1, 2, 40.0)
    grid = embeddings.tessera_grid(bounds, 2024, transform, height, width, CRS)
    assert grid.shape == (128, 4, 8)
    assert np.array_equal(grid[0], (10.0 * ROW + COL).astype(np.float32))
    assert np.array_equal(grid[127], (127000.0 + 10.0 * ROW + COL).astype(np.float32))
    assert stores == [embeddings.TESSERA_STORE]  # the pinned variant, not the default of the installed geotessera
    assert embeddings.TESSERA_STORE.endswith("/v1.1-dclimate")


def test_tessera_pixels_without_a_tile_stay_nan_and_are_reported(monkeypatch, caplog) -> None:
    class Zarr:
        def __init__(self, store_url):
            pass

        def read_region(self, bbox, year):
            values = np.ones((4, 8, 128), dtype=np.float32)
            values[:, :2] = np.nan  # the west quarter has no tile
            return values, from_origin(LEFT, TOP, 10.0, 10.0), CRS

    monkeypatch.setitem(sys.modules, "geotessera", types.SimpleNamespace(GeoTesseraZarr=Zarr))
    transform, height, width, bounds, _factor = embedding_grid(LEFT, TOP, 1, 2, 40.0)
    with caplog.at_level("WARNING", logger=embeddings.__name__):
        grid = embeddings.tessera_grid(bounds, 2024, transform, height, width, CRS)
    assert np.isnan(grid[:, :, :2]).all() and (grid[:, :, 2:] == 1.0).all()  # NaN, never a zero
    assert "TESSERA 2024: 8 of 32 pixels have no value" in caplog.text


def test_tessera_without_geotessera_names_the_extra_and_the_python_it_needs(monkeypatch) -> None:
    from structure_from_embeddings.base.errors import MissingDependencyError

    monkeypatch.setitem(sys.modules, "geotessera", None)  # as on Python 3.11, where the extra installs nothing
    transform, height, width, bounds, _factor = embedding_grid(LEFT, TOP, 1, 2, 40.0)
    with pytest.raises(MissingDependencyError, match=r"Python 3\.12.*structure-from-embeddings\[tessera\]"):
        embeddings.tessera_grid(bounds, 2024, transform, height, width, CRS)


def test_embedding_table_gives_each_cell_its_own_block_in_input_order(monkeypatch) -> None:
    # a grid of 2 x 2 cells: each 4 x 4 block holds 10 * row + col of its cell, plus a pixel offset that averages out
    cell = 10.0 * (np.mgrid[0:8, 0:8][0] // 4) + np.mgrid[0:8, 0:8][1] // 4
    offset = np.tile([[-1.5, -0.5, 0.5, 1.5]], (8, 2))

    def grid(bands, sign):
        return lambda bounds, year, transform, height, width, crs: np.broadcast_to(
            sign * (cell + offset), (bands, height, width)).astype(np.float32)

    monkeypatch.setattr(embeddings, "alphaearth_grid", grid(64, 1.0))
    monkeypatch.setattr(embeddings, "tessera_grid", grid(128, -1.0))
    rows, cols = np.array([1, 0, 1, 0]), np.array([1, 0, 0, 1])
    table = embeddings.embedding_table(rows, cols, left=LEFT, top=TOP, n_rows=2, n_cols=2, year=2024, crs=CRS)
    assert list(table.columns) == [*embeddings.ALPHAEARTH_COLUMNS, *embeddings.TESSERA_COLUMNS]
    assert list(table["ae_00"]) == [11.0, 0.0, 10.0, 1.0]
    assert list(table["ae_63"]) == [11.0, 0.0, 10.0, 1.0]
    assert list(table["te_127"]) == [-11.0, 0.0, -10.0, -1.0]


def test_embeddings_of_10_and_20_m_cells_are_the_native_pixel_and_the_mean_of_four(monkeypatch) -> None:
    """Issue #93: the embeddings are read on the same 10 m grid at every cell size. A 10 m cell takes its
    pixel (a factor of 1: the native pixel resampled to the grid of the landscape, as for the 40 m mean), a
    20 m cell the mean of its four pixels, a missing pixel left out; a 40 m cell is the mean of its 16."""
    pixels = np.arange(64, dtype=np.float32).reshape(8, 8)
    pixels[0, 1] = np.nan
    seen: list[tuple[int, int]] = []

    def grid(bands):
        def read(bounds, year, transform, height, width, crs):
            seen.append((height, width))
            assert (transform.a, transform.c, transform.f) == (10.0, LEFT, TOP)  # the one 10 m grid
            return np.broadcast_to(pixels[:height, :width], (bands, height, width)).astype(np.float32)
        return read

    monkeypatch.setattr(embeddings, "alphaearth_grid", grid(64))
    monkeypatch.setattr(embeddings, "tessera_grid", grid(128))
    ten = embeddings.embedding_table(np.array([0, 7, 0]), np.array([0, 7, 1]), left=LEFT, top=TOP, n_rows=8,
                                     n_cols=8, year=2024, cell_m=10.0, crs=CRS)
    assert ten["ae_00"].iloc[:2].tolist() == [0.0, 63.0] and np.isnan(ten["ae_00"].iloc[2])
    twenty = embeddings.embedding_table(np.array([0, 3]), np.array([0, 3]), left=LEFT, top=TOP, n_rows=4, n_cols=4,
                                        year=2024, cell_m=20.0, crs=CRS)
    np.testing.assert_allclose(twenty["te_000"], [np.mean([0.0, 8.0, 9.0]), np.mean([54.0, 55.0, 62.0, 63.0])],
                               rtol=1e-6)  # float32 means
    forty = embeddings.embedding_table(np.array([1]), np.array([1]), left=LEFT, top=TOP, n_rows=2, n_cols=2,
                                       year=2024, cell_m=40.0, crs=CRS)
    assert forty["ae_00"].tolist() == [float(pixels[4:, 4:].mean())]
    assert set(seen) == {(8, 8)}  # the same grid of 8 x 8 pixels whatever the cell size
