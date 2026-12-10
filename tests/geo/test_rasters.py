import numpy as np
import pytest

from structure_from_embeddings.base.errors import DataError

rasterio = pytest.importorskip("rasterio")

from structure_from_embeddings.geo.grid import grid_shape  # noqa: E402
from structure_from_embeddings.geo.rasters import (  # noqa: E402
    mosaic,
    raster_folder_crs,
    read_grid,
    read_surfaces,
    surfaces_exist,
    write_band,
    write_raster,
)


def test_mosaic_requires_tiles(tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(DataError, match="no GeoTIFF"):
        mosaic(tmp_path / "empty", tmp_path / "out.tif", "EPSG:3763")


def test_read_grid_is_the_grid_of_the_surfaces_and_checks_both_mosaics(tmp_path) -> None:
    assert not surfaces_exist(tmp_path) and raster_folder_crs(tmp_path) == ""
    terrain = np.zeros((90, 65), dtype=np.float32)  # 4 whole cells down, 3 across
    write_raster(terrain, tmp_path / "mdt_2m.tif", left=1000.0, top=5000.0, crs="EPSG:3763")
    write_raster(terrain + 1.0, tmp_path / "mds_2m.tif", left=1000.0, top=5000.0, crs="EPSG:3763")
    assert surfaces_exist(tmp_path) and raster_folder_crs(tmp_path) == "EPSG:3763"
    dtm, _dsm, left, top, pixel_m = read_surfaces(tmp_path)
    assert read_grid(tmp_path) == (left, top, *grid_shape(dtm.shape, pixel_m)) == (1000.0, 5000.0, 4, 3)
    write_raster(terrain[:-2], tmp_path / "mds_2m.tif", left=1000.0, top=5000.0, crs="EPSG:3763")
    for read in (read_grid, read_surfaces):
        with pytest.raises(DataError, match="same grid"):
            read(tmp_path)


def test_mosaic_keeps_the_area_or_point_tag_of_its_tiles(tmp_path) -> None:
    """The published DGT tiles are tagged Area or Point; mosaic returns each tile's tag and the mosaic
    keeps the tag when the tiles agree."""
    tiles = tmp_path / "tiles"
    for name, left, tag in (("a.tif", 1000.0, "Point"), ("b.tif", 1040.0, "Point")):
        write_raster(np.zeros((20, 20), np.float32), tiles / name, left=left, top=5000.0, crs="EPSG:3763")
        with rasterio.open(tiles / name, "r+") as tile:
            tile.update_tags(AREA_OR_POINT=tag)
    assert mosaic(tiles, tmp_path / "m.tif", "EPSG:3763") == {"a.tif": "Point", "b.tif": "Point"}
    with rasterio.open(tmp_path / "m.tif") as merged:
        assert merged.tags()["AREA_OR_POINT"] == "Point"
        assert merged.transform.c == 1000.0 and merged.shape == (20, 40)
    with rasterio.open(tiles / "b.tif", "r+") as tile:
        tile.update_tags(AREA_OR_POINT="Area")
    assert mosaic(tiles, tmp_path / "mixed.tif", "EPSG:3763") == {"a.tif": "Point", "b.tif": "Area"}


def test_the_rasters_keep_their_values_in_a_predictor_and_tiles(tmp_path) -> None:
    """Issue #93: every kept raster is deflated with the predictor of its type in 256 pixel tiles, which keeps
    its values (NaN included) and takes about a third fewer bytes than a plain deflate."""
    rng = np.random.default_rng(0)
    terrain = np.cumsum(rng.normal(0.0, 0.05, (300, 280)), axis=1).astype(np.float32) + 400.0
    terrain[:3, :5] = np.nan
    write_raster(terrain, tmp_path / "mdt_2m.tif", left=1000.0, top=5000.0, crs="EPSG:3763")
    with rasterio.open(tmp_path / "mdt_2m.tif") as src:
        np.testing.assert_array_equal(src.read(1), terrain)
        assert src.profile["tiled"] and src.block_shapes == [(256, 256)] and src.tags(ns="IMAGE_STRUCTURE") == {
            "COMPRESSION": "DEFLATE", "INTERLEAVE": "BAND", "PREDICTOR": "3"}
    counts = rng.integers(0, 70_000, (40, 30)).astype(np.uint32)
    write_band(counts, tmp_path / "returns_1m.tif", left=1000.0, top=5000.0, crs="EPSG:3763", pixel_m=1.0,
               dtype="uint32", nodata=0)
    with rasterio.open(tmp_path / "returns_1m.tif") as src:
        np.testing.assert_array_equal(src.read(1), counts)
        assert src.res == (1.0, 1.0) and src.nodata == 0 and src.tags(ns="IMAGE_STRUCTURE")["PREDICTOR"] == "2"
