import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.palette import TYPE_COLOURS, rgb
from structure_from_embeddings.maps.geotiff import (
    TYPE_NODATA,
    write_class_raster,
    write_type_raster,
)

rasterio = pytest.importorskip("rasterio")


def test_class_raster_carries_its_grid_colours_and_names(tmp_path) -> None:
    from rasterio.transform import Affine

    grid = np.array([[0, 1, 2], [TYPE_NODATA, 2, 1]], dtype=np.uint8)
    names = {2: "two", 0: "zero", 1: "one"}
    path = write_class_raster(
        grid, tmp_path / "classes.tif", transform=Affine(40.0, 0.0, 1000.0, 0.0, -40.0, 2000.0),
        crs="EPSG:3763", colours={0: (1, 2, 3, 255), 1: (4, 5, 6, 255), 2: (7, 8, 9, 255)},
        description="some classes", class_names=names,
    )
    with rasterio.open(path) as src:
        assert src.dtypes == ("uint8",) and src.nodata == TYPE_NODATA and src.count == 1
        assert np.array_equal(src.read(1), grid)
        assert (src.transform.c, src.transform.f, src.transform.a) == (1000.0, 2000.0, 40.0)
        assert src.descriptions == ("some classes",)
        colours = src.colormap(1)
        band_tags, tags = src.tags(1), src.tags()
    assert colours[2] == (7, 8, 9, 255) and colours[TYPE_NODATA] == (0, 0, 0, 0)
    assert {key: band_tags[key] for key in ("CLASS_0", "CLASS_1", "CLASS_2")} == {
        "CLASS_0": "zero", "CLASS_1": "one", "CLASS_2": "two",
    }
    assert tags["CLASS_NAMES"] == "zero; one; two"


def test_type_raster_is_the_class_raster_of_the_types(tmp_path) -> None:
    from rasterio.transform import Affine

    predictions = pd.DataFrame({"stype": [0.0, 7.0, np.nan, 3.0]})
    rows, cols = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    names = {i: f"{i + 1}: type" for i in (0, 3, 7)}
    typed = write_type_raster(predictions, rows, cols, tmp_path / "types.tif", names, left=500.0, top=900.0,
                              n_rows=2, n_cols=2, crs="EPSG:3763")
    generic = write_class_raster(
        np.array([[0, 7], [TYPE_NODATA, 3]], dtype=np.uint8), tmp_path / "generic.tif",
        transform=Affine(40.0, 0.0, 500.0, 0.0, -40.0, 900.0), crs="EPSG:3763",
        colours={i: (*rgb(TYPE_COLOURS[i % len(TYPE_COLOURS)]), 255) for i in sorted(names)},
        description="structure type", class_names=names,
    )
    assert typed.read_bytes() == generic.read_bytes()
    with rasterio.open(typed) as src:
        colours = src.colormap(1)
    assert colours[0][:3] == (220, 239, 227) and colours[7][:3] == (169, 217, 190)  # the colours wrap after six


def test_a_product_raster_is_tiled_with_its_statistics_and_average_overviews(tmp_path) -> None:
    """SPEC_v1 5.3: blocks of 512, deflate with a predictor, statistics, overviews averaged; the cells unchanged."""
    from rasterio.enums import Resampling
    from rasterio.transform import Affine

    from structure_from_embeddings.maps.geotiff import NODATA, overview_factors, write_band_raster

    rng = np.random.default_rng(3)
    cover = rng.random((600, 700)).astype(np.float32)
    cover[:50, :50] = NODATA
    height = (cover * 30.0).astype(np.float32)
    path = write_band_raster({"cover": cover, "height": height}, tmp_path / "map.tif",
                             transform=Affine(40.0, 0.0, 0.0, 0.0, -40.0, 24_000.0), crs="EPSG:3763",
                             tags={"LIMITS_1": "not validated"})
    assert overview_factors(700, 600) == [2] and overview_factors(1250, 1250) == [2, 4] and overview_factors(8, 4) == []
    with rasterio.open(path) as src:
        profile = src.profile
        assert (profile["tiled"], profile["blockxsize"], profile["blockysize"]) == (True, 512, 512)
        assert src.compression.name == "deflate" and src.tags(ns="IMAGE_STRUCTURE").get("PREDICTOR") == "3"
        assert src.descriptions == ("cover", "height") and src.tags()["LIMITS_1"] == "not validated"
        assert np.array_equal(src.read(1), cover) and np.array_equal(src.read(2), height)
        assert src.overviews(1) == [2] and src.tags(ns="rio_overview") == {"resampling": "average"}
        half = src.read(1, out_shape=(300, 350), resampling=Resampling.nearest)  # the overview level
        stats = src.tags(1)
    valid = cover[cover != NODATA].astype(np.float64)
    assert float(stats["STATISTICS_MINIMUM"]) == valid.min() and float(stats["STATISTICS_MAXIMUM"]) == valid.max()
    assert float(stats["STATISTICS_MEAN"]) == pytest.approx(valid.mean())
    assert float(stats["STATISTICS_VALID_PERCENT"]) == pytest.approx(100 * valid.size / cover.size)
    block = cover[100:102, 100:102].astype(np.float64).mean()
    assert half[50, 50] == pytest.approx(block, rel=1e-6)  # the overview averages the 2 x 2 cells
    assert half[0, 0] == NODATA  # a block of no data stays no data


def test_a_tiled_class_raster_keeps_its_colours_and_takes_the_nearest_class(tmp_path) -> None:
    """SPEC_v1 5.3: the overviews of a class raster take a class of each block, never an average of classes."""
    from rasterio.transform import Affine

    rows, cols = np.indices((520, 530))
    # classes 1 and 3 in a checkerboard flipped from one 2 x 2 block to the next, so a pixel at the same place in
    # every block is 1 in half of them; class 2 is in the typology, not in the raster
    classes = np.where((rows + cols + rows // 2 + cols // 2) % 2 == 0, 1, 3).astype(np.uint8)
    classes[:10] = TYPE_NODATA
    # GDAL averages a band with a colour table in colour space and takes the nearest entry: class 2's colour is
    # halfway between 1's and 3's, so averaged overviews would be class 2, which no block holds
    colours = {1: (10, 20, 30, 255), 2: (110, 120, 130, 255), 3: (210, 220, 230, 255)}
    path = write_class_raster(classes, tmp_path / "types.tif", transform=Affine(40.0, 0.0, 0.0, 0.0, -40.0, 0.0),
                              crs="EPSG:3763", colours=colours, description="structure type",
                              class_names={1: "b", 2: "c", 3: "d"}, tags={"TYPOLOGY": "own-1234"}, tiled=True)
    with rasterio.open(path) as src:
        assert src.profile["tiled"] and src.profile["blockxsize"] == 512 and src.overviews(1) == [2]
        assert src.tags(ns="rio_overview") == {"resampling": "nearest"} and src.colormap(1)[3] == colours[3]
        assert np.array_equal(src.read(1), classes) and src.tags()["TYPOLOGY"] == "own-1234"
        assert src.tags(1)["CLASS_1"] == "b" and float(src.tags(1)["STATISTICS_MAXIMUM"]) == 3.0
    with rasterio.open(path, overview_level=0) as level:  # the overview itself, not a resampled read
        assert (level.height, level.width) == (260, 265)
        half = level.read(1)
    blocks = classes.reshape(260, 2, 265, 2).transpose(0, 2, 1, 3).reshape(260, 265, 4)
    assert (blocks == half[:, :, None]).any(axis=2).all()  # every overview pixel is one of its block's four cells
    assert set(np.unique(half)) == {1, 3, TYPE_NODATA}  # no class 2 made by averaging 1 and 3
    untiled = write_class_raster(classes, tmp_path / "plain.tif", transform=Affine(40.0, 0.0, 0.0, 0.0, -40.0, 0.0),
                                 crs="EPSG:3763", colours={0: (1, 2, 3, 255)}, description="d", class_names={0: "a"})
    with rasterio.open(untiled) as src:
        assert not src.profile.get("tiled", False) and src.overviews(1) == [] and "STATISTICS_MAXIMUM" not in src.tags(1)
