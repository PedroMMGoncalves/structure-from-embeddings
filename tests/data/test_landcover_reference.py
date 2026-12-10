"""COS fractions, the reference table and the reference predictors on a two-polygon GeoPackage (review 7.1)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.data import landcover

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")
pytest.importorskip("rasterio")


def _cos(path: Path) -> Path:
    """5.1.1.1 over x 0-60 m and 2.1.1.1 over 60-80 m, y 0-40 m: one 40 m cell of each, and one shared."""
    from shapely.geometry import box

    polygons = gpd.GeoDataFrame({"cos25v1_n4_c": ["5.1.1.1", "2.1.1.1"], "cos25v1_n4_l": ["cork oak", "crops"]},
                                geometry=[box(0.0, 0.0, 60.0, 40.0), box(60.0, 0.0, 80.0, 40.0)], crs="EPSG:3763")
    polygons.to_file(path, layer="cos2025v1", driver="GPKG")
    return path


def _landscape(folder: Path, n_cols: int) -> Path:
    """A built landscape of one row of ``n_cols`` 40 m cells at (0, 40): its table and 2 m mosaics."""
    from structure_from_embeddings.geo.rasters import write_raster

    folder.mkdir(parents=True)
    cols = np.arange(n_cols)
    pd.DataFrame({"cell_id": [f"{folder.name}:r0:c{c}" for c in cols], "row": 0, "col": cols}).to_csv(
        folder / "table_40m.csv", index=False)
    terrain = np.tile(np.arange(20 * n_cols, dtype=float), (20, 1))  # rising 1 m a pixel to the east
    write_raster(terrain, folder / "mdt_2m.tif", left=0.0, top=40.0, crs="EPSG:3763")
    write_raster(terrain + 10.0, folder / "mds_2m.tif", left=0.0, top=40.0, crs="EPSG:3763")
    return folder


def test_fractions_reference_and_predictors_of_two_polygons(tmp_path: Path) -> None:
    cos = _cos(tmp_path / "cos.gpkg")
    fractions = landcover.cos_fractions(cos, np.array([0, 0]), np.array([0, 1]), left=0.0, top=40.0, n_rows=1,
                                        n_cols=2)
    assert list(fractions.columns) == ["cos_2.1.1.1", "cos_5.1.1.1"]
    assert list(fractions["cos_2.1.1.1"]) == [0.0, 0.5] and list(fractions["cos_5.1.1.1"]) == [1.0, 0.5]

    two = _landscape(tmp_path / "two", 2)
    reference = pd.read_parquet(landcover.build_reference(two, cos))
    assert list(reference["cell_id"]) == ["two:r0:c0", "two:r0:c1"]
    # the second cell is half of each class: the tie goes to the lower code (F30)
    assert list(reference["cos_n4"]) == ["5.1.1.1", "2.1.1.1"]
    assert list(reference["cos_share"]) == [1.0, 0.5]
    assert list(reference.columns[3:]) == list(landcover.TERRAIN_COLUMNS)
    apart = landcover.build_reference(two, cos, destination=tmp_path / "reference" / "two")
    assert apart == tmp_path / "reference" / "two" / landcover.REFERENCE_TABLE  # a folder kept apart from the build
    assert pd.read_parquet(apart).equals(reference)

    one = _landscape(tmp_path / "one", 1)  # covered by 5.1.1.1 only
    data = pd.DataFrame({"landscape": ["two", "two", "one"], "row": 0, "col": [0, 1, 0]})
    out = landcover.add_reference_predictors(data, {"two": two, "one": one}, cos)
    assert list(out["cos_2.1.1.1"]) == [0.0, 0.5, 0.0]  # a class absent from a landscape: fraction 0
    assert list(out["cos_5.1.1.1"]) == [1.0, 0.5, 1.0]
    assert out["ter_slope"].notna().all()
