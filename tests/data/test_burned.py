"""The burned-area table on synthetic ICNF layers with known overlaps."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data import burned

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")
pytest.importorskip("rasterio")


def _layer(folder: Path, period: str, boxes: list[tuple[float, float, float, float]], crs: str = "EPSG:3763") -> Path:
    """A zipped shapefile ``ardida_<period>.zip`` of rectangles, as the ICNF layers were downloaded."""
    from shapely.geometry import box

    shp = folder / f"_{period}"
    shp.mkdir(parents=True)
    gpd.GeoDataFrame({"ano": [period] * len(boxes)}, geometry=[box(*b) for b in boxes], crs=crs).to_file(
        shp / f"ardida_{period}.shp")
    path = folder / f"ardida_{period}.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for part in shp.iterdir():
            archive.write(part, part.name)
    return path


def _landscape(folder: Path, n_cols: int, crs: str = "EPSG:3763") -> Path:
    """A built landscape of one row of ``n_cols`` 40 m cells at (0, 40): its table and 2 m mosaics."""
    from structure_from_embeddings.geo.rasters import write_raster

    folder.mkdir(parents=True)
    cols = np.arange(n_cols)
    pd.DataFrame({"cell_id": [f"{folder.name}:r0:c{c}" for c in cols], "row": 0, "col": cols}).to_csv(
        folder / "table_40m.csv", index=False)
    terrain = np.zeros((20, 20 * n_cols))
    write_raster(terrain, folder / "mdt_2m.tif", left=0.0, top=40.0, crs=crs)
    write_raster(terrain + 10.0, folder / "mds_2m.tif", left=0.0, top=40.0, crs=crs)
    return folder


def test_known_overlaps_give_known_shares(tmp_path: Path) -> None:
    layers_dir = tmp_path / "icnf"
    # 2018: a quarter of the first cell (x 0-20, y 20-40: 4 of its 16 pixel centres) and the whole third cell;
    # 1990-1999: half of the second cell (x 40-60); 2009: outside the landscape
    _layer(layers_dir, "2018", [(0.0, 20.0, 20.0, 40.0), (80.0, 0.0, 120.0, 40.0)])
    _layer(layers_dir, "1990_1999", [(40.0, 0.0, 60.0, 40.0)])
    _layer(layers_dir, "2009", [(500.0, 500.0, 600.0, 600.0)])
    assert list(burned.raw_layers(layers_dir)) == ["1990_1999", "2009", "2018"]  # oldest first
    layers = burned.load_layers(layers_dir)
    land = _landscape(tmp_path / "land", 3)
    path = burned.build_burned(land, layers, destination=tmp_path / "apart" / "land")
    assert path == tmp_path / "apart" / "land" / burned.BURNED_TABLE and not (land / burned.BURNED_TABLE).exists()
    table = pd.read_csv(path)
    assert list(table.columns) == ["cell_id", "burned_1990_1999", "burned_2009", "burned_2018"]
    assert table["burned_2018"].tolist() == [0.25, 0.0, 1.0]
    assert table["burned_1990_1999"].tolist() == [0.0, 0.5, 0.0]
    assert table["burned_2009"].tolist() == [0.0, 0.0, 0.0]
    assert burned.build_burned(land, layers) == land / burned.BURNED_TABLE  # into the landscape folder by default


def test_the_shares_are_written_as_the_kept_tables(tmp_path: Path) -> None:
    layers_dir = tmp_path / "icnf"
    _layer(layers_dir, "2020", [(0.0, 0.0, 10.0, 30.0)])  # 3 of 16 pixels: 0.1875
    shares = burned.burned_fractions(burned.load_layers(layers_dir), np.array([0]), np.array([0]), left=0.0,
                                     top=40.0, n_rows=1, n_cols=1)
    assert shares["burned_2020"].tolist() == [0.1875]
    path = burned.build_burned(_landscape(tmp_path / "one", 1), burned.load_layers(layers_dir))
    assert path.read_text(encoding="utf-8").splitlines()[1] == "one:r0:c0,0.1875"  # %.4g, no index


def test_a_grid_outside_portugal_or_no_layer_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="no burned-area layer"):
        burned.raw_layers(tmp_path)
    layers_dir = tmp_path / "icnf"
    _layer(layers_dir, "2018", [(0.0, 0.0, 10.0, 10.0)])
    elsewhere = _landscape(tmp_path / "navarra", 1, crs="EPSG:25830")
    with pytest.raises(DataError, match="the burned areas are in EPSG:3763"):
        burned.build_burned(elsewhere, burned.load_layers(layers_dir))
    with pytest.raises(DataError, match="not built"):
        burned.build_burned(tmp_path / "absent", {})
    assert burned.default_burned_layers(tmp_path) == tmp_path / "raw" / "icnf_areas_ardidas"
