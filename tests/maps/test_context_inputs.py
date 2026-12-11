"""A model folder with context inputs (maps.context_inputs): trained, recorded, tested, loaded and mapped."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data import context, embedding_product
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.maps.train import TrainRequest, plan_training, train_folder

pytest.importorskip("rasterio")
SMALL = "epochs=1; d=16; heads=2; ff=32"


def _plane_dem(source, *, left, top, rows, cols, pixel_m, crs):
    """A terrain that rises toward the south and to the east, everywhere."""
    y = top - (np.arange(rows)[:, None] + 0.5) * pixel_m
    x = left + (np.arange(cols)[None, :] + 0.5) * pixel_m
    return (500.0 - 0.05 * y + 0.02 * x).astype(np.float32) + np.zeros((rows, cols), np.float32)


@pytest.fixture
def stand_ins(monkeypatch, data):
    """The yearly embeddings of a landscape and the DEM, without the network: values that depend on place and year."""
    features = embedding_columns(data)
    reads: list[int] = []

    def landscape_embeddings(path, rows, cols, *, left, top, n_rows, n_cols, year, crs, reuse=True):
        reads.append(year)
        x, y = left + (np.asarray(cols) + 0.5) * 40.0, top - (np.asarray(rows) + 0.5) * 40.0
        return pd.DataFrame({name: np.sin(x / (300.0 + 70 * i)) + np.cos(y / 410.0) + 0.01 * (year - 2020)
                             for i, name in enumerate(features)})

    monkeypatch.setattr(embedding_product, "landscape_embeddings", landscape_embeddings)
    monkeypatch.setattr(context, "read_dem", _plane_dem)
    return reads


def test_the_temporal_family_needs_the_yearly_block(landscapes, data_root) -> None:
    pytest.importorskip("torch")
    with pytest.raises(ConfigError, match="temporal family reads the yearly embeddings"):
        plan_training(TrainRequest(family="temporal", inputs=("ctx",)))


def test_the_family_and_the_blocks_go_together(landscapes, data_root) -> None:
    with pytest.raises(ConfigError, match="go with the temporal family, not ridge"):
        plan_training(TrainRequest(family="ridge", inputs=("years",)))
    with pytest.raises(ConfigError, match="forest layer"):
        plan_training(TrainRequest(family="ridge", inputs=("type",)))
    with pytest.raises(ConfigError, match="burned-area layers"):
        plan_training(TrainRequest(family="ridge", inputs=("fire",)))


def test_a_ridge_with_neighbourhood_and_terrain_records_its_inputs_and_tests_on_them(tmp_path, landscapes, data_root,
                                                                                      stand_ins) -> None:
    from structure_from_embeddings.maps.model_folder import load_model_folder
    from structure_from_embeddings.maps.train import retest_folder

    folder = tmp_path / "ridge.sfemodel"
    result = train_folder(landscapes, data_root, folder, TrainRequest(family="ridge", inputs=("ctx", "terrain")),
                          log=lambda _: None)
    columns = result.record["inputs"]["columns"]
    assert columns[:6] == ["ae_00", "ae_01", "ae_02", "te_000", "te_001", "te_002"]
    assert columns[6:12] == [f"nb_{c}" for c in columns[:6]] and columns[12:] == list(context.TERRAIN_COLUMNS)
    recorded = result.record["inputs"]["context"]
    assert recorded["blocks"] == ["ctx", "terrain"] and recorded["dem"]["source"] == "copernicus"
    assert recorded["forest"] is None and recorded["burned"] is None and recorded["positions"] is None
    assert stand_ins == []  # no yearly block: no other year read
    assert result.test is not None and len(result.test["per_landscape"]) == 3
    card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
    assert card["context"] == ["neighbourhood", "terrain: copernicus-dem-glo30"]
    assert "- context: neighbourhood" in (folder / "card.md").read_text(encoding="utf-8")
    model = load_model_folder(folder)
    assert model.context == recorded and list(model.features) == columns
    again = retest_folder(folder, {ls.name: ls for ls in landscapes}, data_root)
    assert again.test["r2"] == result.test["r2"]  # the test builds the same inputs again


def test_the_temporal_family_trains_on_the_yearly_block_and_keeps_each_year_in_the_landscape(
        tmp_path, landscapes, data_root, stand_ins) -> None:
    pytest.importorskip("torch")
    from structure_from_embeddings.maps.model_folder import load_model_folder

    folder = tmp_path / "temporal.sfemodel"
    request = TrainRequest(family="temporal", params=SMALL, test="none", inputs=("ctx", "terrain", "years"),
                           max_train_cells=400)
    result = train_folder(landscapes, data_root, folder, request, log=lambda _: None)
    columns = result.record["inputs"]["columns"]
    assert "y0_ae_00" in columns and columns[-1] == "yok8" and result.record["inputs"]["context"]["positions"] == 9
    assert sorted(set(stand_ins)) == list(range(2017, 2024))  # the years before 2024, back to 2017, once each
    assert len(stand_ins) == 7 * len(landscapes)
    model = load_model_folder(folder)
    assert model.kind == "temporal" and model.context["blocks"] == ["ctx", "terrain", "years"]


def test_a_context_model_maps_an_area_in_tiles_as_in_one_pass(tmp_path, landscapes, data_root, stand_ins,
                                                              monkeypatch) -> None:
    """The neighbourhood of a cell at a tile's edge reads the ring across the edge: four tiles give one map."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    from shapely.geometry import box

    import structure_from_embeddings.data.embeddings as readers
    from structure_from_embeddings.geo.area import area_grid, cell_mask, read_area
    from structure_from_embeddings.maps.area_map import predict_area
    from structure_from_embeddings.maps.model_folder import load_model_folder

    features = ["ae_00", "ae_01", "ae_02", "te_000", "te_001", "te_002"]
    asked = []

    def embedding_table(rows, cols, *, left, top, n_rows, n_cols, year, crs, cell_m=40.0):
        asked.append(year)
        x, y = left + (np.asarray(cols) + 0.5) * cell_m, top - (np.asarray(rows) + 0.5) * cell_m
        return pd.DataFrame({name: np.sin(x / (300.0 + 70 * i)) + np.cos(y / 410.0) for i, name in enumerate(features)})

    monkeypatch.setattr(readers, "embedding_table", embedding_table)
    folder = tmp_path / "ridge.sfemodel"
    train_folder(landscapes, data_root, folder, TrainRequest(family="ridge", test="none", inputs=("ctx", "terrain")),
                 log=lambda _: None)
    model = load_model_folder(folder)
    path = tmp_path / "square.gpkg"
    gpd.GeoDataFrame({"name": ["square"]}, geometry=[box(9_000.0, 49_000.0, 11_000.0, 51_000.0)],
                     crs="EPSG:3763").to_file(path, layer="square", driver="GPKG", engine="pyogrio")
    grid = area_grid(read_area(path), "EPSG:3763")
    mask = cell_mask(grid)
    record = {"layer": "square", "cells_inside": int(mask.sum())}
    tiled = predict_area(model, grid, mask, 2023, tmp_path / "tiled.tif", area=record, log=lambda _: None)
    single = predict_area(model, grid, mask, 2023, tmp_path / "single.tif", area=record, log=lambda _: None,
                          tile_cells=1_000)
    assert tiled.tiles == 4 and single.tiles == 1 and set(asked) == {2023}
    import rasterio

    with rasterio.open(tmp_path / "tiled.tif") as a, rasterio.open(tmp_path / "single.tif") as b:
        np.testing.assert_array_equal(a.read(), b.read())
        assert (a.read(1) != -9999.0).sum() == mask.sum()
    sidecar = json.loads((tmp_path / "tiled.json").read_text(encoding="utf-8"))
    assert sidecar["context"] == {"blocks": ["ctx", "terrain"], "forest": None, "burned": None, "dem": "copernicus"}


def test_a_context_model_refuses_a_box_map(tmp_path, landscapes, data_root, stand_ins) -> None:
    from structure_from_embeddings.maps.model_folder import load_model_folder
    from structure_from_embeddings.maps.predict import predict_box

    folder = tmp_path / "ridge.sfemodel"
    train_folder(landscapes, data_root, folder, TrainRequest(family="ridge", test="none", inputs=("terrain",)),
                 log=lambda _: None)
    with pytest.raises(ConfigError, match="map a study area with --aoi"):
        predict_box([], data_root, (-8.1, 40.0, -8.09, 40.01), 2024, tmp_path / "box.tif",
                    model=load_model_folder(folder), log=lambda _: None)


def test_the_context_years_of_a_map() -> None:
    from structure_from_embeddings.maps.context_inputs import context_years

    assert context_years(None, 2024) == [2024]
    assert context_years({"blocks": ["ctx"]}, 2024) == [2024]
    assert context_years({"blocks": ["years"]}, 2019) == [2019, 2018, 2017]


def test_the_commands_take_the_context_inputs_and_their_sources(tmp_path, data_root, stand_ins) -> None:
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    from shapely.geometry import box
    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app

    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
                        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8")
    common = ["--registry", str(registry), "--data-root", str(data_root)]
    folder = tmp_path / "ridge.sfemodel"
    result = CliRunner().invoke(app, ["map", "train", "--output", str(folder), "--model", "ridge", "--inputs",
                                      "ctx,terrain", "--test", "none", *common])
    assert result.exit_code == 0, result.output
    assert json.loads((folder / "model.json").read_text(encoding="utf-8"))["inputs"]["context"]["blocks"] == [
        "ctx", "terrain"]
    for name in ("model.json", "card.json", "card.md", "train.manifest.json"):  # no folder of this computer
        text = (folder / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and json.dumps(str(tmp_path))[1:-1] not in text, name
    assert "train.manifest.json" in {path.name for path in folder.iterdir()}
    result = CliRunner().invoke(app, ["map", "train", "--output", str(tmp_path / "m.joblib"), "--model", "ridge",
                                      "--inputs", "terrain", *common])
    assert result.exit_code == 2 and "--inputs go with a model folder" in result.output
    result = CliRunner().invoke(app, ["map", "train", "--output", str(tmp_path / "t.sfemodel"), "--model", "ridge",
                                      "--inputs", "years", *common])
    assert result.exit_code == 2 and "go with the temporal family" in result.output
    aoi = tmp_path / "square.gpkg"
    gpd.GeoDataFrame({"name": ["square"]}, geometry=[box(9_000.0, 49_000.0, 9_400.0, 49_400.0)],
                     crs="EPSG:3763").to_file(aoi, layer="square", driver="GPKG", engine="pyogrio")
    predict = ["map", "predict", "--aoi", str(aoi), "--crs", "EPSG:3763", "--year", "2023", "--output",
               str(tmp_path / "map.tif")]
    result = CliRunner().invoke(app, [*predict, "--model-file", str(folder), "--dem", str(tmp_path / "none.tif")])
    assert result.exit_code == 2 and "DEM not found" in result.output
    result = CliRunner().invoke(app, ["map", "predict", "--bbox", "-8.1,40.0,-8.09,40.01", "--year", "2023",
                                      "--output", str(tmp_path / "box.tif"), "--model-file", str(folder), "--dem",
                                      "copernicus"])
    assert result.exit_code == 2 and "go with a model with context inputs, which maps --aoi" in result.output
