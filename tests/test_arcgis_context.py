"""The context inputs in the toolbox: 2.1 asks for them, 3.1 and 3.3 may replace their sources."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .test_arcgis_toolbox import tools

WORKSPACE = "C:/ws"


def _train(**extra: object) -> list[str]:
    values = {"workspace": WORKSPACE, "landscapes": ["a", "b", "c"], "family": "temporal", "settings": None,
              "typology": "own", "typology_file": None, "test": True, "forest": None, "forest_field": None,
              "table": None, "output": "C:/ws/models/temporal.sfemodel", "force": False, **extra}
    (train, _models) = tools.calls("2.1", values)
    return train


def test_tool_2_1_passes_the_context_inputs_in_the_package_names() -> None:
    train = _train(inputs="'study (all five)'", burned="C:/icnf", burned_field=None, dem=None)
    assert "--inputs=study" in train and "--burned=C:/icnf" in train
    assert not [a for a in train if a.startswith(("--dem", "--burned-field"))]
    train = _train(inputs=["neighbourhood", "terrain"], burned=None, burned_field=None, dem="C:/dem.tif")
    assert "--inputs=ctx,terrain" in train and "--dem=C:/dem.tif" in train
    assert not [a for a in _train(inputs=None) if a.startswith("--inputs")]
    with pytest.raises(tools.ToolError, match="Unknown context input slope"):
        _train(inputs=["slope"])


def _model(folder: Path, blocks: list[str] | None) -> str:
    folder.mkdir(parents=True)
    context = {"blocks": blocks} if blocks else None
    (folder / "model.json").write_text(json.dumps({"inputs": {"columns": [], "context": context}}), encoding="utf-8")
    return str(folder)


def test_a_map_passes_its_sources_and_3_3_its_forest_layer_to_a_model_with_forest_types(tmp_path) -> None:
    hazard = {"aoi": "aoi.gpkg", "year": 2024, "forest": "C:/cos.gpkg", "forest_layer": "cos", "forest_field": "c",
              "table": None, "output": str(tmp_path / "h.tif"), "cover_cut": 0.5, "height_cut": 8.0,
              "grid_epsg": None, "force": False, "sheet": False, "title": "t", "burned": None, "burned_field": None,
              "dem": None}
    typed = _model(tmp_path / "typed.sfemodel", ["ctx", "type", "years"])
    predict = tools.calls("3.3", {**hazard, "model": typed, "burned": "C:/fires.gpkg", "burned_field": "ano"})[0]
    assert predict[:2] == ["map", "predict"]
    assert "--forest=C:/cos.gpkg" in predict and "--forest-layer=cos" in predict and "--forest-field=c" in predict
    assert "--burned=C:/fires.gpkg" in predict and "--burned-field=ano" in predict
    plain = _model(tmp_path / "plain.sfemodel", None)
    predict = tools.calls("3.3", {**hazard, "model": plain})[0]
    assert not [a for a in predict if a.startswith(("--forest", "--burned", "--dem"))]
    assert tools.model_blocks(typed) == ["ctx", "type", "years"] and tools.model_blocks(tmp_path / "none") == []
    structure = tools.calls("3.1", {"aoi": "aoi.gpkg", "year": 2024, "model": typed, "output": str(tmp_path / "s.tif"),
                                    "grid_epsg": None, "force": False, "dem": "C:/dem.tif"})[0]
    assert "--dem=C:/dem.tif" in structure and not [a for a in structure if a.startswith("--forest")]
