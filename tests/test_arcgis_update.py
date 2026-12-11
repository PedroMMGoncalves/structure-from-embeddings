"""Toolbox tool 3.6 Update an Old LiDAR Map (Advanced), without ArcGIS (SPEC_v1 4.4, block B10)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .test_arcgis_products import STAND_IN
from .test_arcgis_toolbox import UPDATE, _Parameter, tools
from .test_arcgis_toolbox import (
    pyt as pyt,  # the fixture: the .pyt loaded with a stand-in for arcpy
)
from .update_data import MAP_YEAR, flown_twice_workspace


def _messages(**changes: object) -> list[tuple[str, str, str]]:
    return tools.check("3.6", {**UPDATE, **changes})


def test_the_update_tool_runs_map_update_on_the_workspace_landscapes() -> None:
    (argv,) = tools.calls("3.6", UPDATE)
    run = tools.run_folder(UPDATE["output"])
    assert run == "C:/work/maps/n001 2024_run" == tools.tool_run_folder("3.6", UPDATE)
    assert argv == ["map", "update", "n001_2017", "--year=2024", "--model-file=C:/models/navarra update.joblib",
                    "--output=C:/work/maps/n001 2024.tif",
                    "--registry=" + os.path.join("C:/work/sfe workspace", "landscapes.yaml"),  # noqa: PTH118
                    "--data-root=" + os.path.join("C:/work/sfe workspace", "landscapes"),  # noqa: PTH118
                    "--json-out=" + os.path.join(run, "update.json")]  # noqa: PTH118 - as the tool writes it
    (forced,) = tools.calls("3.6", {**UPDATE, "force": True})
    assert forced == [*argv, "--force"]
    assert tools.byproducts("3.6", UPDATE) == []
    for wrong, text in ((False, tools.EXTRAPOLATION_REQUIRED), (None, tools.EXTRAPOLATION_REQUIRED)):
        with pytest.raises(tools.ToolError, match="^Tick this box to run"):
            tools.calls("3.6", {**UPDATE, "extrapolation": wrong})
        assert text.startswith("Tick this box")
    for name in ("", "-x", "--year=2017"):
        with pytest.raises(tools.ToolError, match="Choose a built landscape"):
            tools.calls("3.6", {**UPDATE, "landscape": name})
    with pytest.raises(tools.ToolError, match="must be a number"):
        tools.calls("3.6", {**UPDATE, "year": "2024"})


def test_the_update_dialog_checks_the_landscape_its_year_the_model_and_the_tick(tmp_path: Path) -> None:
    built = {"n001_2017": 2017, "lousa": 2024}
    assert _messages(built=built) == []
    assert _messages() == []  # no landscape list yet: the package checks the name and the year
    (unknown,) = _messages(built=built, landscape="arga")
    assert unknown[:2] == ("landscape", "error") and unknown[2].startswith("arga is not a built landscape")
    assert _messages(built=built, year=2016) == [
        ("year", "error", "Year 2016 is before the LiDAR year 2017 of n001_2017: the update model only moves a map "
                          "forward")]
    assert _messages(built=built, landscape="lousa") == [
        ("year", "warning", "2024 is the LiDAR year of lousa: its LiDAR map is the better map of that year.")]
    assert _messages(extrapolation=False) == [("extrapolation", "error", tools.EXTRAPOLATION_REQUIRED)]
    assert _messages(extrapolation=None) == [("extrapolation", "error", tools.EXTRAPOLATION_REQUIRED)]
    assert _messages(model="C:/models/update.pkl") == [
        ("model", "error", "The update model must be a .joblib file, which the command line writes (sfe map "
                           "train-update).")]
    assert _messages(landscape="-x")[0][:2] == ("landscape", "error")
    for output in ("C:/work/maps.gdb/update", "C:/work/update.img", "C:/" + "x" * 240 + ".tif"):
        assert ("output", "error") in {(n, level) for n, level, _ in _messages(output=output)}, output
    existing = tmp_path / "n001 2024.tif"
    existing.write_bytes(b"")
    assert _messages(output=str(existing)) == [("output", "error", tools.OUTPUT_EXISTS)]
    assert _messages(output=str(existing), overwrite=True) == []


def test_the_update_dialog_lists_the_built_landscapes_and_the_years(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    (lists / "years.json").write_text(json.dumps({"items": [2019, 2020, 2021]}), encoding="utf-8")
    (lists / "landscapes.json").write_text(json.dumps({"items": [
        {"name": "n001_2017", "year": 2017, "built": True, "test_only": True},
        {"name": "planned", "year": 2024, "built": False},
        {"name": "arga", "year": 2024, "built": True, "test_only": False},
    ]}), encoding="utf-8")
    defaults, lists_ = tools.dialog_values("3.6", {"workspace": str(workspace)})
    assert defaults == {"year": 2021} and lists_ == {"year": (2019, 2020, 2021), "landscape": ("n001_2017", "arga")}
    assert tools.dialog_facts("3.6", str(workspace)) == {"built": {"n001_2017": 2017, "arga": 2024}}
    assert tools.LISTS_USED["3.6"] == (("landscape", "landscapes", "landscape"), ("year", "years", "year"))
    assert tools.dialog_values("3.6", {}) == ({}, {}) and tools.dialog_facts("3.6", None) == {"built": {}}


def test_the_update_tool_command_line_runs_end_to_end_and_3_4_takes_its_map(tmp_path: Path) -> None:
    """T1 row: 3.6's argument list runs through the command line on a workspace laid out as 1.4 lays it out."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("matplotlib")
    from shapely.geometry import box

    workspace = tmp_path / "ws"
    paths = flown_twice_workspace(workspace)
    assert Path(paths["registry"]) == workspace / tools.REGISTRY_FILE
    assert Path(paths["data_root"]) == workspace / tools.LANDSCAPES_FOLDER
    model = tmp_path / "models" / "update.joblib"
    trained = CliRunner().invoke(app, ["map", "train-update", "--output", str(model), "--pair-suffix", "_2017",
                                       "--registry", str(paths["registry"]), "--data-root", str(paths["data_root"]),
                                       "--model", "ridge", "--test", "unseen"])
    assert trained.exit_code == 0, trained.output
    output = tmp_path / "maps" / "solo 2024.tif"
    values = {"workspace": str(workspace), "landscape": "solo", "model": str(model), "year": MAP_YEAR,
              "output": str(output), "extrapolation": True}
    assert tools.check("3.6", {**values, "built": {"solo": 2017}}) == []
    for argv in tools.calls("3.6", values):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    made = json.loads(Path(tools.run_folder(str(output)), "update.json").read_text(encoding="utf-8"))
    assert {"map", "sidecar"} == set(made["outputs"]) and len(made["limits"]) == 3
    assert made["test"]["kind"] == "update" and len(made["summary"]) <= 6
    # 3.4 takes the updated map: its record has the bands, the landscape names the hazard layer
    assert tools.structure_area(str(output)) == ("solo", MAP_YEAR)
    forest = tmp_path / "stands.gpkg"
    gpd.GeoDataFrame({"kind": ["P"]}, geometry=[box(600_000, 4_717_600, 602_400, 4_720_000)],
                     crs="EPSG:25830").to_file(forest, layer="stands", driver="GPKG", engine="pyogrio")
    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\n", encoding="utf-8")
    hazard = tmp_path / "maps" / "solo hazard.tif"
    second = {"structure": str(output), "forest": str(forest), "forest_layer": "stands", "forest_field": "kind",
              "table": str(table), "output": str(hazard), "cover_cut": 0.5, "height_cut": 8.0, "sheet": False}
    assert [text for _n, level, text in tools.check("3.4", second) if level == "error"] == []
    for argv in tools.calls("3.4", second):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    record = json.loads((Path(tools.run_folder(str(hazard))) / "hazard.json").read_text(encoding="utf-8"))
    assert record["limits"][-1] == made["limits"][-1]  # the update line, carried to the hazard map
    # 3.5's title names the landscape, as 3.4's does (validation closing: it read "Structural fire hazard, 2024")
    assert tools.sheet_title(str(hazard)) == tools.hazard_title("solo", MAP_YEAR) == "Structural fire hazard, solo, 2024"
    assert tools.derived_values("3.5", {"raster": str(hazard)}, {}, None)["title"] == tools.sheet_title(str(hazard))
    sidecar = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    Path(sidecar["structure_sidecar"]).unlink()  # the structure's record gone: no name, no error
    assert tools.sheet_title(str(hazard)) == "Structural fire hazard, 2024"


def test_the_update_tool_adds_the_cover_and_height_of_its_map(pyt, tmp_path: Path, monkeypatch) -> None:
    module, _layers, _counted = pyt
    added: list = []
    shown: list = []
    for name, stand_in in (
        ("add_structure_layers", lambda raster, prefix, visible=False: added.append((raster, prefix, visible))),
        ("add_type_layer", lambda raster, name: added.append(("types", raster, name))),
        ("release_outputs", lambda *paths: None),
        ("watch_cancel", lambda: (lambda: False)),
        ("end_progress", lambda: None),
        ("messages", shown.extend),
        ("message", lambda kind, text: shown.append((kind, text))),
        ("Progressor", lambda: (lambda event: None)),
    ):
        monkeypatch.setattr(module.edge, name, stand_in)
    script = tmp_path / "package.py"
    script.write_text(STAND_IN.replace("FAILS", "none"), encoding="utf-8")
    monkeypatch.setattr(module.runner, "command_line", lambda python, argv, **_: [sys.executable, str(script)])
    workspace = tmp_path / "ws"
    monkeypatch.setattr(module.runner, "load_settings", lambda: type(
        "Settings", (), {"python": sys.executable, "workspace": str(workspace), "threads": 1})())
    spec = tools.TOOLS["3.6"]
    output = tmp_path / "solo 2024.tif"
    values = {"landscape": "solo", "model": str(tmp_path / "u.joblib"), "year": 2024, "output": str(output),
              "extrapolation": True}
    module._update_map(spec, [_Parameter(p.name, values.get(p.name)) for p in spec.parameters])
    assert added == [(str(output), "solo 2024", True)]  # cover and height, shown; no type layer
    request = json.loads((Path(tools.run_folder(str(output))) / "request.json").read_text(encoding="utf-8"))
    assert request["argv"][0][:3] == ["map", "update", "solo"] and ("message", "Done") in shown
    assert f"--registry={workspace / tools.REGISTRY_FILE}" in request["argv"][0]
    added.clear()
    values["extrapolation"] = False  # a script that skips the dialog: refused before anything runs
    with pytest.raises(module.tools.ToolError, match="^Tick this box"):  # the class of the .pyt's own import
        module._update_map(spec, [_Parameter(p.name, values.get(p.name)) for p in spec.parameters])
    assert added == []
