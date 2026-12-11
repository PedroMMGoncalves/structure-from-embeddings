"""Toolbox tools 1.2 Propose LiDAR Landscapes and 1.4 Build LiDAR Landscapes, without ArcGIS (T1)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .toolbox_helpers import load_helper

ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "shells" / "arcgis"


def _load(name: str):
    return load_helper(name, f"{name}_landscape_tools")


tools = _load("sfe_tools")
join = os.path.join

PROPOSE = {"aoi": "C:/work/ws/landscapes/lousa_proposed_run/aoi.gpkg", "n": 12, "size_km": 2.0, "seed": 2027,
           "prefix": "Serra da Lousã", "forest": "C:/data/cos 2025.gpkg", "forest_layer": "cos2025v1",
           "forest_field": "cos25v1_n4_c", "table": "C:/data/own table.csv", "min_forest": 0.5,
           "output": "C:/work/ws/landscapes/lousa_proposed.gpkg"}
BUILD = {"workspace": "C:/work/ws", "aoi": "C:/work/ws/landscapes/_run/aoi.gpkg", "name_field": "name",
         "provider": "auto", "survey": "latest", "keep_point_clouds": False, "allow_above_budget": False}


def test_the_landscape_count_of_the_dialog_lies_within_the_command_s_and_its_help_states_both() -> None:
    import typer.main

    from structure_from_embeddings.data.propose import COUNT
    from structure_from_embeddings.maps.test import MIN_LANDSCAPES

    command = typer.main.get_command(app).commands["data"].commands["propose"]
    shown = next(param.help for param in command.params if "--n" in param.opts)
    low, high = tools.LANDSCAPE_COUNT
    assert f"{COUNT[0]} to {COUNT[1]}" in shown and f"asks for {low} or more" in shown
    assert COUNT[0] <= low == MIN_LANDSCAPES and high == COUNT[1]


def test_the_propose_tool_runs_data_propose() -> None:
    (propose,) = tools.calls("1.2", PROPOSE)
    run = "C:/work/ws/landscapes/lousa_proposed_run"
    assert propose == ["data", "propose", "--aoi=" + PROPOSE["aoi"], "--n=12", "--size-km=2.0", "--seed=2027",
                       "--prefix=Serra da Lousã", "--forest=C:/data/cos 2025.gpkg", "--forest-layer=cos2025v1",
                       "--forest-field=cos25v1_n4_c", "--forest-table=C:/data/own table.csv", "--min-forest=0.5",
                       "--output=" + PROPOSE["output"], "--json-out=" + join(run, "propose.json")]
    (plain,) = tools.calls("1.2", {**PROPOSE, "forest": None, "forest_layer": None, "forest_field": None,
                                   "table": None, "size_km": 0.4, "prefix": None})
    assert "--size-km=0.4" in plain and not any(p.startswith("--forest") or p.startswith("--min") for p in plain)
    assert not any(p.startswith("--prefix") for p in plain)
    assert tools.tool_run_folder("1.2", PROPOSE) == run
    with pytest.raises(tools.ToolError, match="together"):
        tools.calls("1.2", {**PROPOSE, "table": None})


def test_the_build_tool_adds_builds_and_lists() -> None:
    add, build, listed = tools.calls("1.4", BUILD)
    run = join("C:/work/ws", "landscapes", "_run")
    registry, root = join("C:/work/ws", "landscapes.yaml"), join("C:/work/ws", "landscapes")
    assert tools.tool_run_folder("1.4", BUILD) == run
    assert add == ["data", "add", "--aoi=" + BUILD["aoi"], "--name-field=name", "--provider=auto", "--survey=latest",
                   "--registry=" + registry, "--json-out=" + join(run, "add.json")]
    assert build == ["data", "build", "--registry=" + registry, "--data-root=" + root,
                     "--names-from=" + join(run, "add.json"), "--max-download-gb=20.0", "--no-keep-point-clouds",
                     "--cell-sizes=40", "--json-out=" + join(run, "build.json")]  # the maps are of 40 m cells
    assert listed == ["data", "landscapes", "--registry=" + registry, "--data-root=" + root,
                      "--json-out=" + join("C:/work/ws", "cache", "lists", "landscapes.json")]
    _add, kept, _listed = tools.calls("1.4", {**BUILD, "keep_point_clouds": True, "allow_above_budget": True,
                                              "provider": "pt-dgt", "survey": "national"})
    assert "--keep-point-clouds" in kept and "--allow-above-budget" in kept
    assert "--provider=pt-dgt" in _add and "--survey=national" in _add


def test_the_dialogs_check_their_values(tmp_path: Path) -> None:
    def errors(key: str, values: dict) -> dict[str, str]:
        return {name: text for name, level, text in tools.check(key, values) if level == "error"}

    good = {"study_area": "x", "study_area_crs": True, "study_area_features": 1, "n": 12, "size_km": 2.0,
            "min_forest": 0.5, "seed": 2027, "output": str(tmp_path / "p.gpkg")}
    assert errors("1.2", good) == {}
    assert "n" in errors("1.2", {**good, "n": 2})
    assert "multiple of 0.04" in errors("1.2", {**good, "size_km": 0.5})["size_km"]
    assert "between 0.4 and 5" in errors("1.2", {**good, "size_km": 6.0})["size_km"]
    assert "together" in errors("1.2", {**good, "forest": "f"})["forest_field"]
    assert "min_forest" in errors("1.2", {**good, "min_forest": 1.5})
    assert "must end with .gpkg" in errors("1.2", {**good, "output": str(tmp_path / "p.shp")})["output"]
    assert tools.enabled("1.2", {"forest": None}) == {"min_forest": False}
    assert tools.enabled("1.2", {"forest": "f"}) == {"min_forest": True}
    build = {"landscapes": "x", "landscapes_crs": True, "landscapes_features": 3, "provider": "auto", "survey": "latest",
             "providers": ["pt-dgt", "es-navarra"], "surveys": {"pt-dgt": ["national"], "es-navarra": ["2017", "2024"]}}
    assert errors("1.4", build) == {}
    assert "at most 200" in errors("1.4", {**build, "landscapes_features": 201})["landscapes"]
    assert "no feature in use" in errors("1.4", {**build, "landscapes_features": 0})["landscapes"]
    assert "No provider xx" in errors("1.4", {**build, "provider": "xx"})["provider"]
    assert "its surveys: 2017, 2024" in errors("1.4", {**build, "provider": "es-navarra", "survey": "2009"})["survey"]
    assert errors("1.4", {**build, "provider": "es-navarra", "survey": "2017"}) == {}


def test_the_dialogs_read_providers_and_the_keep_setting(tmp_path: Path) -> None:
    lists = tmp_path / "cache" / "lists"
    lists.mkdir(parents=True)
    items = [{"id": "local-mine", "surveys": [{"id": "local"}]},
             {"id": "es-navarra", "surveys": [{"id": "2017"}, {"id": "2024"}]}]
    (lists / "providers.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    defaults, listed = tools.dialog_values("1.4", {"workspace": str(tmp_path), "keep_point_clouds": True})
    assert listed["provider"] == ("auto", "local-mine", "es-navarra")
    assert listed["survey"] == ("latest", "2017", "2024", "local") and defaults == {"keep_point_clouds": True}
    facts = tools.dialog_facts("1.4", str(tmp_path))
    assert facts["surveys"] == {"local-mine": ["local"], "es-navarra": ["2017", "2024"]}
    # the survey list follows the provider (Phase C, C5): every survey offered is one the check accepts
    assert tools.value_lists("1.4", {"provider": "es-navarra"}, str(tmp_path)) == {"survey": ("latest", "2017", "2024")}
    assert tools.value_lists("1.4", {"provider": "auto"}, str(tmp_path)) == {"survey": listed["survey"]}
    assert tools.value_lists("1.4", {}, None) == {} and tools.value_lists("3.3", {}, str(tmp_path)) == {}
    assert tools.derived_values("1.2", {}, {"study_area": "Lousa"}, "C:/ws") == {
        "output": join("C:/ws", "proposals", "Lousa_proposed.gpkg")}  # editable inputs, not the store (D9)
    assert tools.derived_values("1.4", {}, {"landscapes": "squares"}, "C:/ws") == {"name_field": "name"}


def test_both_tools_run_end_to_end_on_local_point_clouds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T1: the argument lists of 1.2 and 1.4 run through the command line, offline, on a local folder."""
    pytest.importorskip("laspy")
    gpd = pytest.importorskip("geopandas")
    import numpy as np
    import pandas as pd
    from shapely.geometry import box

    from .lidar.scene import write_scene

    def embedding_table(rows, cols, **kwargs):
        return pd.DataFrame({"ae_00": np.asarray(rows) * 1.0, "te_000": np.asarray(cols) * 1.0})

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    workspace = tmp_path / "my workspace"
    assert CliRunner().invoke(app, ["config", "set", "--workspace", str(workspace)]).exit_code == 0
    folder = tmp_path / "clouds"
    write_scene(folder, margin=300.0)  # 1120 m of tiles around the 520 m landscape
    added = CliRunner().invoke(app, ["data", "providers", "add-local", "scene", "--folder", str(folder)])
    assert added.exit_code == 0, added.output
    proposed = tools.default_proposal(str(workspace), "Lousã teste")
    aoi = Path(tools.run_folder(proposed)) / "aoi.gpkg"  # as sfe_edge.export_features writes it
    aoi.parent.mkdir(parents=True)
    gpd.GeoDataFrame({"n": [1]}, geometry=[box(500.0, 5380.0, 1620.0, 6500.0)], crs="EPSG:3763").to_file(
        aoi, layer=tools.area_layer("Lousã teste"), engine="pyogrio")
    propose = {"aoi": str(aoi), "n": 3, "size_km": 0.52, "seed": 1, "prefix": "Lousã teste", "forest": None,
               "forest_layer": None, "forest_field": None, "table": None, "min_forest": 0.5, "output": proposed}
    for argv in tools.calls("1.2", propose):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    squares = gpd.read_file(proposed, layer="landscapes")
    assert len(squares) >= 1 and set(squares["provider"]) == {"local-scene"}
    # named after the user's study area, not after the export, so that a second area's names differ
    assert all(name.startswith("lous_teste_") for name in squares["name"]), list(squares["name"])
    run = Path(tools.tool_run_folder("1.4", {"workspace": str(workspace)}))
    run.mkdir(parents=True)
    exported = run / "aoi.gpkg"
    squares.iloc[:1].to_file(exported, layer="aoi", engine="pyogrio")
    build = {**BUILD, "workspace": str(workspace), "aoi": str(exported)}
    for argv in tools.calls("1.4", build):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    name = squares["name"].iloc[0]
    assert (workspace / "landscapes" / name / "table_40m.csv").is_file()
    status = gpd.read_file(workspace / "landscapes" / tools.STATUS_FILE, layer="landscapes")
    assert list(status["name"]) == [name] and list(status["status"]) == ["built"]
    listed = json.loads((workspace / "cache" / "lists" / "landscapes.json").read_text(encoding="utf-8"))
    assert [item["name"] for item in listed["items"]] == [name] and listed["items"][0]["built"] is True
    # 1.2 again: its squares keep 1 km from the built landscape, which leaves no room in this small area, where
    # it proposed squares over it before (toolbox trial)
    again = {**propose, "output": tools.default_proposal(str(workspace), "Lousã teste"), "workspace": str(workspace)}
    for argv in tools.calls("1.2", again):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 3, (argv, result.output)
        assert "at least 1000 m from the workspace's landscapes" in result.output


@pytest.fixture
def pyt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The ``.pyt`` loaded with a stand-in for arcpy."""
    fake = types.ModuleType("arcpy")
    fake.env = types.SimpleNamespace(overwriteOutput=False)
    fake.ExecuteError = type("ExecuteError", (Exception,), {})
    fake.Describe = lambda value: (_ for _ in ()).throw(OSError(f"{value} cannot be read here"))
    fake.management = types.SimpleNamespace(GetCount=lambda value: ["1"])
    monkeypatch.setitem(sys.modules, "arcpy", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SFE_PYTHON", sys.executable)
    monkeypatch.setenv("SFE_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    loader = importlib.machinery.SourceFileLoader("sfe_v1_toolbox_landscapes",
                                                  str(SHELL / "structure-from-embeddings.pyt"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    yield module
    sys.modules.pop("sfe_edge", None)


def test_every_title_shows_the_study_area_as_the_user_wrote_it(pyt, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """3.3 titled its sheet "Serra da Lousã" from the dialog while 3.4 and 3.5 showed "Serra_da_Lousã", the table
    name of the export that the records held. The export records the user's spelling as the layer's identifier,
    the package records it as the area's name, and every title and layer name of the toolbox reads it."""
    from structure_from_embeddings.geo.area import read_area

    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely")

    def export(value, path, layer=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame({"id": [1]}, geometry=[shapely.box(0, 0, 400, 400)], crs="EPSG:3763").to_file(
            path, layer=layer, driver="GPKG", engine="pyogrio")
        return path, 1, 1

    monkeypatch.setattr(pyt.edge, "export_features", export)
    monkeypatch.setattr(pyt.edge, "layer_name", lambda value: "Serra da Lousã")
    aoi = pyt._export_area("area", str(tmp_path / "run"))
    area = read_area(aoi)
    assert (area.layer, area.name) == ("Serra_da_Lousã", "Serra da Lousã")
    raster = tmp_path / "lousa_2024_structure.tif"
    raster.with_suffix(".json").write_text(json.dumps({"area": {"layer": area.layer, "name": area.name},
                                                       "year": 2024}), encoding="utf-8")
    assert tools.sheet_title(str(raster)) == "Vegetation structure types, Serra da Lousã, 2024"
    assert tools.structure_area(str(raster)) == ("Serra da Lousã", 2024)
    assert tools.hazard_title(*tools.structure_area(str(raster))) == tools.hazard_title("Serra da Lousã", 2024)
    assert not tools.name_area(str(tmp_path / "absent.gpkg"), "x", "y") and not (tmp_path / "absent.gpkg").exists()
    assert not tools.name_area(aoi, "Serra_da_Lousã", "Serra_da_Lousã")  # nothing to record


def test_the_build_dialog_offers_the_surveys_of_the_chosen_provider(pyt, tmp_path: Path) -> None:  # Phase C, C5
    """The survey list of 1.4 merged every provider's surveys, and the check then refused most of them; choosing a
    provider now narrows the list, and a survey of another provider goes back to latest."""
    from .test_arcgis_toolbox import _Parameter

    lists = tmp_path / "ws" / "cache" / "lists"
    lists.mkdir(parents=True)
    items = [{"id": "pt-dgt", "surveys": [{"id": "national"}]}, {"id": "es-navarra", "surveys": [{"id": "2017"}]}]
    (lists / "providers.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    spec = tools.TOOLS["1.4"]
    values = {"landscapes": None, "name_field": None, "provider": "es-navarra", "survey": "national",
              "keep_point_clouds": False, "allow_above_budget": False}
    parameters = [_Parameter(p.name, values.get(p.name)) for p in spec.parameters]
    for parameter in parameters:
        parameter.filter = types.SimpleNamespace(list=[])
    survey = next(p for p in parameters if p.name == "survey")
    pyt._update(spec, parameters)
    assert survey.filter.list == ["latest", "2017"] and survey.value == "latest"
    survey.value = survey.valueAsText = "2017"
    pyt._update(spec, parameters)
    assert survey.value == "2017"  # a survey of the chosen provider is kept


def test_the_propose_tool_names_the_landscapes_after_the_study_area(pyt, tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """1.2 exports the study area as aoi.gpkg into a layer named after the user's (B11 observation: the layer was
    "aoi", which every product, summary and sheet then named) and passes the layer's own name as --prefix."""
    from .test_arcgis_toolbox import _Parameter

    ran: list[list[list[str]]] = []
    exported: list[tuple[str, str, str | None]] = []
    for name, stand_in in (("export_features", lambda value, path, layer=None: exported.append((value, path, layer))
                            or (path, 1, 1)),
                           ("layer_name", lambda value: "Serra da Lousã"),
                           ("add_vector_layers", lambda gpkg, layers: [])):
        monkeypatch.setattr(pyt.edge, name, stand_in)
    monkeypatch.setattr(pyt, "_run", lambda spec, values, calls, python, threads: ran.append(calls))
    spec = tools.TOOLS["1.2"]
    output = str(tmp_path / "ws" / "landscapes" / "area_proposed.gpkg")
    values = {"study_area": "area", "n": 3, "size_km": 1.0, "forest": None, "forest_field": None, "table": None,
              "min_forest": 0.5, "output": output, "seed": 2027}
    pyt._propose_landscapes(spec, [_Parameter(p.name, values.get(p.name)) for p in spec.parameters])
    ((propose,),) = ran
    assert "--prefix=Serra da Lousã" in propose
    assert "--aoi=" + join(tools.run_folder(output), "aoi.gpkg") in propose
    assert exported == [("area", join(tools.run_folder(output), "aoi.gpkg"), "Serra_da_Lousã")]
    # the layer name as arcpy.ValidateTableName gives it, which ExportFeatures needs (checked in ArcGIS Pro 3.x)
    assert [tools.area_layer(name) for name in ("Serra da Lousã 2024", "lousã-norte", "2024 área", " ", None)] == [
        "Serra_da_Lousã_2024", "lousã_norte", "T2024_área", "aoi", "aoi"]


def test_the_toolbox_has_both_tools_and_saves_the_keep_setting(pyt, tmp_path: Path) -> None:
    assert {"1.2", "1.4"} <= set(pyt.EXECUTE)
    assert pyt.ProposeLidarLandscapes().label == "1.2 Propose LiDAR Landscapes"
    assert pyt.BuildLidarLandscapes().category == "1 Study area and LiDAR"
    saved = pyt.runner.save_settings(sys.executable, str(tmp_path / "ws"), 1, "auto", keep_point_clouds=True)
    assert json.loads(saved.read_text(encoding="utf-8"))["keep_point_clouds"] is True
    assert pyt.runner.saved_settings()["keep_point_clouds"] is True
