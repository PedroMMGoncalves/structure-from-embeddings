"""The version 1 toolbox, tested without ArcGIS: registry, command lines, runner and arcpy edge (T1-T3, T21)."""

from __future__ import annotations

import ast
import importlib.machinery
import importlib.util
import json
import locale
import os
import re
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .cli.helpers import plain
from .toolbox_helpers import helper_files, load_helper

ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "shells" / "arcgis"
TOOLBOX = SHELL / "structure-from-embeddings.pyt"
STDLIB_ONLY = (*(path.relative_to(SHELL).as_posix() for path in helper_files("sfe_tools")), "sfe_runner.py")
ARCPY_FILES = ("structure-from-embeddings.pyt", "sfe_edge.py")
# every arcpy name the edge may use (T2): parameters, messages, geometry export and layers
ARCPY_ALLOWED = {
    "arcpy.AddError", "arcpy.AddMessage", "arcpy.AddWarning", "arcpy.Describe", "arcpy.ExecuteError",
    "arcpy.Parameter", "arcpy.SpatialReference", "arcpy.env.overwriteOutput",
    "arcpy.ResetProgressor", "arcpy.SetProgressor", "arcpy.SetProgressorLabel", "arcpy.SetProgressorPosition",
    "arcpy.env.autoCancelling", "arcpy.env.isCancelled",
    "arcpy.conversion.ExportFeatures", "arcpy.management.BuildRasterAttributeTable",
    "arcpy.management.CreateSQLiteDatabase", "arcpy.management.Delete", "arcpy.management.GetCount",
    "arcpy.mp.ArcGISProject",
}


tools = load_helper("sfe_tools")
runner = load_helper("sfe_runner")

SAMPLE = {
    "aoi": "C:/work/lousa_run/aoi.gpkg", "year": 2024, "model": "C:/models/trees.joblib",
    "forest": "C:/data/cos2025v1.gpkg", "forest_layer": "cos2025v1", "forest_field": "cos25v1_n4_c",
    "table": "C:/data/own table.csv", "output": "C:/work/lousa.tif", "cover_cut": 0.5, "height_cut": 8.0,
    "grid_epsg": 3763, "sheet": True, "title": "Structural fire hazard, Lousã teste, 2024",
}
SETTINGS = {"workspace": "C:/work/sfe workspace", "threads": 1, "device": "auto", "disk_reserve": 20.0,
            "keep_point_clouds": False, "test_connections": True}
PLAN = {"aoi": "C:/work/plans/lousa_plan_run/aoi.gpkg", "years": [2023, 2024],
        "output": "C:/work/plans/lousa_plan.gpkg", "grid_epsg": 25829}
LOCAL = {"workspace": "C:/work/sfe workspace", "name": "my-clouds", "folder": "D:/LiDAR/my clouds", "recursive": True,
         "crs_epsg": 25830, "year": 2023, "ground": "2", "exclude": "7, 12,18"}
ACCOUNTS = {"action": "Save and test", "provider": "pt-dgt", "user": "me@example.org",
            "app_folder": "C:/Users/me/AppData/Local/structure-from-embeddings"}
PROPOSE = {"aoi": "C:/work/ws/landscapes/lousa_proposed_run/aoi.gpkg", "n": 12, "size_km": 2.0, "seed": 2027,
           "prefix": "Serra da Lousã", "forest": "C:/data/cos2025v1.gpkg", "forest_layer": "cos2025v1", "forest_field": "cos25v1_n4_c",
           "table": "C:/data/own table.csv", "min_forest": 0.5, "output": "C:/work/ws/landscapes/lousa_proposed.gpkg"}
BUILD = {"workspace": "C:/work/sfe workspace", "aoi": "C:/work/sfe workspace/landscapes/_run/aoi.gpkg",
         "name_field": "name", "provider": "pt-dgt", "survey": "national", "keep_point_clouds": True,
         "allow_above_budget": True}
TRAIN = {"workspace": "C:/work/sfe workspace", "landscapes": "arga;'serra da lousa';geres", "family": "hgb",
         "settings": "max_iter=200; l2=0.5", "typology": "file", "typology_file": "C:/models/old.sfemodel/typology.json",
         "test": True, "forest": "C:/data/cos2025v1.gpkg", "forest_layer": "cos2025v1", "forest_field": "cos25v1_n4_c",
         "table": "C:/data/own table.csv", "output": "C:/work/sfe workspace/models/hgb_20261119.sfemodel"}
RETEST = {"workspace": "C:/work/sfe workspace", "model": "C:/work/sfe workspace/models/hgb_20261119.sfemodel",
          "forest": None, "forest_layer": None, "forest_field": None, "table": None}
TABLE = {"forest": "C:/data/cos2025v1.gpkg", "forest_layer": "cos2025v1", "forest_field": "cos25v1_n4_c",
         "aoi": "C:/work/sfe workspace/mappings/cos_run/aoi.gpkg",
         "output": "C:/work/sfe workspace/mappings/cos2025v1_cos25v1_n4_c.csv"}
SHEET = {"raster": "C:/work/lousa.tif", "title": "Structural fire hazard, Lousã, 2024", "output": "C:/work/lousa sheet.pdf"}
STRUCTURE = {"aoi": "C:/work/lousa_structure_run/aoi.gpkg", "year": 2024, "model": "C:/models/hgb_20261119.sfemodel",
             "output": "C:/work/lousa_structure.tif", "grid_epsg": 3763}
FROM_STRUCTURE = {"structure": "C:/work/lousa_structure.tif", "forest": "C:/data/cos2025v1.gpkg",
                  "forest_layer": "cos2025v1", "forest_field": "cos25v1_n4_c", "table": "C:/data/own table.csv",
                  "output": "C:/work/lousa hazard.tif", "cover_cut": 0.5, "height_cut": 8.0, "sheet": True,
                  "title": "Structural fire hazard, lousa, 2024"}
UPDATE = {"workspace": "C:/work/sfe workspace", "landscape": "n001_2017", "model": "C:/models/navarra update.joblib",
          "year": 2024, "output": "C:/work/maps/n001 2024.tif", "extrapolation": True}
# plain values of each tool, as its execute passes them to calls()
SAMPLES = {"0.1": SETTINGS, "0.2": ACCOUNTS, "1.1": PLAN, "1.2": PROPOSE, "1.3": LOCAL, "1.4": BUILD, "2.1": TRAIN,
           "2.2": RETEST, "3.1": STRUCTURE, "3.2": TABLE, "3.3": SAMPLE, "3.4": FROM_STRUCTURE, "3.5": SHEET,
           "3.6": UPDATE}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def test_the_registry_and_the_runner_use_only_the_standard_library() -> None:
    for name in STDLIB_ONLY:
        assert _imports(SHELL / name) <= set(sys.stdlib_module_names), name


def _arcpy_names(path: Path) -> set[str]:
    """Every dotted name that starts at arcpy (``arcpy.management.GetCount``), longest form."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain: ast.expr = node
            while isinstance(chain, ast.Attribute):
                chain = chain.value
            dotted = ast.unparse(node)
            if isinstance(chain, ast.Name) and dotted.startswith("arcpy."):
                names.add(dotted)
    return {name for name in names if not any(other.startswith(name + ".") for other in names)}


def test_arcpy_only_at_the_edge_with_allowed_names_and_no_package_import() -> None:  # T2
    new_files = [*STDLIB_ONLY, *ARCPY_FILES]
    for name in new_files:
        imported = _imports(SHELL / name)
        assert "structure_from_embeddings" not in imported, name
        assert ("arcpy" in imported) == (name in ARCPY_FILES), name
    used = set().union(*(_arcpy_names(SHELL / name) for name in ARCPY_FILES))
    assert used <= ARCPY_ALLOWED, used - ARCPY_ALLOWED
    for path in (ROOT / "src" / "structure_from_embeddings").rglob("*.py"):
        assert "arcpy" not in _imports(path), path


def test_the_toolbox_makes_one_class_per_registry_tool() -> None:
    tree = ast.parse(TOOLBOX.read_text(encoding="utf-8"))
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"_tool_class", "_parameter", "_validate", "_layer_facts", "_run", "_settings_and_check",
            "_hazard_map", "_plan_study_area", "_add_local_point_clouds", "_update", "_accounts",
            "_propose_landscapes", "_build_landscapes", "_model_tool", "_forest_table", "_map_sheet",
            "_structure_map", "_hazard_from_structure", "_update_map"} <= functions
    source = TOOLBOX.read_text(encoding="utf-8")
    assert "for _spec in tools.TOOLS.values():" in source and "tools.calls(spec.key, values)" in source
    # the fourteen tools of SPEC_v1 4.3
    assert set(tools.TOOLS) == {"0.1", "0.2", "1.1", "1.2", "1.3", "1.4", "2.1", "2.2", "3.1", "3.2", "3.3", "3.4",
                                "3.5", "3.6"}
    assert list(tools.TOOLS)[8:] == ["3.1", "3.2", "3.3", "3.4", "3.5", "3.6"]  # in the order of the toolset


def test_every_tool_has_one_check_one_command_line_builder_and_the_toolset_of_its_number() -> None:
    assert list(tools.CHECKS) == list(tools.CALLS) == list(tools.TOOLS)
    for key, tool in tools.TOOLS.items():
        assert tool.toolset == tools.TOOLSETS[int(key.split(".")[0])], key
    assert tools.check("9.9", {}) == []
    with pytest.raises(tools.ToolError, match="no tool 9.9"):
        tools.calls("9.9", {})


def test_labels_fit_and_the_parameter_order_is_kept() -> None:  # T1
    for tool in tools.TOOLS.values():
        assert len(tool.label) <= 60 and tool.toolset in tools.TOOLSETS
        assert all(len(p.label) <= 60 for p in tool.parameters), tool.key
        assert len({p.name for p in tool.parameters}) == len(tool.parameters)
    assert [p.name for p in tools.TOOLS["3.3"].parameters] == [
        "study_area", "year", "model", "forest", "forest_field", "table", "output", "sheet", "burned", "burned_field",
        "dem", "cover_cut", "height_cut", "grid_crs",
    ]
    assert [p.name for p in tools.TOOLS["3.1"].parameters] == ["study_area", "year", "model", "output", "forest",
                                                               "forest_field", "table", "burned", "burned_field",
                                                               "dem", "grid_crs"]
    assert [p.name for p in tools.TOOLS["2.2"].parameters] == ["model", "forest", "forest_field", "table", "burned",
                                                               "burned_field", "dem"]
    assert [p.name for p in tools.TOOLS["3.4"].parameters] == [
        "structure", "forest", "forest_field", "table", "output", "sheet", "cover_cut", "height_cut",
    ]
    for key in ("3.1", "3.4"):  # as 3.3 (SPEC_v1 4.4), but for the output of the structure map
        for param in tools.TOOLS[key].parameters:
            own = {("3.1", "output"), ("3.1", "forest"), ("3.1", "forest_field"), ("3.1", "table")}
            if param.name in {p.name for p in tools.TOOLS["3.3"].parameters} and (key, param.name) not in own:
                assert param == tools.TOOLS["3.3"].parameter(param.name), (key, param.name)
    for name in ("forest", "forest_field", "table"):  # 3.1: only for a model with forest-type inputs
        assert not tools.TOOLS["3.1"].parameter(name).required
        assert tools.TOOLS["3.1"].parameter(name).category == tools.CONTEXT
    assert tools.TOOLS["3.1"].parameter("output").label == "Output structure raster"
    assert tools.TOOLS["3.4"].parameter("structure").datatype == "DERasterDataset"
    assert tools.TOOLS["3.4"].description.endswith(tools.HAZARD_HELP)
    assert [p.name for p in tools.TOOLS["3.2"].parameters] == ["forest", "forest_field", "study_area", "output"]
    assert [p.name for p in tools.TOOLS["3.5"].parameters] == ["raster", "title", "output"]
    assert [p.name for p in tools.TOOLS["3.6"].parameters] == ["landscape", "model", "year", "output", "extrapolation"]
    update = tools.TOOLS["3.6"]
    assert update.label == "3.6 Update an Old LiDAR Map (Advanced)" and update.toolset == "3 Maps"
    assert update.parameter("model").file_types == ("joblib",) and update.parameter("year").default == tools.YEARS[-1]
    assert update.parameter("extrapolation").label == "I understand this is an extrapolation"
    assert update.parameter("extrapolation").default is False
    assert update.parameter("output") == tools.TOOLS["3.1"].parameter("output").__class__(
        "output", "Output structure raster", "DEFile", required=False, direction="Output", file_types=("tif",))
    # a raster output is a file: Pro adds every raster dataset output to the map itself, a raw copy beside the
    # tool's styled layers (toolbox trial)
    assert {(key, p.name) for key, tool in tools.TOOLS.items() for p in tool.parameters
            if p.direction == "Output" and p.file_types == ("tif",)} == {
        ("3.1", "output"), ("3.3", "output"), ("3.4", "output"), ("3.6", "output")}
    assert not [p for tool in tools.TOOLS.values() for p in tool.parameters
                if p.direction == "Output" and p.datatype == "DERasterDataset"]
    assert [p.name for p in tools.TOOLS["0.1"].parameters] == [
        "python", "workspace", "threads", "device", "disk_reserve", "keep_point_clouds", "test_connections",
    ]
    assert [p.name for p in tools.TOOLS["1.1"].parameters] == ["study_area", "years", "output", "grid_crs"]
    assert [p.name for p in tools.TOOLS["1.2"].parameters] == [
        "study_area", "n", "size_km", "output", "forest", "forest_field", "table", "min_forest", "seed",
    ]
    assert [p.name for p in tools.TOOLS["1.4"].parameters] == [
        "landscapes", "name_field", "provider", "survey", "keep_point_clouds", "allow_above_budget",
    ]
    assert [p.name for p in tools.TOOLS["1.3"].parameters] == [
        "folder", "name", "recursive", "crs", "year", "ground", "exclude",
    ]
    assert tools.TOOLS["1.1"].parameter("years").multivalue and tools.TOOLS["1.1"].parameter("grid_crs").category
    assert tools.TOOLS["1.3"].parameter("recursive").default is True
    assert (tools.TOOLS["1.3"].parameter("ground").default, tools.TOOLS["1.3"].parameter("exclude").default) == (
        "2", "7,18")
    assert [p.name for p in tools.TOOLS["2.1"].parameters] == [
        "landscapes", "family", "typology", "typology_file", "test", "output", "forest", "forest_field", "table",
        "inputs", "burned", "burned_field", "dem", "settings",
    ]
    train = tools.TOOLS["2.1"]
    assert train.parameter("landscapes").multivalue and train.parameter("family").default == "auto"
    assert train.parameter("typology").values == ("own", "project", "file")
    assert train.parameter("typology_file").enabled_when == ("typology", "file")
    assert train.parameter("output").datatype == "DEFolder" and train.parameter("output").direction == "Output"
    assert {p.name for p in train.parameters if p.category == tools.ADVANCED} == {"settings"}
    assert tools.TOOLS["0.1"].parameter("threads").limits == (1, tools.CORES)
    assert tools.TOOLS["3.3"].parameter("cover_cut").category == tools.ADVANCED
    assert "not the probability of fire" in tools.TOOLS["3.3"].description


def test_one_thing_has_one_label_in_every_dialog_with_its_unit_in_brackets() -> None:  # Phase C, C3
    """The same input reads the same in every tool that asks for it, and a unit or a range is written once way."""
    shared = ("study_area", "year", "model", "forest", "forest_field", "table", "keep_point_clouds", "cover_cut",
              "height_cut", "grid_crs", "sheet")
    for name in shared:
        labels = {tool.parameter(name).label for tool in tools.TOOLS.values() if name in [p.name for p in
                                                                                          tool.parameters]}
        assert len(labels) <= 1 or name == "model", (name, labels)
    labels = [p.label for tool in tools.TOOLS.values() for p in tool.parameters]
    assert not [label for label in labels if ", m" in label or "(hazard test)" in label]
    assert tools.TOOLS["3.2"].parameter("forest_field").label == "Forest field"
    assert tools.TOOLS["1.4"].parameter("keep_point_clouds").label == tools.TOOLS["0.1"].parameter(
        "keep_point_clouds").label == "Keep downloaded point clouds"
    assert tools.TOOLS["1.4"].parameter("allow_above_budget").label == "Allow downloads above 20 GB"
    assert f"{tools.MAX_DOWNLOAD_GB:g} GB" in tools.TOOLS["1.4"].parameter("allow_above_budget").label
    assert tools.TOOLS["3.6"].parameter("output").label == tools.TOOLS["3.1"].parameter("output").label
    assert (tools.TOOLS["1.4"].parameter("landscapes").label, tools.TOOLS["2.1"].parameter("landscapes").label) == (
        "Landscape polygons", "Training landscapes")
    assert [tools.TOOLS["3.3"].parameter(name).label for name in ("cover_cut", "height_cut")] == [
        "Cover threshold (0-1)", "Height threshold (m)"]
    assert tools.TOOLS["1.2"].parameter("min_forest").label == "Minimum forest share (0-1)"
    assert tools.TOOLS["1.3"].parameter("name").label == "Provider name"
    assert tools.TOOLS["3.5"].parameter("raster").label == "Map raster (hazard or structure)"
    # a plural label reads as one: "The landscape polygons have no coordinate system"
    found = tools.check("1.4", {"landscapes_crs": False})
    assert found[0][2].startswith("The landscape polygons have no coordinate system")


def test_every_dialog_asks_in_the_order_it_is_filled_with_its_categories_last() -> None:  # Phase C, C4
    """The parameters a run needs come first, then the named categories, Advanced last; the forest inputs of the
    model tools and 1.2 are a named optional group, 1.3's header values and classes are set apart."""
    for key, tool in tools.TOOLS.items():
        categories = [p.category for p in tool.parameters]
        first = next((i for i, c in enumerate(categories) if c), len(categories))
        assert all(categories[first:]), key  # nothing uncategorised after a category
        if tools.ADVANCED in categories:
            assert categories[categories.index(tools.ADVANCED):] == [tools.ADVANCED] * categories.count(
                tools.ADVANCED), key
    for key, category in (("2.1", tools.FOREST_INPUTS), ("2.2", tools.FOREST_INPUTS)):
        assert [p.category for p in tools.TOOLS[key].parameters if p.name in ("forest", "forest_field", "table")] == [
            category] * 3
    assert [p.name for p in tools.TOOLS["2.1"].parameters if p.category == tools.CONTEXT] == [
        "inputs", "burned", "burned_field", "dem"]
    assert {p.name for p in tools.TOOLS["1.2"].parameters if p.category == tools.FOREST_FILTER} == {
        "forest", "forest_field", "table", "min_forest"}
    local = {p.name: p.category for p in tools.TOOLS["1.3"].parameters}
    assert local == {"folder": None, "name": None, "recursive": None, "crs": tools.INCOMPLETE_HEADERS,
                     "year": tools.INCOMPLETE_HEADERS, "ground": tools.ADVANCED, "exclude": tools.ADVANCED}
    for key in ("1.2", "2.1", "2.2", "3.3", "3.4"):  # the forest inputs are built in one place
        forest = [tools.TOOLS[key].parameter(name) for name in ("forest", "forest_field", "table")]
        assert [(p.label, p.datatype) for p in forest] == [("Forest layer", "GPFeatureLayer"), (
            "Forest field", "Field"), ("Mapping table", "DEFile")], key


def test_every_description_says_what_the_tool_does_needs_and_writes() -> None:  # Phase C, C2
    """One template for the fourteen: what it does, "Needs:" (the tools that make it, by label), "Writes:" (and
    what it adds to the map), then the limits; a command line is named only where no tool makes the input."""
    for key, tool in tools.TOOLS.items():
        text = tool.description
        does, _, rest = text.partition(" Needs: ")
        needs, _, writes = rest.partition(" Writes: ")
        assert does and needs and writes, key
        assert "map" in writes, key  # what the map gets, or that nothing is added
        for other in re.findall(r"(?<![\w.])([0-3]\.[1-6])(?![\w.])", needs):
            assert other in tools.TOOLS and other != key, (key, other)
        assert "sfe " not in text.replace("sfe map train-update", ""), key
        assert "sfe map train-update" not in text or "command line" in text, key
    hazard = tools.TOOLS["3.3"].description
    assert "2.1 Train a Model" in hazard and "3.2 Make Forest-Type Mapping Table" in hazard
    assert hazard.endswith(tools.HAZARD_HELP) and "not the probability of fire" in hazard


def test_the_registry_copies_equal_the_package() -> None:
    from structure_from_embeddings.base.constants import EMBEDDING_YEARS
    from structure_from_embeddings.methods.hazard import (
        COVER_CUT,
        COVER_CUTS,
        HEIGHT_CUT,
        HEIGHT_CUTS,
    )

    assert tuple(EMBEDDING_YEARS) == tools.YEARS
    assert (tools.COVER_CUT, tools.HEIGHT_CUT) == (COVER_CUT, HEIGHT_CUT)
    assert (min(COVER_CUTS), max(COVER_CUTS)) == tools.COVER_TESTED
    assert (min(HEIGHT_CUTS), max(HEIGHT_CUTS)) == tools.HEIGHT_TESTED


def test_the_hazard_tool_runs_map_predict_then_map_hazard() -> None:
    predict, hazard, sheet = tools.calls("3.3", SAMPLE)
    run = tools.run_folder(SAMPLE["output"])
    assert sheet == ["figures", "map-sheet", "--map=C:/work/lousa.tif", "--title=Structural fire hazard, Lousã teste, 2024",
                     "--output=C:/work/lousa_sheet.pdf", "--json-out=" + os.path.join(run, "sheet.json")]  # noqa: PTH118
    assert run == "C:/work/lousa_run"
    assert predict == ["map", "predict", "--aoi=C:/work/lousa_run/aoi.gpkg", "--year=2024",
                       "--model-file=C:/models/trees.joblib", "--output=C:/work/lousa_structure.tif",
                       "--crs=EPSG:3763", "--json-out=" + os.path.join(run, "predict.json")]  # noqa: PTH118 - as the tool writes it
    assert hazard[:4] == ["map", "hazard", "--structure=C:/work/lousa_structure.tif", "--forest=C:/data/cos2025v1.gpkg"]
    assert "--forest-table=C:/data/own table.csv" in hazard  # one argument: spaces need no quoting
    assert "--cover-cut=0.5" in hazard and "--height-cut=8.0" in hazard and "--output=C:/work/lousa.tif" in hazard
    defaults = tools.calls("3.3", {**SAMPLE, "forest_layer": None, "forest_field": None, "table": None,
                                   "grid_epsg": None, "sheet": False})
    assert len(defaults) == 2  # no sheet
    assert not any(part.startswith(("--crs", "--forest-layer", "--forest-field", "--forest-table"))
                   for line in defaults for part in line)


def _command_path(argv: list[str]) -> list[str]:
    """The command names that start an argument list: ``data providers add-local`` before its arguments."""
    import typer.main

    path: list[str] = []
    group = typer.main.get_command(app)
    for part in argv:
        commands = getattr(group, "commands", None)
        if part.startswith("-") or not isinstance(commands, dict) or part not in commands:
            break
        path.append(part)
        group = commands[part]
    return path


def test_every_flag_a_tool_sends_is_in_its_command_help(monkeypatch: pytest.MonkeyPatch) -> None:  # T1
    """The contract: each flag a tool sends is in its command's --help (rich laid out wide enough to show it)."""
    import typer.main
    import typer.rich_utils

    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 240)
    root = plain(CliRunner().invoke(app, ["--help"], terminal_width=200).output)
    prefix = runner.command_line("python.exe", [], run_dir="C:/work/x_run", progress="events", threads=2)
    for flag in {part.split("=", 1)[0] for part in prefix if part.startswith("--")}:
        assert re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", root), flag  # the root options
    assert prefix[3:] == ["--run-dir=C:/work/x_run", "--progress=events", "--threads=2"]
    assert set(SAMPLES) == set(tools.TOOLS)
    for key, tool in tools.TOOLS.items():
        for argv in [*tools.calls(key, SAMPLES[key]), *tools.calls(key, {**SAMPLES[key], "force": True})]:
            assert runner.option_value(argv, "--json-out"), (tool.label, argv[:2])  # the runner reads the result
            command = _command_path(argv)
            assert not isinstance(getattr(_command_at(typer.main.get_command(app), command), "commands", None), dict)
            shown = CliRunner().invoke(app, [*command, "--help"], terminal_width=200)
            assert shown.exit_code == 0, (key, command, shown.output)
            for flag in {part.split("=", 1)[0] for part in argv if part.startswith("--")}:
                assert re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", plain(shown.output)), (tool.label, flag)


def _command_at(group: object, path: list[str]) -> object:
    for name in path:
        group = group.commands[name]  # type: ignore[attr-defined]
    return group


def test_numbers_never_take_the_locale_and_text_numbers_are_refused() -> None:  # T1
    previous = locale.setlocale(locale.LC_NUMERIC)
    for name in ("pt_PT.UTF-8", "de_DE.UTF-8", "Portuguese_Portugal.1252", "German_Germany.1252"):
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
            break
        except locale.Error:
            continue
    try:
        _predict, hazard, _sheet = tools.calls("3.3", {**SAMPLE, "cover_cut": 0.45, "height_cut": 7.5})
        assert "--cover-cut=0.45" in hazard and "--height-cut=7.5" in hazard
        settings = tools.calls("0.1", {**SETTINGS, "disk_reserve": 12.5})[0]
        assert "--disk-reserve-gb=12.5" in settings and "--threads=1" in settings
        assert "--years=2023,2024" in tools.calls("1.1", PLAN)[0]
    finally:
        locale.setlocale(locale.LC_NUMERIC, previous)
    for wrong in ("0,5", True, None):
        with pytest.raises(tools.ToolError, match="must be a number"):
            tools.calls("3.3", {**SAMPLE, "cover_cut": wrong})


def test_validation_messages(tmp_path: Path) -> None:
    def messages(**changes):
        return {(name, level) for name, level, _text in tools.check("3.3", {**SAMPLE, **changes})}

    assert messages() == set()
    assert ("cover_cut", "error") in messages(cover_cut=1.0)
    assert ("cover_cut", "warning") in messages(cover_cut=0.3)
    assert ("height_cut", "error") in messages(height_cut=0.0)
    assert ("height_cut", "warning") in messages(height_cut=12.0)
    assert ("output", "error") in messages(output="C:/work/maps.gdb/hazard")
    assert ("output", "error") in messages(output="C:/work/hazard.img")
    assert ("output", "error") in messages(output="C:/" + "x" * 240 + ".tif")
    assert ("output", "warning") in messages(output="C:/Users/me/OneDrive - Org/hazard.tif")
    existing = tmp_path / "hazard.tif"
    existing.write_bytes(b"")
    assert ("output", "error") in messages(output=str(existing))
    assert ("output", "error") not in messages(output=str(existing), overwrite=True)
    assert ("table", "error") in messages(table="C:/data/table.xlsx")
    assert ("model", "error") in messages(model="C:/models/model.pkl")
    assert ("grid_crs", "error") in messages(grid_crs={"code": 4326, "projected": False, "unit": ""})
    assert ("grid_crs", "error") in messages(grid_crs={"code": 0, "projected": True, "unit": "Meter"})
    assert ("grid_crs", "error") in messages(grid_crs={"code": 2249, "projected": True, "unit": "Foot_US"})
    assert messages(grid_crs={"code": 32629, "projected": True, "unit": "Meter"}) == set()
    # the layers (4.4, 3.3 by way of 3.1 and 1.1): a coordinate system each, and features in use in the area
    assert messages(study_area_crs=True, study_area_features=3, forest_crs=True, forest_features=None) == set()
    assert messages(study_area_crs=None, forest_crs=None) == set()  # not readable: Pro reports it
    assert messages(study_area_crs=False) == {("study_area", "error")}
    assert messages(forest_crs=False) == {("forest", "error")}
    assert messages(study_area_features=0) == {("study_area", "error")}
    texts = [text for _name, _level, text in tools.check("3.3", {**SAMPLE, "study_area_crs": False})]
    assert texts == ["The study area has no coordinate system: define one with Define Projection."]
    # the mapping table: its header, read as the package reads it
    good = tmp_path / "good.csv"
    good.write_bytes("# field: kind\n\nValue;Hazard_Type;label\nP;acacia;não\n".encode("utf-8-sig"))
    assert messages(table=str(good)) == set()
    assert messages(table=str(tmp_path / "absent.csv")) == set()  # Pro reports a missing input file
    columns = tmp_path / "columns.csv"
    columns.write_text("code,type\nP,acacia\n", encoding="utf-8")
    ansi = tmp_path / "ansi.csv"
    ansi.write_bytes("value;hazard_type;label\nP;acacia;pinheiro (não regado)\n".encode("cp1252"))
    for table, text in ((columns, "The mapping table needs the columns value and hazard_type (it has: code, type)."),
                        (ansi, "The mapping table is not UTF-8 text (line 2): save it as 'CSV UTF-8 (comma "
                               "delimited)' in a spreadsheet, or with the encoding UTF-8 in a text editor.")):
        assert tools.check("3.3", {**SAMPLE, "table": str(table)}) == [("table", "error", text)]


def test_the_dialog_reads_a_table_header_as_the_package_does(tmp_path: Path) -> None:
    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.data.forest import read_table

    tables = {
        "plain": b"value,hazard_type\nP,acacia\n",
        "spreadsheet": "# layer: x\n# field: y\n\nvalue;hazard_type;label\nP;acacia;não\n".encode("utf-8-sig"),
        "quoted": b'"Value","Hazard_Type"\nP,acacia\n',
        "semicolons in a label": b"value,hazard_type,label\nP,acacia,a;b;c\n",
        "other columns": b"code,type\nP,acacia\n",
        "one column": b"value\nP\n",
        "only comments": b"# to be filled\n",
        "ansi": "value;hazard_type;label\nP;acacia;não\n".encode("cp1252"),
        "utf-16": "value,hazard_type\nP,acacia\n".encode("utf-16"),
    }
    for name, raw in tables.items():
        path = tmp_path / f"{name}.csv"
        path.write_bytes(raw)
        dialog = [text for _p, level, text in tools.check("3.3", {**SAMPLE, "table": str(path)}) if level == "error"]
        try:
            read_table(path, ("acacia",))
            package = None
        except ConfigError as error:
            package = str(error)
        assert bool(dialog) == (package is not None), (name, dialog, package)


class _Parameter:
    """A dialog parameter as the toolbox reads it: ``value``, ``valueAsText`` and its messages."""

    def __init__(self, name: str, value: object) -> None:
        self.name, self.value = name, value
        self.valueAsText = None if value is None else str(value)
        self.values: list | None = None  # a multivalue parameter's list
        self.messages: list[tuple[str, str]] = []

    def setErrorMessage(self, text: str) -> None:  # noqa: N802 - the arcpy name
        self.messages.append(("error", text))

    def setWarningMessage(self, text: str) -> None:  # noqa: N802 - the arcpy name
        self.messages.append(("warning", text))


@pytest.fixture
def pyt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The ``.pyt`` loaded with a stand-in for arcpy whose layers are ``{name: (CRS name, features in use)}``."""
    layers: dict[str, tuple[str, int]] = {}
    counted: list[str] = []
    fake = types.ModuleType("arcpy")
    fake.env = types.SimpleNamespace(overwriteOutput=False)
    fake.ExecuteError = type("ExecuteError", (Exception,), {})

    def describe(value: str) -> object:
        if value not in layers:
            raise OSError(f"{value} does not exist")
        return types.SimpleNamespace(spatialReference=types.SimpleNamespace(name=layers[value][0]))

    def get_count(value: str) -> list[str]:
        counted.append(value)
        return [str(layers[value][1])]

    fake.Describe = describe
    fake.management = types.SimpleNamespace(GetCount=get_count)
    monkeypatch.setitem(sys.modules, "arcpy", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the .pyt puts its folder first
    monkeypatch.setenv("SFE_PYTHON", sys.executable)  # as if 0.1 had run
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    loader = importlib.machinery.SourceFileLoader("sfe_v1_toolbox", str(TOOLBOX))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    yield module, layers, counted
    sys.modules.pop("sfe_edge", None)  # imported with the stand-in


def test_the_dialog_passes_the_layers_state_to_the_checks(pyt, tmp_path: Path) -> None:
    module, layers, counted = pyt
    layers.update({"area": ("ETRS_1989_Portugal_TM06", 2), "stands": ("WGS_1984", 9), "none used": ("WGS_1984", 0),
                   "no crs": ("Unknown", 5)})
    spec = tools.TOOLS["3.3"]

    def validate(**changes: object) -> dict[str, list[tuple[str, str]]]:
        values = {"study_area": "area", "year": 2024, "model": "C:/m.joblib", "forest": "stands", "forest_field": None,
                  "table": None, "output": str(tmp_path / "h.tif"), "sheet": True, "cover_cut": 0.5, "height_cut": 8.0,
                  "grid_crs": None, **changes}
        parameters = [_Parameter(p.name, values.get(p.name)) for p in spec.parameters]
        module._validate(spec, parameters)
        return {p.name: [level for level, _text in p.messages] for p in parameters if p.messages}

    assert validate() == {}
    assert counted == ["area"]  # the forest layer is not counted: it may hold a country's polygons
    assert validate(study_area="no crs") == {"study_area": ["error"]}
    assert validate(forest="no crs") == {"forest": ["error"]}
    assert validate(study_area="none used") == {"study_area": ["error"]}
    assert validate(study_area="not readable") == {}  # Pro's own validation reports it


def test_a_dialog_reads_each_layer_once_and_counts_a_selection_without_a_tool(pyt, tmp_path: Path,
                                                                               monkeypatch) -> None:
    """In Pro each read of a layer parameter's value costs tens of ms and GetCount about 45 ms: the checks of 1.1,
    1.2, 1.4 and 3.3 took 210-370 ms against the 200 ms of SPEC_v1 6.2 (validation B11). A layer's value is read
    once per call, and a selection is counted from its FIDSet."""
    module, layers, counted = pyt
    layers.update({"area": ("ETRS_1989_Portugal_TM06", 2), "stands": ("ETRS_1989_Portugal_TM06", 9)})
    reads: list[str] = []

    class Counting(_Parameter):
        @property
        def value(self) -> object:
            reads.append(self.name)
            return self._value

        @value.setter
        def value(self, given: object) -> None:
            self._value = given

    spec = tools.TOOLS["3.3"]
    values = {"study_area": "area", "year": 2024, "model": "C:/m.joblib", "forest": "stands", "forest_field": None,
              "table": None, "output": str(tmp_path / "h.tif"), "sheet": True, "cover_cut": 0.5, "height_cut": 8.0,
              "grid_crs": None}
    parameters = [Counting(p.name, values.get(p.name)) for p in spec.parameters]
    module._validate(spec, parameters)
    layer_reads = sorted(name for name in reads if name in ("study_area", "forest"))
    assert layer_reads == ["forest", "study_area"] and counted == ["area"]
    reads.clear()
    module._update(spec, parameters)
    assert sorted(name for name in reads if name in ("study_area", "forest")) == ["forest", "study_area"]
    selected = types.SimpleNamespace(spatialReference=types.SimpleNamespace(name="ETRS_1989_Portugal_TM06"),
                                     FIDSet="4; 7;9")
    monkeypatch.setattr(module.edge, "_describe", lambda value: selected)
    counted.clear()
    assert module.edge.layer_state("area", count=True) == {"crs": True, "features": 3} and counted == []
    selected.FIDSet = ""  # no selection: a definition query may still hide features, so the tool counts them
    assert module.edge.layer_state("area", count=True)["features"] == 2 and counted == ["area"]


def test_a_rerun_in_the_same_session_replaces_the_export_arcpy_holds(pyt, tmp_path: Path, monkeypatch) -> None:
    """Validation closing: arcpy keeps a GeoPackage it exported to open for the session (Pro's Python 3.8.1:
    os.remove fails with WinError 32 until arcpy.management.Delete), so rerunning 3.3 in the same session to
    resume after a cancel failed with a traceback before any command ran."""
    module, layers, _counted = pyt
    edge = module.edge
    layers["area"] = ("ETRS_1989_Portugal_TM06", 1)
    held: set[str] = set()
    calls: list[str] = []

    def create(path: str, kind: str) -> None:
        calls.append("create")
        Path(path).write_bytes(b"gpkg")
        held.add(str(path))

    def delete(path: str) -> None:
        calls.append("delete")
        held.discard(str(path))
        Path(path).unlink()

    real_remove = os.remove

    def remove(path: str) -> None:
        if str(path) in held:
            raise PermissionError(32, "The process cannot access the file: it is being used by another process")
        real_remove(path)

    monkeypatch.setattr(edge.os, "remove", remove)
    monkeypatch.setattr(edge, "_describe", lambda value: types.SimpleNamespace(catalogPath=value))
    monkeypatch.setattr(module.arcpy.management, "CreateSQLiteDatabase", create, raising=False)
    monkeypatch.setattr(module.arcpy.management, "Delete", delete, raising=False)
    monkeypatch.setattr(module.arcpy, "conversion", types.SimpleNamespace(
        ExportFeatures=lambda value, target: calls.append("export")), raising=False)
    monkeypatch.setattr(module.arcpy, "AddMessage", lambda text: None, raising=False)
    target = tmp_path / "lousa_run" / "aoi.gpkg"
    assert edge.export_features("area", str(target)) == (str(target), 1, 1)
    assert edge.export_features("area", str(target)) == (str(target), 1, 1)  # the rerun, in the same session
    assert calls == ["create", "export", "delete", "create", "export"]
    free = tmp_path / "free.gpkg"
    free.write_bytes(b"gpkg")
    edge.remove_export(str(free))  # a file arcpy does not hold is removed directly
    assert not free.exists() and calls[-1] == "export"
    # a study area goes into a layer named after the user's (the products name it); another export after its file
    targets: list[str] = []
    monkeypatch.setattr(module.arcpy, "conversion", types.SimpleNamespace(
        ExportFeatures=lambda value, target: targets.append(target)), raising=False)
    edge.export_features("area", str(target), layer="Serra_da_Lousã")
    edge.export_features("area", str(tmp_path / "forest.gpkg"))
    assert targets == [str(target / "Serra_da_Lousã"), str(tmp_path / "forest.gpkg" / "forest")]


class _Layer(types.SimpleNamespace):
    """A layer of a map: its name and data source."""

    def supports(self, what: str) -> bool:
        return what == "DATASOURCE" and getattr(self, "dataSource", None) is not None


class _Map:
    """An active map as arcpy.mp gives it: addDataFromPath keeps the paths it is given, and its layers."""

    def __init__(self, layer: object = None) -> None:
        self.paths: list[str] = []
        self.layer = layer
        self.layers: list[object] = []

    def addDataFromPath(self, path: str) -> object:  # noqa: N802 - the arcpy name
        self.paths.append(path)
        added = self.layer if self.layer is not None else _Layer(name=None, dataSource=path)
        self.layers.append(added)
        return added

    def listLayers(self) -> list[object]:  # noqa: N802 - the arcpy name
        return list(self.layers)

    def removeLayer(self, layer: object) -> None:  # noqa: N802 - the arcpy name
        self.layers.remove(layer)


def test_the_layers_of_a_geopackage_are_added_by_their_feature_class_path(pyt, tmp_path: Path,
                                                                           monkeypatch) -> None:
    """ArcGIS Pro adds a GeoPackage layer from <file>/main.<layer>; <file>/<layer> fails ("Failed to add data"),
    so 1.1, 1.2, 1.3 and 1.4 added no layer (checked in Pro's Python, validation B11)."""
    module, _layers, _counted = pyt
    active = _Map()
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    monkeypatch.setattr(module.edge, "message", lambda kind, text: None)
    plan = tmp_path / "lousa_plan.gpkg"
    added = module.edge.add_vector_layers(str(plan), (("parts", "providers"), ("tiles", "tiles")))
    assert active.paths == [str(plan / "main.parts"), str(plan / "main.tiles")]
    assert [layer.name for layer in added] == ["providers", "tiles"]


def test_a_rerun_replaces_the_layers_of_its_outputs_instead_of_adding_them_twice(pyt, tmp_path: Path,
                                                                                   monkeypatch) -> None:  # C10
    """Rerunning a tool is how it resumes, and each rerun added its layers again (closing record: two sets after
    the large map). A layer that draws the same output file, or a band of it, is removed first; others stay."""
    module, _layers, _counted = pyt
    active = _Map()
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    monkeypatch.setattr(module.edge, "message", lambda kind, text: None)
    plan = str(tmp_path / "lousa_plan.gpkg")
    own = _Layer(name="the user's roads", dataSource=str(tmp_path / "roads.gpkg" / "main.roads"))
    band = _Layer(name="old cover", dataSource=str(tmp_path / "lousa.tif" / "Band_1"))
    active.layers += [own, band]
    for _run in range(2):
        module.edge.add_vector_layers(plan, (("parts", "providers"), ("tiles", "tiles")))
    assert [layer.name for layer in active.layers] == ["the user's roads", "old cover", "providers", "tiles"]
    module.edge._remove_earlier(active, str(tmp_path / "lousa.tif"))  # a band layer of the raster goes with it
    assert band not in active.layers and own in active.layers
    # Pro gives a GeoPackage layer's data source as Instance=<file>,Dataset=main.%<layer> (visual check): a rerun
    # of 1.1 added its layers a second time
    shown = [_Layer(name=name, dataSource=f"Instance={plan},Dataset=main.%{part}")
             for name, part in (("providers", "parts"), ("tiles", "tiles"))]
    active.layers = [own, *shown]
    module.edge.add_vector_layers(plan, (("parts", "providers"), ("tiles", "tiles")))
    assert [layer.name for layer in active.layers] == ["the user's roads", "providers", "tiles"]
    assert not [layer for layer in shown if any(layer is kept for kept in active.layers)]
    broken = types.SimpleNamespace(listLayers=lambda: (_ for _ in ()).throw(RuntimeError("no map")))
    module.edge._remove_earlier(broken, plan)  # a map that cannot be read only costs a second copy


def test_the_hazard_layer_names_its_classes_on_its_colour_map(pyt, tmp_path: Path, monkeypatch) -> None:
    """Pro draws the hazard raster by its colour table (a CIMRasterColorMapColorizer of 255 values labelled '0' to
    '254', no updateColorizer): the colour map keeps the legend's values, named."""
    module, _layers, _counted = pyt

    class CIMRasterColorMapColorizer:  # the CIM class, by name
        values = list(range(255))
        colors = [f"colour {i}" for i in range(255)]
        labels = [str(i) for i in range(255)]

    definition = types.SimpleNamespace(colorizer=CIMRasterColorMapColorizer())
    written: list[object] = []
    layer = types.SimpleNamespace(name=None, symbology=types.SimpleNamespace(), getDefinition=lambda version: definition,
                                  setDefinition=written.append)
    active = _Map(layer)
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    monkeypatch.setattr(module.edge, "message", lambda kind, text: None)
    module.arcpy.management.BuildRasterAttributeTable = lambda raster, mode: None
    raster = tmp_path / "lousa.tif"
    legend = [{"value": v, "label": label, "colour": "#000000"} for v, label in enumerate(
        ["not assessed", "group 1 (lowest)", "group 2", "group 3", "group 4 (highest)"])]
    legend.append({"value": 255, "label": "no data", "colour": None})
    raster.with_suffix(".json").write_text(json.dumps({"legend": legend}), encoding="utf-8")
    assert module.edge.add_hazard_layer(str(raster), "Lousã 2024 structural fire hazard") is layer
    assert layer.name == "Lousã 2024 structural fire hazard" and written == [definition]
    colorizer = definition.colorizer
    assert colorizer.values == [0, 1, 2, 3, 4] and colorizer.colors == [f"colour {i}" for i in range(5)]
    assert colorizer.labels == ["0 not assessed", "1 group 1 (lowest)", "2 group 2", "3 group 3",
                                "4 group 4 (highest)"]


def test_every_tool_but_0_1_asks_for_it_first_and_0_1_checks_its_values(pyt, tmp_path: Path, monkeypatch) -> None:
    module, layers, _counted = pyt
    layers["area"] = ("WGS_1984", 1)
    monkeypatch.delenv("SFE_PYTHON")
    monkeypatch.setenv("SystemDrive", "?:")  # the free space of the machine's system drive is not under test here
    spec = tools.TOOLS["3.3"]
    parameters = [_Parameter(p.name, None) for p in spec.parameters]
    module._validate(spec, parameters)
    assert parameters[0].messages == [("error", "Run 0.1 Check Settings first.")]
    assert all(not p.messages for p in parameters[1:])
    settings = tools.TOOLS["0.1"]

    def validate(**changes: object) -> dict[str, list[str]]:
        values = {"python": sys.executable, "workspace": str(tmp_path), "threads": 1, "device": "auto",
                  "disk_reserve": 20.0, "keep_point_clouds": False, "test_connections": False, **changes}
        parameters = [_Parameter(p.name, values.get(p.name)) for p in settings.parameters]
        module._validate(settings, parameters)
        return {p.name: [level for level, _text in p.messages] for p in parameters if p.messages}

    assert validate() == {}  # 0.1 runs before any setting exists
    assert validate(python=str(tmp_path / "none" / "python.exe")) == {"python": ["error"]}
    assert validate(threads=0) == {"threads": ["error"]} == validate(threads=tools.CORES + 1)
    assert validate(disk_reserve=-1.0) == {"disk_reserve": ["error"]}
    synced = tmp_path / "OneDrive - Org"
    synced.mkdir()
    assert validate(workspace=str(synced)) == {"workspace": ["warning"]}
    texts = [text for _p, _l, text in tools.check("0.1", {"python": "C:/nowhere/python.exe"})]
    assert texts == ["No Python at C:/nowhere/python.exe: run install.ps1 or pick the environment's python.exe"]
    # one text in the dialog, the runner and the tool: the helpers keep a copy of the runner's, held equal here
    assert tools.NO_PYTHON == runner.NO_PYTHON and "runner.NO_PYTHON.format(" in TOOLBOX.read_text(encoding="utf-8")


def test_the_model_tools_run_map_train_or_map_test_then_the_model_list() -> None:
    join = os.path.join  # the paths as the tools write them
    workspace, folder = TRAIN["workspace"], TRAIN["output"]
    train, models = tools.calls("2.1", TRAIN)
    assert tools.tool_run_folder("2.1", TRAIN) == join(folder, "_run")
    assert train == [
        "map", "train", "--registry=" + join(workspace, "landscapes.yaml"),
        "--data-root=" + join(workspace, "landscapes"), "--train-on=arga,serra da lousa,geres", "--model=hgb",
        "--params=max_iter=200; l2=0.5", "--typology=C:/models/old.sfemodel/typology.json", "--test=unseen",
        "--forest=C:/data/cos2025v1.gpkg", "--forest-layer=cos2025v1", "--forest-field=cos25v1_n4_c",
        "--forest-table=C:/data/own table.csv", "--output=" + folder, "--json-out=" + join(folder, "_run", "train.json"),
    ]
    assert models == ["map", "models", "--folder=" + join(workspace, "models"),
                      "--json-out=" + join(workspace, "cache", "lists", "models.json")]
    plain_train, _ = tools.calls("2.1", {**TRAIN, "settings": "", "typology": "own", "test": False, "forest": None,
                                         "family": None, "force": True})
    assert "--model=auto" in plain_train and "--typology=own" in plain_train and "--test=none" in plain_train
    assert plain_train[-1] == "--force" and not any(p.startswith(("--params", "--forest")) for p in plain_train)
    for wrong, text in (({"landscapes": ""}, "at least one built landscape"), ({"typology": "mine"}, "typology"),
                        ({"typology_file": None}, "typology file")):
        with pytest.raises(tools.ToolError, match=text):
            tools.calls("2.1", {**TRAIN, **wrong})
    # ArcGIS Pro drops the extension of a folder output that does not exist yet ("x.sfemodel" becomes "x"):
    # the tool writes the model folder with it (validation B11)
    stripped = {**TRAIN, "output": folder[: -len(".sfemodel")]}
    assert "--output=" + folder in tools.calls("2.1", stripped)[0]
    assert tools.tool_run_folder("2.1", stripped) == join(folder, "_run") and tools.model_folder(folder) == folder
    test, _ = tools.calls("2.2", RETEST)
    assert test == ["map", "test", "--model-file=" + RETEST["model"], "--registry=" + join(workspace, "landscapes.yaml"),
                    "--data-root=" + join(workspace, "landscapes"),
                    "--json-out=" + join(RETEST["model"], "_run", "test.json")]


def test_a_forest_layer_without_its_field_and_table_reads_the_same_in_every_dialog() -> None:
    """1.2 (the forest filter), 2.1 and 2.2 (the hazard test): an error on each of the three that is missing,
    in one wording; 1.2 named only the first missing and 2.1 and 2.2 said it in other words."""
    triple = ("forest", "forest_field", "table")

    def forest_errors(key: str, **given: object) -> list[tuple[str, str]]:
        values = {"forest_crs": True, **given}
        return [(name, text) for name, level, text in tools.check(key, values) if name in triple and level == "error"]

    together = tools.FOREST_TOGETHER
    for key in ("1.2", "2.1", "2.2"):
        assert forest_errors(key, forest="f") == [("forest_field", together), ("table", together)], key
        assert forest_errors(key, table="no table.csv", forest_field="kind") == [("forest", together)], key
        assert forest_errors(key) == [], key
    with pytest.raises(tools.ToolError, match=re.escape(together)):
        tools.calls("1.2", {**PROPOSE, "table": None})
    # the quick start's 1.2 step said that a forest layer with a ready-made table needs none; 1.2 needs all three
    step = (ROOT / "docs" / "TOOLBOX_QUICKSTART.md").read_text(encoding="utf-8").split("## 5. ")[1].split("## 6. ")[0]
    assert "all three or none" in step and "needs none" not in step


def test_the_model_tools_check_their_values(tmp_path: Path) -> None:
    families = [{"id": "hgb", "available": True, "settings": [{"name": n} for n in ("max_iter", "learning_rate",
                                                                                     "max_leaf_nodes", "l2")]},
                {"id": "mlp", "available": False, "settings": [],
                 "reason": 'Family mlp needs the optional package torch: pip install "structure-from-embeddings[nn]"'}]
    output = str(tmp_path / "models" / "hgb.sfemodel")

    def messages(**changes):
        values = {**TRAIN, "families": families, "output": output, "forest_crs": True, **changes}
        return {(name, level, text) for name, level, text in tools.check("2.1", values)}

    def kinds(**changes):
        return {(name, level) for name, level, _text in messages(**changes)}

    assert kinds(table=None, forest=None, forest_field=None) == {("landscapes", "warning")}  # 3 of 8
    assert ("landscapes", "warning", "2 landscapes: the model can be trained but cannot be tested; its error will "
                                     "be unknown.") in messages(landscapes="a;b")
    assert ("landscapes", "warning") not in kinds(landscapes=";".join(f"l{i}" for i in range(8)), table=None,
                                                  forest=None, forest_field=None)
    assert ("settings", "error", "Unknown setting 'depth' for hgb; allowed: max_iter, learning_rate, "
                                 "max_leaf_nodes, l2") in messages(settings="depth=3")
    assert ("settings", "error") in kinds(settings="max_iter")
    assert ("settings", "error") in kinds(family="auto")  # settings need a family
    assert ("family", "error", families[1]["reason"]) in messages(family="mlp", settings="")
    assert ("typology_file", "error") in kinds(typology_file=None)
    assert {("forest_field", "error"), ("table", "error")} <= kinds(forest_field=None, table=None)
    assert ("output", "error") in kinds(output=str(tmp_path / "model.joblib"))
    stopped = tmp_path / "stopped.sfemodel"  # a first training that stopped: only its run folder; a rerun resumes
    (stopped / "_run").mkdir(parents=True)
    (stopped / "_run" / "request.json").write_text("{}", encoding="utf-8")
    assert ("output", "error") not in kinds(output=str(stopped))
    existing = tmp_path / "old.sfemodel"
    existing.mkdir()
    (existing / "model.json").write_text("{}", encoding="utf-8")
    assert ("output", "error", "The output exists: delete it or allow geoprocessing to overwrite outputs.") in messages(
        output=str(existing))
    assert ("output", "error") not in kinds(output=str(existing), overwrite=True)
    # the same folder as ArcGIS Pro gives it, without its extension: the same checks
    assert ("output", "error") in kinds(output=str(tmp_path / "old"))
    assert ("output", "error") not in kinds(output=str(tmp_path / "models" / "new"))
    file = tmp_path / "file.sfemodel"
    file.write_text("not a folder", encoding="utf-8")
    assert ("output", "error") in kinds(output=str(file))
    folder = tmp_path / "m.sfemodel"
    folder.mkdir()
    assert {(n, lv) for n, lv, _t in tools.check("2.2", {"model": str(folder)})} == {("model", "error")}
    (folder / "model.json").write_text("{}", encoding="utf-8")
    assert tools.check("2.2", {"model": str(folder)}) == []
    assert ("model", "error") not in {(n, lv) for n, lv, _t in tools.check("3.3", {**SAMPLE, "model": str(folder)})}


def test_the_model_dialogs_read_the_landscape_and_model_lists(tmp_path: Path) -> None:
    import time as clock

    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    (lists / "landscapes.json").write_text(json.dumps({"items": [
        {"name": "arga", "built": True, "test_only": False}, {"name": "geres", "built": False, "test_only": False},
        {"name": "isle", "built": True, "test_only": True}, {"name": "lousa", "built": True, "test_only": False}]}),
        encoding="utf-8")
    (lists / "models.json").write_text(json.dumps({"items": [
        {"kind": "family", "id": "ridge", "auto": False}, {"kind": "family", "id": "hgb", "auto": True},
        {"kind": "model", "path": "W/models/new.sfemodel"}, {"kind": "model", "path": "W/models/old.sfemodel"}]}),
        encoding="utf-8")
    defaults, values = tools.dialog_values("2.1", {"workspace": str(workspace)})
    assert values == {"landscapes": ("arga", "lousa"), "family": ("auto", "ridge", "hgb")}
    assert defaults["landscapes"] == ("arga", "lousa")  # one value each
    assert defaults["output"] == str(workspace / "models" / f"hgb_{clock.strftime('%Y%m%d')}.sfemodel")
    defaults, values = tools.dialog_values("2.2", {"workspace": str(workspace)})
    assert values == {}  # a folder parameter takes no value list in Pro: the newest is the default, and Browse
    assert defaults == {"model": "W/models/new.sfemodel"}  # the newest first
    later = clock.time() + 9 * 86400
    assert {name for name, _level, _text in tools.list_messages("2.1", str(workspace), now=later)} == {
        "landscapes", "family"}
    assert tools.landscape_names("'serra da lousa';arga; ") == ["serra da lousa", "arga"]


def test_tool_2_1_offers_the_families_of_the_package_and_names_the_extra_one_lacks(tmp_path: Path,
                                                                                    monkeypatch) -> None:
    """The model list that tools 0.1 and 2.1 write (sfe map models) gives the dialog every family of the registry;
    one whose package is missing (here xgboost and tabm, whatever is installed) cannot run and says how to install it.
    """
    from structure_from_embeddings.maps import train
    from structure_from_embeddings.methods.families import base

    find = base.importlib.util.find_spec
    monkeypatch.setattr(base.importlib.util, "find_spec",
                        lambda name, *rest: None if name in ("xgboost", "tabm") else find(name, *rest))
    monkeypatch.setattr(train, "cuda_available", lambda: False)
    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    result = CliRunner().invoke(app, ["map", "models", "--folder", str(tmp_path / "models"), "--json-out",
                                      str(lists / "models.json")])
    assert result.exit_code == 0, result.output
    _defaults, values = tools.dialog_values("2.1", {"workspace": str(workspace)})
    # each a distinct choice (Phase C, C5): the alias trees (hgb) and the former mlp kind stay on the command line
    assert values["family"] == ("auto", "ridge", "rf", "hgb", "xgb", "lgbm", "knn", "mlp", "net", "tabm", "temporal")
    listed = {item["id"]: item for item in json.loads((lists / "models.json").read_text(encoding="utf-8"))["items"]
              if item.get("kind") == "family"}
    assert set(tools.EARLIER_FAMILIES) <= set(listed) and listed["trees"]["alias_of"] == "hgb"
    facts = tools.dialog_facts("2.1", str(workspace))
    output = str(tmp_path / "models" / "m.sfemodel")

    def errors(family: str, settings: str = "") -> set[tuple[str, str]]:
        values = {**TRAIN, **facts, "family": family, "settings": settings, "output": output, "forest_crs": True}
        return {(name, text) for name, level, text in tools.check("2.1", values) if level == "error"}

    for family, extra in (("xgb", "xgboost"), ("tabm", "tabm")):
        assert ("family", f'Family {family} needs the optional package {extra}: pip install '
                          f'"structure-from-embeddings[{extra}]"') in errors(family)
    lgbm = next(item for item in facts["families"] if item["id"] == "lgbm")
    assert any(name == "family" for name, _text in errors("lgbm")) is not lgbm["available"]  # as installed here
    assert ("settings", "Unknown setting 'depth' for lgbm; allowed: n_estimators, learning_rate, num_leaves") in errors(
        "lgbm", "depth=3")
    assert ("settings", "Unknown setting 'num_leaves' for xgb; allowed: n_estimators, learning_rate, max_depth, "
                        "tree_method") in errors("xgb", "num_leaves=7")


class _ProParameter:
    """arcpy.Parameter as ArcGIS Pro 3.8 behaves (validation B11): the type of a filter can be changed only on the
    types that take a value list or a range; on a folder, a file or a layer it raises ValueError."""

    TAKES_A_LIST = ("GPString", "GPLong", "GPDouble")

    def __init__(self, **options: object) -> None:
        self.options, self.value, self.values, self.parameterDependencies = options, None, None, None
        datatype = options["datatype"]
        settable = isinstance(datatype, str) and datatype in self.TAKES_A_LIST

        class Filter:
            list: object = None

            @property
            def type(self) -> str:
                return "ValueList" if settable else "Workspace"

            @type.setter
            def type(self, value: str) -> None:
                if not settable:
                    raise ValueError("FilterObject: Can only change the type of ValueList and Range filters")

        self.filter = Filter()


def test_every_dialog_opens_with_full_lists_and_lists_only_on_types_that_take_one(pyt, tmp_path: Path) -> None:
    """With every list cache written (a model folder in the model list among them), each tool builds its
    parameters as Pro builds them; tool 2.2 could not open in Pro once a model existed (validation B11)."""
    module, _layers, _counted = pyt
    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    caches = {
        "years": [2023, 2024],
        "providers": [{"id": "pt-dgt", "access": "account", "surveys": [{"id": "national"}]}],
        "landscapes": [{"name": "arga", "built": True, "test_only": False}],
        "models": [{"kind": "family", "id": "hgb", "auto": True, "settings": []},
                   {"kind": "model", "path": str(workspace / "models" / "hgb.sfemodel")}],
    }
    for name, items in caches.items():
        (lists / f"{name}.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    module.runner.save_settings(sys.executable, str(workspace), 1)
    module.arcpy.Parameter = _ProParameter
    for tool_class in module.Toolbox().tools:
        assert tool_class().getParameterInfo(), tool_class.__name__
    for key, tool in tools.TOOLS.items():
        _defaults, listed = tools.dialog_values(key, {"workspace": str(workspace)})
        for name in listed:
            assert tool.parameter(name).datatype in tools.VALUE_LIST_TYPES, (key, name)
        for param in tool.parameters:
            assert not param.values or param.datatype in tools.VALUE_LIST_TYPES, (key, param.name)


def test_the_toolbox_alias_gives_the_names_scripts_call(pyt) -> None:
    """Scripts call a tool as arcpy.<Tool>_<alias>: the alias is "sfe" (it was "sfev1", which a later version would
    have had to change), so 0.1 is SettingsAndCheck_sfe."""
    module, _layers, _counted = pyt
    toolbox = module.Toolbox()
    assert toolbox.alias == "sfe" and len(toolbox.tools) == len(tools.TOOLS) == 14
    assert toolbox.tools[0].__name__ == "SettingsAndCheck"
    assert toolbox.label == "Structure from Embeddings"  # the Catalog pane's entry (Phase C, C11)


# a tool number followed by a word with a capital: the text names that tool, and must use its label
_TOOL_NAMED = re.compile(r"(?<![\w.])([0-3]\.[1-6])(?![\w.]) (?=[A-Z][a-z])")


def _named_tools(text: str) -> list[tuple[str, str]]:
    """``(key, what follows)`` of each tool a text names by number and words."""
    return [(found.group(1), text[found.end():]) for found in _TOOL_NAMED.finditer(text)
            if found.group(1) in tools.TOOLS]


def _words(key: str) -> str:
    """The words of a tool's label after its number, without a closing remark in brackets ("(Advanced)")."""
    return re.sub(r" \([^)]*\)$", "", tools.TOOLS[key].label.split(" ", 1)[1])


def test_every_text_that_names_a_tool_uses_its_label() -> None:  # Phase C, C12
    """Tool labels are verb phrases in Title Case ("0.1 Check Settings"); a message, a help text or a document
    that names a tool by number and words gives its label, so that the user finds it in Pro's list."""
    for tool in tools.TOOLS.values():
        number, words = tool.label.split(" ", 1)
        assert number == tool.key and words[0].isupper() and words.split()[0] in {
            "Check", "Manage", "Plan", "Propose", "Add", "Build", "Train", "Test", "Make", "Classify", "Draw",
            "Update"}, tool.label
    sources = [*(SHELL / name for name in (*STDLIB_ONLY, *ARCPY_FILES)),
               *(ROOT / "src" / "structure_from_embeddings").rglob("*.py")]
    wrong = []
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                wrong += [(path.name, key, rest[:40]) for key, rest in _named_tools(node.value)
                          if not " ".join(rest.split()).startswith(_words(key))]
    for path in (ROOT / "README.md", SHELL / "README.md", *(ROOT / "docs").glob("*.md")):
        text = " ".join(path.read_text(encoding="utf-8").split())
        wrong += [(path.name, key, rest[:40]) for key, rest in _named_tools(text) if not rest.startswith(_words(key))]
    assert not wrong


def test_tool_2_1_opens_on_every_built_landscape_one_value_each(pyt, tmp_path: Path) -> None:
    """Validation closing: 2.1 opened with one value holding every built landscape joined by ';', so the dialog
    counted 1 landscape and the run left at the default exited 2 with "unknown landscape(s) ['a;b;...']"."""
    module, _layers, _counted = pyt
    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    (lists / "landscapes.json").write_text(json.dumps({"items": [
        {"name": name, "built": True, "test_only": False} for name in ("arga", "geres", "lousa")]}), encoding="utf-8")
    module.runner.save_settings(sys.executable, str(workspace), 1)
    module.arcpy.Parameter = _ProParameter
    spec = tools.TOOLS["2.1"]
    parameters = module.TrainModel().getParameterInfo()
    landscapes = parameters[[p.name for p in spec.parameters].index("landscapes")]
    assert landscapes.values == ["arga", "geres", "lousa"]
    plain = {name: landscapes.values if name == "landscapes" else value for name, value in {
        **TRAIN, "settings": None, "typology": "own", "forest": None, "table": None}.items()}
    assert _option_of(tools.calls("2.1", plain)[0], "train-on") == "arga,geres,lousa"
    warned = [text for name, _level, text in tools.check("2.1", plain) if name == "landscapes"]
    assert warned == ["3 landscapes: the test's ranges will be wide; 8 or more are better."]


def _option_of(argv: list[str], flag: str) -> str | None:
    return next((part.split("=", 1)[1] for part in argv if part.startswith(f"--{flag}=")), None)


class _LastMessage(_Parameter):
    """A parameter that keeps only the last message set on it, as Pro's does (checked in Pro's Python 3.8.1: an
    error then a warning leave hasError() False and the warning's text)."""

    def setErrorMessage(self, text: str) -> None:  # noqa: N802 - the arcpy name
        self.messages = [("error", text)]

    def setWarningMessage(self, text: str) -> None:  # noqa: N802 - the arcpy name
        self.messages = [("warning", text)]


def test_an_error_is_never_hidden_by_a_warning_on_the_same_parameter(pyt, tmp_path: Path) -> None:
    """Validation closing: tool 3.1 with a .png output in a OneDrive folder ran, as the synced-folder warning,
    set after the suffix error, replaced it."""
    module, layers, _counted = pyt
    layers.update({"area": ("ETRS_1989_Portugal_TM06", 1)})
    synced = tmp_path / "OneDrive - Lab" / "maps"
    spec = tools.TOOLS["3.1"]

    def shown(output: Path) -> dict[str, list[tuple[str, str]]]:
        values = {"study_area": "area", "year": 2024, "model": "C:/m.joblib", "output": str(output), "grid_crs": None}
        parameters = [_LastMessage(p.name, values.get(p.name)) for p in spec.parameters]
        module._validate(spec, parameters)
        return {p.name: p.messages for p in parameters if p.messages}

    assert shown(synced / "map.png") == {"output": [("error", "The output must end with .tif.")]}
    assert shown(synced / "map.tif") == {"output": [
        ("warning", "This folder is synced: large outputs and run folders will be uploaded.")]}
    assert tools.parameter_messages([("a", "warning", "w1"), ("a", "error", "e1"), ("b", "warning", "w2"),
                                     ("a", "error", "e2"), ("b", "warning", "w3")]) == {
        "a": ("error", "e1 e2"), "b": ("warning", "w2 w3")}


def test_the_hazard_tool_takes_the_newest_model_folder_or_a_model_file(pyt, tmp_path: Path) -> None:
    module, _layers, _counted = pyt
    model = tools.TOOLS["3.3"].parameter("model")
    assert model.datatype == ("DEFolder", "DEFile") and not model.file_types  # browse to a folder or a file

    class Parameter:  # arcpy.Parameter as the .pyt calls it
        def __init__(self, **options: object) -> None:
            self.options, self.filter = options, types.SimpleNamespace(type=None, list=None)
            self.value = None

    module.arcpy.Parameter = Parameter
    assert module._parameter(model).options["datatype"] == ["DEFolder", "DEFile"]
    assert module._parameter(tools.TOOLS["3.3"].parameter("output")).options["datatype"] == "DEFile"
    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    (lists / "models.json").write_text(json.dumps({"items": [
        {"kind": "family", "id": "hgb", "auto": True}, {"kind": "model", "path": "W/models/new.sfemodel"},
        {"kind": "model", "path": "W/models/old.sfemodel"}]}), encoding="utf-8")
    defaults, values = tools.dialog_values("3.3", {"workspace": str(workspace)})
    assert defaults["model"] == "W/models/new.sfemodel" and "model" not in values  # a .joblib file stays possible
    later = time.time() + 9 * 86400
    assert ("model", "warning") in {(n, lv) for n, lv, _t in tools.list_messages("3.3", str(workspace), now=later)}
    empty = tmp_path / "empty.sfemodel"
    empty.mkdir()
    refused = {(n, lv) for n, lv, _t in tools.check("3.3", {**SAMPLE, "model": str(empty)})}
    assert ("model", "error") in refused
    (empty / "model.json").write_text("{}", encoding="utf-8")
    assert ("model", "error") not in {(n, lv) for n, lv, _t in tools.check("3.3", {**SAMPLE, "model": str(empty)})}


def test_the_train_tool_runs_in_the_model_folder_with_its_extension(pyt, tmp_path: Path, monkeypatch) -> None:
    """2.1 as Pro calls it: the output without its .sfemodel (Pro drops it from a new folder's name)."""
    module, _layers, _counted = pyt
    monkeypatch.setenv("SFE_WORKSPACE", str(tmp_path / "ws"))
    ran: list[tuple[dict, list]] = []
    monkeypatch.setattr(module, "_run", lambda spec, values, calls, python, threads: ran.append((values, calls)))
    spec = tools.TOOLS["2.1"]
    given = str(tmp_path / "ws" / "models" / "hgb_20261125")
    values = {"landscapes": None, "family": "hgb", "settings": None, "typology": "own", "typology_file": None,
              "test": True, "forest": None, "forest_field": None, "table": None, "output": given}
    parameters = [_Parameter(p.name, values.get(p.name)) for p in spec.parameters]
    parameters[0].values = ["arga", "geres", "lousa"]
    module._model_tool(spec, parameters)
    ((values_run, (train, _models)),) = ran
    assert values_run["output"] == given + ".sfemodel" and "--output=" + given + ".sfemodel" in train
    assert (tmp_path / "ws" / "models" / "hgb_20261125.sfemodel" / "_run").is_dir()


def test_every_tool_that_reads_the_workspace_refuses_to_run_without_one(pyt, tmp_path: Path, monkeypatch) -> None:
    """A Python set (SFE_PYTHON) but no workspace: 2.1 and 2.2 ran map train and map test with
    --registry=None\\landscapes.yaml; now they refuse before anything is written, as 1.3, 1.4 and 3.6 did."""
    module, _layers, _counted = pyt
    monkeypatch.delenv("SFE_WORKSPACE", raising=False)
    ran: list[list] = []
    monkeypatch.setattr(module, "_run", lambda spec, values, calls, python, threads: ran.append(calls))
    errors: list[str] = []
    monkeypatch.setattr(module.arcpy, "AddError", errors.append, raising=False)
    model = tmp_path / "models" / "hgb.sfemodel"
    given = {"2.1": {"family": "hgb", "typology": "own", "test": True, "output": str(model)},
             "2.2": {"model": str(model)},
             "1.3": {"name": "my-clouds", "folder": str(tmp_path / "clouds"), "ground": "2"},
             "3.6": {"landscape": "solo", "model": str(tmp_path / "u.joblib"), "year": 2024,
                     "output": str(tmp_path / "maps" / "u.tif"), "extrapolation": True}}
    for key, values in given.items():
        spec = tools.TOOLS[key]
        parameters = [_Parameter(p.name, values.get(p.name)) for p in spec.parameters]
        parameters[0].values = ["arga", "geres", "lousa"]  # read only where it is a multivalue parameter (2.1)
        module._tool_class(spec, module.EXECUTE[key])().execute(parameters, None)
    assert ran == [] and errors == [f"Input or configuration problem (exit 2): {module.runner.SETUP_FIRST}"] * len(given)
    assert not (tmp_path / "models").exists() and not (tmp_path / "maps").exists()


def test_a_tool_that_fails_shows_its_errors_without_a_traceback(pyt, tmp_path: Path, monkeypatch) -> None:
    """An exception out of execute puts a Python traceback in Pro's messages; an error message alone fails the
    tool (checked in Pro's Python, validation B11). A failed run and an input problem only add their errors."""
    module, _layers, _counted = pyt
    errors: list[str] = []
    monkeypatch.setattr(module.arcpy, "AddError", errors.append, raising=False)

    def failed(spec, parameters):
        raise module.RunFailed("Data problem")  # _run shows the run's errors before raising it

    tool = module._tool_class(tools.TOOLS["3.5"], failed)()
    assert tool.execute([], None) is None and errors == []

    def refused(spec, parameters):
        raise module.runner.RunnerError("Run 0.1 Check Settings first.")

    tool = module._tool_class(tools.TOOLS["3.5"], refused)()
    assert tool.execute([], None) is None
    assert errors == ["Input or configuration problem (exit 2): Run 0.1 Check Settings first."]


def test_the_typology_file_is_enabled_only_for_a_file_typology(pyt) -> None:
    module, _layers, _counted = pyt
    spec = tools.TOOLS["2.1"]
    parameters = [_Parameter(p.name, None) for p in spec.parameters]
    by_name = {p.name: p for p in parameters}
    by_name["landscapes"].values = []  # a multivalue parameter, read from .values
    by_name["typology"].valueAsText = "own"
    module._update(spec, parameters)  # one helper enables the parameters of every tool (tools.enabled)
    assert by_name["typology_file"].enabled is False
    by_name["typology"].valueAsText = "file"
    module._update(spec, parameters)
    assert by_name["typology_file"].enabled is True
    assert tools.enabled("2.1", {"typology": "file"}) == {"typology_file": True}
    assert tools.enabled("2.2", {}) == {} and tools.enabled("3.3", {}) == {}


def test_catalog_paths_split_into_a_file_and_a_layer() -> None:
    assert tools.split_catalog_path("C:\\d\\cos.gpkg\\main.cos2025v1") == ("C:\\d\\cos.gpkg", "cos2025v1")
    assert tools.split_catalog_path("C:/d/forest.gdb/stands/pine") == ("C:\\d\\forest.gdb", "pine")
    assert tools.split_catalog_path("C:\\d\\stands.shp") == ("C:\\d\\stands.shp", None)


# ------------------------------------------------------------------ runner


def test_the_child_environment_caps_threads_and_drops_what_arcgis_sets() -> None:
    env = runner.child_environment({"PATH": "x", "PYTHONHOME": "C:/ArcGIS", "PROJ_LIB": "p", "OMP_NUM_THREADS": "8"})
    assert "PYTHONHOME" not in env and "PROJ_LIB" not in env and env["PATH"] == "x"
    assert all(env[name] == "1" for name in runner.THREAD_VARIABLES)
    assert env["PYTHONUTF8"] == "1" and env["TYPER_USE_RICH"] == "0"
    assert runner.child_environment({}, threads=4)["OMP_NUM_THREADS"] == "4"
    assert runner.command_line("py.exe", ["map", "hazard"]) == ["py.exe", "-m", "structure_from_embeddings.cli",
                                                                 "map", "hazard"]


def test_exit_headers() -> None:
    assert [runner.header(code) for code in (0, 2, 3, 4, 5)] == [
        "Done", "Input or configuration problem", "Data problem", "Not enough disk or memory",
        "Cancelled: rerun to resume"]
    assert runner.header(1) == runner.header(-9) == "Internal error"


def test_settings_come_from_the_file_and_the_environment_wins(tmp_path: Path) -> None:
    with pytest.raises(runner.RunnerError, match="Run 0.1 Check Settings first"):
        runner.load_settings({"LOCALAPPDATA": str(tmp_path)})
    saved = runner.settings_path({"LOCALAPPDATA": str(tmp_path)})
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps({"python": sys.executable, "workspace": "W", "threads": 2}), encoding="utf-8")
    assert runner.load_settings({"LOCALAPPDATA": str(tmp_path)}) == runner.Settings(sys.executable, "W", 2)
    over = runner.load_settings({"LOCALAPPDATA": str(tmp_path), "SFE_WORKSPACE": "V"})
    assert over.workspace == "V"
    with pytest.raises(runner.RunnerError, match="No Python at"):
        runner.load_settings({"LOCALAPPDATA": str(tmp_path), "SFE_PYTHON": str(tmp_path / "python.exe")})


FAKE_CHILD = textwrap.dedent("""
    import json, sys
    argv = sys.argv[1:]
    code = int(argv[argv.index("--exit") + 1]) if "--exit" in argv else 0
    for i in range(int(argv[argv.index("--lines") + 1]) if "--lines" in argv else 2):
        print(f"line {i}")
    print('@@sfe {"event": "progress", "done": 1, "total": 2}')
    out = [a.split("=", 1)[1] for a in argv if a.startswith("--json-out=")]
    if out and code == 0 and "--no-result" not in argv:
        json.dump({"summary": ["one", "two"], "warnings": ["careful"], "limits": ["L1 text", "L4 text"],
                   "outputs": {}}, open(out[0], "w"))
    sys.exit(code)
""")


def _child(tmp_path: Path) -> list[str]:
    script = tmp_path / "child.py"
    script.write_text(FAKE_CHILD, encoding="utf-8")
    return [sys.executable, str(script)]


def test_run_calls_streams_logs_reads_the_results_and_stops_at_a_failure(tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []
    run_dir = tmp_path / "out_run"
    calls = [["first", f"--json-out={run_dir / 'a.json'}"], ["second", f"--json-out={run_dir / 'b.json'}"]]
    outcome = runner.run_calls(calls, _child(tmp_path), lambda kind, text: seen.append((kind, text)),
                               run_dir=run_dir, env=runner.child_environment())
    assert outcome.code == 0 and outcome.header == "Done" and len(outcome.results) == 2
    texts = [text for _kind, text in seen]
    assert any("first" in text and "child.py" in text for text in texts)  # the echoed command line
    assert texts.count("line 0") == 2 and not any(text.startswith("@@sfe") for text in texts)
    log = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "line 1" in log and "@@sfe" in log
    closing = runner.final_messages(outcome)
    assert closing[0] == ("message", "Done") and ("warning", "careful") in closing
    assert ("message", "1. L1 text") in closing and ("message", "2. L4 text") in closing  # T21
    assert closing[-1] == ("message", f"Log: {run_dir / 'run.log'}")
    failed = runner.run_calls([["first", "--exit", "3", "--json-out=x.json"], ["never", "--json-out=y.json"]],
                              _child(tmp_path),
                              lambda kind, text: seen.append((kind, text)), run_dir=run_dir,
                              env=runner.child_environment())
    assert failed.code == 3 and failed.header == "Data problem" and failed.tail[-1] == "line 1"
    assert runner.final_messages(failed)[0] == ("error", "Data problem (exit 3)")


def test_exit_0_without_a_result_is_an_internal_error_and_messages_are_capped(tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []
    outcome = runner.run_calls([["one", "--lines", "250", "--no-result", f"--json-out={tmp_path / 'r.json'}"]],
                               _child(tmp_path), lambda kind, text: seen.append((kind, text)),
                               run_dir=tmp_path / "run", env=runner.child_environment())
    assert outcome.code == 1 and outcome.header == "Internal error"
    assert "without its result" in outcome.tail[-1]
    assert len(seen) == 1 + runner.MAX_MESSAGES and seen[-1][1].startswith("... more lines in")
    assert (tmp_path / "run" / "run.log").read_text(encoding="utf-8").count("\n") >= 251


def test_the_request_is_recorded(tmp_path: Path) -> None:
    path = runner.write_request(tmp_path / "run", "3.3", {**SAMPLE, "crs": object()}, tools.calls("3.3", SAMPLE),
                                tools.CONTRACT)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["tool"] == "3.3" and record["toolbox_contract"] == 1 and len(record["argv"]) == 3
    assert record["parameters"]["year"] == 2024 and isinstance(record["parameters"]["crs"], str)
    assert runner.option_value(["a", "--json-out=x"], "--json-out") == "x"
    assert runner.option_value(["a", "--json-out", "y"], "--json-out") == "y"
    assert runner.parse_event('@@sfe {"event": "heartbeat"}') == {"event": "heartbeat"}
    assert runner.parse_event("@@sfe not json") is None and runner.parse_event("plain") is None
