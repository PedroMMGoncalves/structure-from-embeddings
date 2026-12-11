"""Toolbox tools 3.2 (forest-type mapping table) and 3.5 (map sheet), and the sheet tick of 3.3, without ArcGIS."""

from __future__ import annotations

import json
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .test_arcgis_toolbox import SAMPLE, SHEET, TABLE, _Parameter, runner, tools
from .test_arcgis_toolbox import (
    pyt as pyt,  # the fixture: the .pyt loaded with a stand-in for arcpy
)

# a package stand-in for the calls of 3.3: writes each JSON result, and fails (exit 1) the command named FAILS
STAND_IN = textwrap.dedent("""
    import json, sys
    argv = sys.argv[1:]
    if argv[1] == "FAILS":
        print("the command failed")
        sys.exit(1)
    out = [a.split("=", 1)[1] for a in argv if a.startswith("--json-out=")][0]
    json.dump({"outputs": {}, "summary": [" ".join(argv[:2]) + " done"]}, open(out, "w"))
""")


def _messages(key: str, **values: object) -> set[tuple[str, str]]:
    return {(name, level) for name, level, _text in tools.check(key, values)}


def test_the_table_tool_runs_map_forest_table() -> None:
    (argv,) = tools.calls("3.2", TABLE)
    run = tools.run_folder(TABLE["output"])
    assert argv == ["map", "forest-table", "--forest=C:/data/cos2025v1.gpkg", "--forest-layer=cos2025v1",
                    "--forest-field=cos25v1_n4_c", "--aoi=C:/work/sfe workspace/mappings/cos_run/aoi.gpkg",
                    "--output=C:/work/sfe workspace/mappings/cos2025v1_cos25v1_n4_c.csv",
                    "--json-out=" + os.path.join(run, "forest_table.json")]  # noqa: PTH118 - as the tool writes it
    (plain,) = tools.calls("3.2", {**TABLE, "forest_layer": None, "aoi": None})
    assert not any(part.startswith(("--forest-layer", "--aoi")) for part in plain)
    with pytest.raises(tools.ToolError, match="Choose the field"):
        tools.calls("3.2", {**TABLE, "forest_field": None})


def test_the_sheet_tool_runs_figures_map_sheet() -> None:
    (argv,) = tools.calls("3.5", SHEET)
    assert argv == ["figures", "map-sheet", "--map=C:/work/lousa.tif", "--title=Structural fire hazard, Lousã, 2024",
                    "--output=C:/work/lousa sheet.pdf",
                    "--json-out=" + os.path.join("C:/work/lousa sheet_run", "sheet.json")]  # noqa: PTH118
    (default,) = tools.calls("3.5", {"raster": "C:/work/lousa.tif", "title": None, "output": None})
    assert "--output=C:/work/lousa_sheet.pdf" in default and not any(p.startswith("--title") for p in default)
    assert tools.tool_run_folder("3.5", SHEET) == "C:/work/lousa sheet_run"
    assert tools.calls("3.3", SAMPLE)[2][:3] == ["figures", "map-sheet", "--map=C:/work/lousa.tif"]


def test_the_sheet_of_3_3_is_a_byproduct_and_its_dialog_points_to_3_5(tmp_path: Path) -> None:
    """B9-14: the sheet is the last call of 3.3; an output whose run ended without it is a finished map."""
    (text,) = tools.byproducts("3.3", SAMPLE)
    assert text == "the map sheet was not drawn; the maps are written. Run 3.5 Draw Map Sheet on C:/work/lousa.tif to draw it."
    assert tools.calls("3.3", SAMPLE)[-1][:2] == ["figures", "map-sheet"]
    assert tools.byproducts("3.3", {**SAMPLE, "sheet": False}) == [] == tools.byproducts("3.5", SHEET)
    assert tools.byproducts("3.2", TABLE) == [] and tools.SUMMARY == runner.SUMMARY_FILE
    output = tmp_path / "lousa.tif"
    output.write_bytes(b"")
    run = Path(tools.run_folder(str(output)))
    run.mkdir()

    def refusal(**changes: object) -> list[str]:
        found = tools.check("3.3", {**SAMPLE, "output": str(output), **changes})
        return [text for name, level, text in found if name == "output" and level == "error"]

    assert refusal() == [tools.OUTPUT_EXISTS]  # no record of its run
    for record, expected in (({"tool": "3.3", "status": "success", "missed": []}, tools.OUTPUT_EXISTS),
                             ({"tool": "3.4", "missed": ["Cancelled (exit 5): x"]}, tools.OUTPUT_EXISTS),
                             ({"tool": "3.3", "status": "success", "missed": ["Cancelled (exit 5): x"]}, tools.SHEET_LEFT)):
        (run / tools.SUMMARY).write_text(json.dumps(record), encoding="utf-8")
        assert refusal() == [expected], record
    assert refusal(overwrite=True) == []
    assert "run 3.5 Draw Map Sheet on it" in tools.SHEET_LEFT


def test_a_sheet_that_stops_leaves_3_3_done_with_its_layers(pyt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The layers of the maps are added when the sheet fails; a failure of map hazard fails the tool, with none."""
    module, _layers, _counted = pyt
    added: list[tuple[str, str, str]] = []
    shown: list[tuple[str, str]] = []
    for name, stand_in in (
        ("export_features", lambda value, path, layer=None: (path, 1, 1)),
        ("feature_source", lambda value, path: (str(tmp_path / "stands.gpkg"), None)),
        ("layer_name", lambda value: "Lousã"),
        ("add_structure_layers", lambda raster, prefix: added.append(("structure", raster, prefix))),
        ("add_hazard_layer", lambda raster, name: added.append(("hazard", raster, name))),
        ("release_outputs", lambda *paths: None),
        ("watch_cancel", lambda: (lambda: False)),
        ("end_progress", lambda: None),
        ("messages", shown.extend),
        ("message", lambda kind, text: shown.append((kind, text))),
        ("Progressor", lambda: (lambda event: None)),
    ):
        monkeypatch.setattr(module.edge, name, stand_in)
    script = tmp_path / "package.py"
    monkeypatch.setattr(module.runner, "command_line", lambda python, argv, **_: [sys.executable, str(script)])
    spec = tools.TOOLS["3.3"]
    output = tmp_path / "lousa.tif"
    values = {"study_area": "area", "year": 2024, "model": "C:/m.joblib", "forest": "stands", "forest_field": None,
              "table": None, "output": str(output), "sheet": True, "cover_cut": 0.5, "height_cut": 8.0,
              "grid_crs": None}
    run = Path(tools.run_folder(str(output)))

    def execute(fails: str) -> None:
        script.write_text(STAND_IN.replace("FAILS", fails), encoding="utf-8")
        added.clear()
        shown.clear()
        module._hazard_map(spec, [_Parameter(p.name, values.get(p.name)) for p in spec.parameters])

    execute("map-sheet")  # no exception: the tool succeeds
    assert added == [("structure", str(tmp_path / "lousa_structure.tif"), "Lousã 2024"),
                     ("hazard", str(output), "Lousã 2024 structural fire hazard")]
    warning = f"Internal error (exit 1): {tools.SHEET_MISSED.format(raster=output)}"
    assert ("warning", warning) in shown and ("message", "Done") in shown
    summary = json.loads((run / tools.SUMMARY).read_text(encoding="utf-8"))
    assert summary["status"] == "success" and summary["missed"] == [warning]
    request = json.loads((run / "request.json").read_text(encoding="utf-8"))
    assert not any("--force" in argv for argv in request["argv"])  # overwriting is off
    output.write_bytes(b"")  # as map hazard would have written it
    found = tools.check("3.3", {**SAMPLE, "output": str(output)})
    assert [text for name, _level, text in found if name == "output"] == [tools.SHEET_LEFT]
    (run / "sheet.json").unlink(missing_ok=True)
    with pytest.raises(module.RunFailed):
        execute("hazard")
    assert added == [] and ("error", "Internal error (exit 1)") in shown and not (run / "sheet.json").exists()
    assert json.loads((run / tools.SUMMARY).read_text(encoding="utf-8"))["status"] == "error"


def test_validation_of_the_table_tool(tmp_path: Path) -> None:
    base = {"forest": "stands", "forest_field": "kind", "output": str(tmp_path / "t.csv")}
    assert _messages("3.2", **base) == set()
    assert _messages("3.2", **base, forest_crs=False) == {("forest", "error")}
    assert _messages("3.2", **base, study_area_crs=True, study_area_features=0) == {("study_area", "error")}
    assert _messages("3.2", **{**base, "output": "C:/work/t.xlsx"}) == {("output", "error")}
    assert _messages("3.2", **{**base, "output": "C:/work/maps.gdb/t"}) == {("output", "error")}
    (tmp_path / "t.csv").write_text("value,hazard_type\n", encoding="utf-8")
    found = tools.check("3.2", base)
    assert [(name, level) for name, level, _ in found] == [("output", "error")] and "already filled are kept" in found[0][2]
    assert _messages("3.2", **base, overwrite=True) == set()
    assert _messages("3.2", forest="stands", forest_field="kind") == set()  # the output is derived when left empty


def test_default_outputs_never_name_a_finished_output_and_every_map_has_one(tmp_path: Path) -> None:  # C6
    """2.1's default model existed after one training that day, so the dialog opened on an error, and 1.1 and 1.2
    collided on a second run; the map tools had no default output at all. Each default is now the next free
    name, and the maps go to <workspace>/maps."""
    workspace = str(tmp_path / "ws")
    join = os.path.join
    plan = tools.derived_values("1.1", {}, {"study_area": "Serra da Lousã"}, workspace)["output"]
    assert plan == join(workspace, "plans", "Serra_da_Lousã_plan.gpkg")
    Path(plan).parent.mkdir(parents=True)
    Path(plan).write_bytes(b"")
    assert tools.derived_values("1.1", {}, {"study_area": "Serra da Lousã"}, workspace)["output"] == join(
        workspace, "plans", "Serra_da_Lousã_plan_2.gpkg")
    maps = {key: tools.derived_values(key, values, layers, workspace).get("output") for key, values, layers in (
        ("3.1", {"year": 2024}, {"study_area": "Serra da Lousã"}),
        ("3.3", {"year": 2024}, {"study_area": "Serra da Lousã"}),
        ("3.4", {"structure": "D:/maps/Serra_2024_structure.tif"}, {}),
        ("3.6", {"landscape": "n001", "year": 2024}, {}))}
    assert maps == {"3.1": join(workspace, "maps", "Serra_da_Lousã_2024_structure.tif"),
                    "3.3": join(workspace, "maps", "Serra_da_Lousã_2024_hazard.tif"),
                    "3.4": join(workspace, "maps", "Serra_2024_hazard.tif"),
                    "3.6": join(workspace, "maps", "n001_2024.tif")}
    assert tools.derived_values("3.3", {"year": 2024}, {}, workspace) == {}  # no study area yet
    assert tools.derived_values("3.1", {"year": 2024}, {"study_area": "a"}, None) == {}  # no workspace
    models = tmp_path / "ws" / "models"
    for name in ("hgb_1.sfemodel", "hgb_1_2.sfemodel"):
        (models / name).mkdir(parents=True)
        (models / name / "model.json").write_text("{}", encoding="utf-8")
    (models / "hgb_1_3.sfemodel" / "_run").mkdir(parents=True)  # a training that stopped: resumed, not skipped
    assert tools.next_free(str(models / "hgb_1.sfemodel"), tools.holds_model) == str(models / "hgb_1_3.sfemodel")
    for key in ("3.1", "3.3", "3.4", "3.6"):  # filled by the dialog and at run time: a script may leave it out
        assert tools.TOOLS[key].parameter("output").required is False


def test_the_sheet_tool_opens_without_an_error_after_a_hazard_map_drew_its_sheet(tmp_path: Path) -> None:  # C6
    """3.3 and 3.4 draw <raster>_sheet.pdf, which was 3.5's default too: 3.5 opened on that hazard map with "The
    output exists" (visual check). Its default is the next free name, as every other default."""
    raster = tmp_path / "Lousã pequena 2024 hazard.tif"
    raster.write_bytes(b"")
    raster.with_suffix(".json").write_text("{}", encoding="utf-8")
    first = tools.derived_values("3.5", {"raster": str(raster)}, {}, None)["output"]
    assert first == str(tmp_path / "Lousã pequena 2024 hazard_sheet.pdf")
    Path(first).write_bytes(b"%PDF")  # the sheet of 3.4
    again = tools.derived_values("3.5", {"raster": str(raster)}, {}, None)["output"]
    assert again == str(tmp_path / "Lousã pequena 2024 hazard_sheet_2.pdf")
    assert _messages("3.5", raster=str(raster), output=again) == set()


def test_validation_of_the_sheet_tool(tmp_path: Path) -> None:
    raster = tmp_path / "lousa.tif"
    raster.write_bytes(b"")
    found = tools.check("3.5", {"raster": str(raster)})
    assert found == [("raster", "error", f"{raster} has no sidecar: the sheet needs the product record")]
    raster.with_suffix(".json").write_text("{}", encoding="utf-8")
    assert _messages("3.5", raster=str(raster), output=str(tmp_path / "lousa_sheet.pdf")) == set()
    assert _messages("3.5", raster=str(tmp_path / "lousa.img")) == {("raster", "error")}
    assert _messages("3.5", raster=str(raster), title="x" * 81) == {("title", "error")}
    assert _messages("3.5", raster=str(raster), title="x" * 80) == set()
    assert _messages("3.5", raster=str(raster), output=str(tmp_path / "sheet.png")) == {("output", "error")}
    (tmp_path / "lousa_sheet.png").write_bytes(b"")
    assert _messages("3.5", raster=str(raster), output=str(tmp_path / "lousa_sheet.pdf")) == {("output", "error")}
    assert _messages("3.5", raster=str(raster), output=str(tmp_path / "lousa_sheet.pdf"), overwrite=True) == set()


def test_derived_outputs_and_titles(tmp_path: Path) -> None:
    derived = tools.derived_values("3.2", {"forest_field": "cos25v1_n4_c"}, {"forest": "COS 2025 (v1)"}, "C:/ws")
    assert derived == {"output": os.path.join("C:/ws", "mappings", "COS_2025__v1__cos25v1_n4_c.csv")}  # noqa: PTH118
    assert tools.derived_values("3.2", {"forest_field": "kind"}, {}, "C:/ws") == {}  # no layer yet
    assert tools.derived_values("3.2", {"forest_field": "kind"}, {"forest": "x"}, None) == {}
    with pytest.raises(tools.ToolError, match="no workspace"):
        tools.default_table(None, "stands", "kind")
    hazard = tmp_path / "lousa.tif"
    hazard.with_suffix(".json").write_text(json.dumps({"cover_cut": 0.5, "year": 2024, "area": {"layer": "lousa"}}),
                                           encoding="utf-8")
    assert tools.derived_values("3.5", {"raster": str(hazard)}, {}, None) == {
        "output": str(tmp_path / "lousa_sheet.pdf"), "title": "Structural fire hazard, lousa, 2024"}
    structure = tmp_path / "lousa_structure.tif"  # an exported study area carries the user's layer name
    structure.with_suffix(".json").write_text(json.dumps({"year": 2023, "area": {"layer": tools.area_layer(
        "Serra da Lousã")}}), encoding="utf-8")
    assert tools.sheet_title(str(structure)) == "Vegetation structure types, Serra_da_Lousã, 2023"
    assert tools.sheet_title(str(tmp_path / "none.tif")) is None
    long = tools.hazard_title("A study area with a very long name that goes on and on and on, really", 2024)
    assert len(long) == tools.TITLE_MAX and long.startswith("Structural fire hazard, A study") and long.endswith("..., 2024")
    assert tools.hazard_title("Lousã", 2024) == "Structural fire hazard, Lousã, 2024"


def test_the_registry_copies_equal_the_package(tmp_path: Path) -> None:
    from structure_from_embeddings.figures import sheet

    assert (tools.TITLE_MAX, tools.HAZARD_TITLE, tools.STRUCTURE_TITLE) == (
        sheet.TITLE_MAX, sheet.HAZARD_TITLE, sheet.STRUCTURE_TITLE)
    for record in ({"cover_cut": 0.5, "year": 2024, "area": {"layer": "Lousã"}}, {"year": 2021, "types_raster": "t"},
                   {"cover_cut": 0.5}):
        raster = tmp_path / "product.tif"
        raster.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
        assert tools.sheet_title(str(raster)) == sheet.default_title(record)


def test_the_dialog_refuses_the_unknown_types_of_a_table_3_2_wrote(tmp_path: Path) -> None:
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.data.forest import read_table, write_forest_table
    from structure_from_embeddings.methods.hazard import GROUPS

    layer = tmp_path / "stands.gpkg"
    gpd.GeoDataFrame({"kind": ["P", "E"]}, geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100)],
                     crs="EPSG:32629").to_file(layer, layer="stands", driver="GPKG", engine="pyogrio")
    table = tmp_path / "t.csv"
    write_forest_table(layer, table, layer=None, field_name="kind", allowed=GROUPS)
    text = table.read_text(encoding="utf-8-sig")
    for p_type, refused in (("maritime_pine", False), ("Maritime_Pine", False), ("pine", True), ("none", False)):
        table.write_text(re.sub(r"(?m)^(P,[0-9.]+),,$", rf"\g<1>,{p_type},", text), encoding="utf-8")
        dialog = [m for m in tools.check("3.3", {**SAMPLE, "table": str(table)}) if m[0] == "table"]
        try:
            read_table(table, GROUPS)
            package = None
        except ConfigError as error:
            package = str(error)
        assert bool(dialog) == refused == (package is not None), (p_type, dialog, package)
        if refused:
            assert dialog[0][2] == package + "."  # the same words as the map step
    assert tools.table_types(str(table)) is not None
    plain = tmp_path / "plain.csv"  # a table of the user's own: its types are checked by the map step
    plain.write_text("value,hazard_type\nP,pine\n", encoding="utf-8")
    assert tools.table_types(str(plain)) is None and tools.check("3.3", {**SAMPLE, "table": str(plain)}) == []


def test_the_table_and_sheet_command_lines_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T1: the argument lists of 3.2 and 3.5 run through the command line and give their outputs."""
    pytest.importorskip("matplotlib")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from .figures.test_sheet import hazard_product

    forest = tmp_path / "my data" / "stands.gpkg"
    forest.parent.mkdir()
    gpd.GeoDataFrame({"kind": ["P"]}, geometry=[box(0, 0, 400, 400)], crs="EPSG:32629").to_file(
        forest, layer="stands", driver="GPKG", engine="pyogrio")
    output = tools.default_table(str(tmp_path / "workspace"), "stands", "kind")
    for argv in tools.calls("3.2", {"forest": str(forest), "forest_layer": "stands", "forest_field": "kind", "aoi": None,
                                    "output": output}):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    result = json.loads(Path(tools.run_folder(output), "forest_table.json").read_text(encoding="utf-8"))
    assert result["outputs"] == {"table": output} and "1 values to fill" in result["summary"][-2]
    hazard = hazard_product(tmp_path)
    values = {"raster": str(hazard), "title": tools.sheet_title(str(hazard)), "output": None}
    for argv in tools.calls("3.5", values):
        assert CliRunner().invoke(app, argv).exit_code == 0, argv
    assert (tmp_path / "lousa_sheet.pdf").is_file() and (tmp_path / "lousa_sheet.png").is_file()


def test_the_dialogs_fill_their_outputs_and_title(pyt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module, layers, _counted = pyt
    monkeypatch.setenv("SFE_WORKSPACE", str(tmp_path / "ws"))
    layers["stands"] = ("WGS_1984", 4)
    spec = tools.TOOLS["3.2"]
    parameters = [_Parameter(p.name, value) for p, value in zip(spec.parameters, ("stands", "kind", None, None), strict=True)]
    module._update(spec, parameters)
    assert parameters[3].value == str(tmp_path / "ws" / "mappings" / "stands_kind.csv")
    typed = [_Parameter(p.name, value) for p, value in zip(spec.parameters, ("stands", "kind", None, "C:/mine.csv"), strict=True)]
    typed[3].altered = True
    module._update(spec, typed)
    assert typed[3].value == "C:/mine.csv"  # what the user typed stays
    raster = tmp_path / "lousa.tif"
    raster.write_bytes(b"")
    raster.with_suffix(".json").write_text(json.dumps({"cover_cut": 0.5, "year": 2024, "area": {"layer": "Lousã"}}),
                                           encoding="utf-8")
    sheet_spec = tools.TOOLS["3.5"]
    parameters = [_Parameter(p.name, value) for p, value in zip(sheet_spec.parameters, (str(raster), None, None), strict=True)]
    module._update(sheet_spec, parameters)
    assert parameters[1].value == "Structural fire hazard, Lousã, 2024"
    assert parameters[2].value == str(tmp_path / "lousa_sheet.pdf")
    module._validate(sheet_spec, parameters)
    assert all(not p.messages for p in parameters)
    raster.with_suffix(".json").unlink()
    module._validate(sheet_spec, parameters)
    assert parameters[0].messages == [("error", f"{raster} has no sidecar: the sheet needs the product record")]
