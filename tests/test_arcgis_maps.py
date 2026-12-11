"""Toolbox tools 3.1 Make Structure Map and 3.4 Classify Hazard from Structure Raster, and their layers, without ArcGIS."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .cli.test_map_predict_area import _aoi, cell_embeddings, model_file  # noqa: F401 - fixtures
from .test_arcgis_products import STAND_IN
from .test_arcgis_toolbox import FROM_STRUCTURE, SAMPLE, STRUCTURE, _Map, _Parameter, tools
from .test_arcgis_toolbox import (
    pyt as pyt,  # the fixture: the .pyt loaded with a stand-in for arcpy
)


def _messages(key: str, **values: object) -> set[tuple[str, str]]:
    return {(name, level) for name, level, _text in tools.check(key, values)}


def test_the_structure_tool_runs_map_predict_into_its_output() -> None:
    (predict,) = tools.calls("3.1", STRUCTURE)
    run = tools.run_folder(STRUCTURE["output"])
    assert run == "C:/work/lousa_structure_run" == tools.tool_run_folder("3.1", STRUCTURE)
    assert predict == ["map", "predict", "--aoi=C:/work/lousa_structure_run/aoi.gpkg", "--year=2024",
                       "--model-file=C:/models/hgb_20261119.sfemodel", "--output=C:/work/lousa_structure.tif",
                       "--crs=EPSG:3763", "--json-out=" + os.path.join(run, "predict.json")]  # noqa: PTH118
    (automatic,) = tools.calls("3.1", {**STRUCTURE, "grid_epsg": None, "force": True})
    assert not any(part.startswith("--crs") for part in automatic) and automatic[-1] == "--force"
    # 3.3 runs the same command, into <stem>_structure.tif
    assert tools.calls("3.3", SAMPLE)[0][:4] == ["map", "predict", "--aoi=C:/work/lousa_run/aoi.gpkg", "--year=2024"]
    assert tools.byproducts("3.1", STRUCTURE) == []
    with pytest.raises(tools.ToolError, match="must be a number"):
        tools.calls("3.1", {**STRUCTURE, "year": "2024"})


def test_the_hazard_tool_from_a_structure_raster_runs_steps_2_and_3_of_3_3() -> None:
    hazard, sheet = tools.calls("3.4", FROM_STRUCTURE)
    run = tools.run_folder(FROM_STRUCTURE["output"])
    assert run == "C:/work/lousa hazard_run"
    assert hazard == ["map", "hazard", "--structure=C:/work/lousa_structure.tif", "--forest=C:/data/cos2025v1.gpkg",
                      "--forest-layer=cos2025v1", "--forest-field=cos25v1_n4_c", "--forest-table=C:/data/own table.csv",
                      "--cover-cut=0.5", "--height-cut=8.0", "--output=C:/work/lousa hazard.tif",
                      "--json-out=" + os.path.join(run, "hazard.json")]  # noqa: PTH118
    assert sheet == ["figures", "map-sheet", "--map=C:/work/lousa hazard.tif",
                     "--title=Structural fire hazard, lousa, 2024", "--output=C:/work/lousa hazard_sheet.pdf",
                     "--json-out=" + os.path.join(run, "sheet.json")]  # noqa: PTH118
    same = {**SAMPLE, "output": FROM_STRUCTURE["output"]}
    assert tools.calls("3.3", same)[1][3:] == hazard[3:]  # the hazard step of 3.3, on the given raster
    (alone,) = tools.calls("3.4", {**FROM_STRUCTURE, "sheet": False, "forest_layer": None, "forest_field": None,
                                   "table": None, "force": True})
    assert alone[-1] == "--force" and not any(p.startswith(("--forest-", "--title")) for p in alone[:-1])
    (text,) = tools.byproducts("3.4", FROM_STRUCTURE)
    assert text == tools.SHEET_MISSED.format(raster="C:/work/lousa hazard.tif")
    assert tools.byproducts("3.4", {**FROM_STRUCTURE, "sheet": False}) == []
    assert tools.hazard_layer_name("Lousã", 2024) == "Lousã 2024 structural fire hazard"
    assert tools.hazard_layer_name("lousa", None) == "lousa structural fire hazard"


def test_the_structure_tool_checks_its_values(tmp_path: Path) -> None:
    assert _messages("3.1", **STRUCTURE) == set()
    assert _messages("3.1", **{**STRUCTURE, "model": "C:/models/model.pkl"}) == {("model", "error")}
    folder = tmp_path / "empty.sfemodel"
    folder.mkdir()
    assert _messages("3.1", **{**STRUCTURE, "model": str(folder)}) == {("model", "error")}
    (folder / "model.json").write_text("{}", encoding="utf-8")
    assert _messages("3.1", **{**STRUCTURE, "model": str(folder)}) == set()
    for output in ("C:/work/maps.gdb/structure", "C:/work/structure.img", "C:/" + "x" * 240 + ".tif"):
        assert ("output", "error") in _messages("3.1", **{**STRUCTURE, "output": output}), output
    existing = tmp_path / "structure.tif"
    existing.write_bytes(b"")
    assert _messages("3.1", **{**STRUCTURE, "output": str(existing)}) == {("output", "error")}
    assert _messages("3.1", **{**STRUCTURE, "output": str(existing), "overwrite": True}) == set()
    assert _messages("3.1", **{**STRUCTURE, "grid_crs": {"code": 4326, "projected": False, "unit": ""}}) == {
        ("grid_crs", "error")}
    assert _messages("3.1", **{**STRUCTURE, "study_area_crs": False}) == {("study_area", "error")}
    assert _messages("3.1", **{**STRUCTURE, "study_area_features": 0}) == {("study_area", "error")}


def _structure(tmp_path: Path, record: dict | None, name: str = "lousa_structure.tif") -> Path:
    raster = tmp_path / name
    raster.write_bytes(b"")
    if record is not None:
        raster.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
    return raster


def test_the_hazard_tool_from_a_structure_raster_checks_the_raster_and_its_record(tmp_path: Path) -> None:
    def errors(**changes: object) -> list[str]:
        values = {**FROM_STRUCTURE, "output": str(tmp_path / "hazard.tif"), **changes}
        return [text for name, level, text in tools.check("3.4", values) if level == "error"]

    record = {"bands": {"cover": "...", "height": "...", "shrub": "...", "stype": "..."}, "year": 2024,
              "area": {"layer": tools.area_layer("Lousã")}}  # as 3.1 records an area it exported
    good = _structure(tmp_path, record)
    assert errors(structure=str(good)) == []
    assert errors(structure=str(tmp_path / "absent.tif")) == []  # Pro reports a missing input
    assert errors(structure="C:/work/structure.img") == ["The structure raster must be a .tif written by 3.1 "
                                                          "Make Structure Map or 3.6 Update an Old LiDAR Map."]
    bare = _structure(tmp_path, None, "bare.tif")
    assert errors(structure=str(bare)) == [f"{bare} has no sidecar: the hazard map needs the structure record"]
    types_only = _structure(tmp_path, {"bands": {"stype": "..."}}, "types.tif")
    assert errors(structure=str(types_only)) == [
        f"{types_only} has no band named cover or height: it was not written by 3.1 Make Structure Map or 3.6 "
        "Update an Old LiDAR Map."]
    assert errors(structure=str(good), output=str(good))[0] == "The output must not be the structure raster."
    assert errors(structure=str(good), output=str(good), overwrite=True) == ["The output must not be the structure "
                                                                             "raster."]
    output = tmp_path / "hazard.tif"
    output.write_bytes(b"")
    run = Path(tools.run_folder(str(output)))
    run.mkdir()
    assert errors(structure=str(good)) == [tools.OUTPUT_EXISTS]
    (run / tools.SUMMARY).write_text(json.dumps({"tool": "3.4", "missed": ["Cancelled (exit 5): x"]}), encoding="utf-8")
    assert errors(structure=str(good)) == [tools.SHEET_LEFT]
    assert errors(structure=str(good), overwrite=True) == []
    assert ("cover_cut", "error") in _messages("3.4", **{**FROM_STRUCTURE, "structure": str(good), "cover_cut": 1.0})
    assert ("height_cut", "warning") in _messages("3.4", **{**FROM_STRUCTURE, "structure": str(good),
                                                           "height_cut": 12.0})
    assert ("table", "error") in _messages("3.4", **{**FROM_STRUCTURE, "structure": str(good), "table": "C:/t.xlsx"})
    assert ("forest", "error") in _messages("3.4", **{**FROM_STRUCTURE, "structure": str(good), "forest_crs": False})
    # the study area and year of the hazard map come from the structure's record: the user's layer for an export
    assert tools.structure_area(str(good)) == ("Lousã", 2024)
    assert tools.structure_area(str(_structure(tmp_path, {"year": 2023, "area": {"layer": "Serra"}}, "s.tif"))) == (
        "Serra", 2023)
    assert tools.structure_area(str(bare)) == ("bare", None)


def test_a_product_named_with_its_year_names_its_hazard_map_and_sheet_once_with_it(tmp_path: Path) -> None:
    """Validation closing: 3.1 into "lousã pequena 2024.tif", then 3.4 on it, named the hazard layer "lousã pequena
    2024 2024 structural fire hazard" and its sheet "Structural fire hazard, lousã pequena 2024, 2024". A record
    names its area now; one without it (an earlier version's) is named after the product, its year once."""
    record = {"bands": {"cover": "...", "height": "..."}, "year": 2024}
    for stem, area in (("lousã pequena 2024", "lousã pequena"), ("lousa_2024_structure", "lousa"),
                       ("lousa-2024", "lousa"), ("lousa_2023", "lousa_2023"), ("2024", "2024"), ("x12024", "x12024")):
        raster = _structure(tmp_path, record, f"{stem}.tif")
        assert tools.structure_area(str(raster)) == (area, 2024), stem
    name, year = tools.structure_area(str(_structure(tmp_path, record, "lousã pequena 2024.tif")))
    assert tools.hazard_layer_name(name, year) == "lousã pequena 2024 structural fire hazard"
    assert tools.hazard_title(name, year) == "Structural fire hazard, lousã pequena, 2024"


def test_the_dialog_of_3_1_opens_on_the_year_and_model_lists(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    (lists / "years.json").write_text(json.dumps({"items": [2019, 2020, 2021]}), encoding="utf-8")
    newest = str(workspace / "models" / "hgb_20261120.sfemodel")
    (lists / "models.json").write_text(json.dumps({"items": [{"kind": "family", "id": "hgb"},
                                                             {"kind": "model", "path": newest}]}), encoding="utf-8")
    defaults, values = tools.dialog_values("3.1", {"workspace": str(workspace)})
    assert defaults == {"year": 2021, "model": newest} and values == {"year": (2019, 2020, 2021)}
    assert tools.LISTS_USED["3.1"] == tools.LISTS_USED["3.3"]
    assert tools.dialog_values("3.4", {"workspace": str(workspace)}) == ({}, {})


def test_the_map_tools_command_lines_run_end_to_end(tmp_path: Path, model_file: Path,  # noqa: F811
                                                    cell_embeddings, monkeypatch) -> None:  # noqa: F811
    """T1: the argument lists of 3.1 then 3.4 run through the command line; the 3.4 dialog takes 3.1's raster."""
    pytest.importorskip("matplotlib")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    output = tmp_path / "maps" / "lousa 2023.tif"
    values = {"aoi": str(_aoi(tmp_path, box(-8.10, 40.00, -8.09, 40.01), name=tools.area_layer("Lousã"))), "year": 2023,
              "model": str(model_file), "output": str(output), "grid_epsg": None}
    for argv in tools.calls("3.1", values):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    predicted = json.loads(Path(tools.run_folder(str(output)), "predict.json").read_text(encoding="utf-8"))
    assert {"map", "sidecar", "types"} <= set(predicted["outputs"]) and len(predicted["summary"]) <= 6
    forest = tmp_path / "stands.gpkg"
    gpd.GeoDataFrame({"kind": ["P"]}, geometry=[box(-8.2, 39.9, -8.0, 40.1)], crs="EPSG:4326").to_file(
        forest, layer="stands", driver="GPKG", engine="pyogrio")
    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,eucalypt\n", encoding="utf-8")
    hazard = tmp_path / "maps" / "lousa hazard.tif"
    name, year = tools.structure_area(str(output))
    assert (name, year) == ("Lousã", 2023)  # an exported area carries the user's layer name
    second = {"structure": str(output), "forest": str(forest), "forest_layer": "stands", "forest_field": "kind",
              "table": str(table), "output": str(hazard), "cover_cut": 0.5, "height_cut": 8.0, "sheet": True,
              "title": tools.hazard_title(name, year)}
    assert [text for _n, level, text in tools.check("3.4", second) if level == "error"] == []
    for argv in tools.calls("3.4", second):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    run = Path(tools.run_folder(str(hazard)))
    made = json.loads((run / "hazard.json").read_text(encoding="utf-8"))
    assert Path(made["outputs"]["map"]) == hazard and len(made["limits"]) == 5
    sheet = json.loads((run / "sheet.json").read_text(encoding="utf-8"))
    assert Path(sheet["outputs"]["sheet"]) == hazard.with_name("lousa hazard_sheet.pdf")
    assert sheet["summary"][0].startswith("Structural fire hazard, Lousã, 2023: 5 classes")


def _stub_edge(module, monkeypatch, tmp_path: Path, added: list, shown: list) -> None:
    for name, stand_in in (
        ("export_features", lambda value, path, layer=None: (path, 1, 1)),
        ("feature_source", lambda value, path: (str(tmp_path / "stands.gpkg"), None)),
        ("layer_name", lambda value: "Lousã"),
        ("add_structure_layers", lambda raster, prefix, visible=False: added.append(("bands", raster, prefix, visible))),
        ("add_type_layer", lambda raster, name: added.append(("types", raster, name))),
        ("add_hazard_layer", lambda raster, name: added.append(("hazard", raster, name))),
        ("release_outputs", lambda *paths: None),
        ("watch_cancel", lambda: (lambda: False)),
        ("end_progress", lambda: None),
        ("messages", shown.extend),
        ("message", lambda kind, text: shown.append((kind, text))),
        ("Progressor", lambda: (lambda event: None)),
    ):
        monkeypatch.setattr(module.edge, name, stand_in)


def test_the_structure_tool_adds_cover_height_and_type(pyt, tmp_path: Path, monkeypatch) -> None:
    module, _layers, _counted = pyt
    added: list = []
    shown: list = []
    _stub_edge(module, monkeypatch, tmp_path, added, shown)
    script = tmp_path / "package.py"
    script.write_text(STAND_IN.replace("FAILS", "none"), encoding="utf-8")
    monkeypatch.setattr(module.runner, "command_line", lambda python, argv, **_: [sys.executable, str(script)])
    spec = tools.TOOLS["3.1"]
    output = tmp_path / "lousa_structure.tif"
    values = {"study_area": "area", "year": 2024, "model": "C:/m.joblib", "output": str(output), "grid_crs": None}
    module._structure_map(spec, [_Parameter(p.name, values.get(p.name)) for p in spec.parameters])
    assert added == [("bands", str(output), "Lousã 2024", True), ("types", str(output), "Lousã 2024 type")]
    request = json.loads((Path(tools.run_folder(str(output))) / "request.json").read_text(encoding="utf-8"))
    assert request["argv"][0][:2] == ["map", "predict"] and ("message", "Done") in shown


def test_the_hazard_tool_from_a_structure_raster_adds_its_layer_when_the_sheet_fails(pyt, tmp_path: Path,
                                                                                    monkeypatch) -> None:
    module, _layers, _counted = pyt
    added: list = []
    shown: list = []
    _stub_edge(module, monkeypatch, tmp_path, added, shown)
    script = tmp_path / "package.py"
    monkeypatch.setattr(module.runner, "command_line", lambda python, argv, **_: [sys.executable, str(script)])
    structure = _structure(tmp_path, {"bands": {"cover": "", "height": ""}, "year": 2022, "area": {"layer": "Arga"}})
    spec = tools.TOOLS["3.4"]
    output = tmp_path / "arga.tif"
    values = {"structure": str(structure), "forest": "stands", "forest_field": None, "table": None,
              "output": str(output), "sheet": True, "cover_cut": 0.5, "height_cut": 8.0}

    def execute(fails: str) -> None:
        script.write_text(STAND_IN.replace("FAILS", fails), encoding="utf-8")
        added.clear()
        shown.clear()
        module._hazard_from_structure(spec, [_Parameter(p.name, values.get(p.name)) for p in spec.parameters])

    execute("map-sheet")
    assert added == [("hazard", str(output), "Arga 2022 structural fire hazard")]  # the structure is not added again
    warning = f"Internal error (exit 1): {tools.SHEET_MISSED.format(raster=output)}"
    assert ("warning", warning) in shown and ("message", "Done") in shown
    request = json.loads((Path(tools.run_folder(str(output))) / "request.json").read_text(encoding="utf-8"))
    assert [argv[:2] for argv in request["argv"]] == [["map", "hazard"], ["figures", "map-sheet"]]
    assert "--title=Structural fire hazard, Arga, 2022" in request["argv"][1]
    with pytest.raises(module.RunFailed):
        execute("hazard")
    assert added == []


def _stretch_layer(path: str) -> object:
    """A band layer as Pro adds it: a stretch colorizer, its legend's ends at the band's own minimum and maximum."""

    class CIMRasterStretchColorizer:  # the CIM class, by name
        stretchType = "PercentClip"
        statsType = "Dataset"
        stretchStats = types.SimpleNamespace(min=None, max=None)
        heading = ""

    colorizer = CIMRasterStretchColorizer()
    colorizer.stretchClasses = [types.SimpleNamespace(value=v, label=label)
                                for v, label in ((2.76, "2,76304"), (16.4, ""), (30.11, "30,1119"))]
    definition = types.SimpleNamespace(colorizer=colorizer)
    written: list[object] = []
    return types.SimpleNamespace(name=None, visible=True, definition=definition, written=written,
                                 dataSource=path, getDefinition=lambda version: definition,
                                 setDefinition=written.append, supports=lambda what: what == "DATASOURCE")


class _BandMap(_Map):
    """An active map whose addDataFromPath gives a band layer drawn with a stretch."""

    def addDataFromPath(self, path: str) -> object:  # noqa: N802 - the arcpy name
        self.paths.append(path)
        layer = _stretch_layer(path)
        self.layers.append(layer)
        return layer


def test_the_plan_s_providers_are_coloured_by_name_under_the_tiles_outlines(pyt, tmp_path: Path,
                                                                           monkeypatch) -> None:
    """With Pro's single fill, 1.1's tiles were drawn on top of its providers and hid them, and the providers'
    legend named no provider (visual check): the providers take one colour per name, the tiles outlines only."""
    module, _layers, _counted = pyt
    monkeypatch.setattr(module.edge, "message", lambda kind, text: None)

    class Symbology:
        def __init__(self) -> None:
            self.renderer = types.SimpleNamespace(symbol=types.SimpleNamespace(color=None, outlineColor=None))
            self.kinds: list[str] = []

        def updateRenderer(self, kind: str) -> None:  # noqa: N802 - the arcpy name
            self.kinds.append(kind)
            self.renderer = types.SimpleNamespace(fields=None, groups=[types.SimpleNamespace(heading="name")])

    class StyledMap(_Map):
        def addDataFromPath(self, path: str) -> object:  # noqa: N802 - the arcpy name
            self.paths.append(path)
            layer = types.SimpleNamespace(name=None, dataSource=path, symbology=Symbology())
            self.layers.append(layer)
            return layer

    active = StyledMap()
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    providers, tiles = module.edge.add_vector_layers(str(tmp_path / "lousa_plan.gpkg"),
                                                     (("parts", "providers"), ("tiles", "tiles")))
    assert providers.symbology.kinds == ["UniqueValueRenderer"] and providers.symbology.renderer.fields == ["name"]
    assert [group.heading for group in providers.symbology.renderer.groups] == ["Provider"]
    symbol = tiles.symbology.renderer.symbol
    assert tiles.symbology.kinds == [] and symbol.color == {"RGB": [0, 0, 0, 0]} and symbol.outlineColor


def test_the_legend_of_a_band_layer_reads_its_stretch_under_the_band_and_its_unit(pyt, tmp_path: Path,
                                                                                    monkeypatch) -> None:
    """Pro labels a stretch's ends with the band's own minimum and maximum and heads them "Value": a height layer
    drawn from 0 to 30 m showed "2,76304" to "30,1119" in the legend (visual check). The ends read the stretch,
    under the band's description in the product's record."""
    module, _layers, _counted = pyt
    monkeypatch.setattr(module.edge, "message", lambda kind, text: None)
    active = _BandMap()
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    raster = tmp_path / "lousa 2024.tif"
    raster.with_suffix(".json").write_text(json.dumps({"bands": {
        "cover": "canopy cover above 2 m, 0-1", "height": "canopy height, m"}}), encoding="utf-8")
    cover, height = module.edge.add_structure_layers(str(raster), "Lousã 2024")
    for layer, labels, values, heading in (
            (cover, ["0", "", "1"], [0.0, 0.5, 1.0], "Canopy cover above 2 m, 0-1"),
            (height, ["0", "", "30"], [0.0, 15.0, 30.0], "Canopy height, m")):
        colorizer = layer.definition.colorizer
        assert [item.label for item in colorizer.stretchClasses] == labels
        assert [item.value for item in colorizer.stretchClasses] == values
        assert colorizer.heading == heading and layer.written == [layer.definition]
    (other := tmp_path / "no record.tif").touch()  # without a record the heading stays Pro's own
    assert module.edge.add_structure_layers(str(other), "x")[1].definition.colorizer.heading == ""


def test_the_structure_layers_are_stretched_and_the_types_named(pyt, tmp_path: Path, monkeypatch) -> None:
    """Cover 0-1 and height 0-30 m on Pro's stretch; the type layer's colour map named with the typology's labels.

    Each band is added from its own path, ``<raster>\\<band>``: a MakeRasterLayer band layer held a function
    raster whose file Pro stored relative to the project's folder, and every cover and height layer was broken
    once the project was reopened from another folder (visual check)."""
    module, _layers, _counted = pyt
    shown: list = []
    monkeypatch.setattr(module.edge, "message", lambda kind, text: shown.append((kind, text)))

    def refused(*args: object, **kwargs: object) -> object:
        raise AssertionError("a band layer made by MakeRasterLayer does not survive the project's reopening")

    module.arcpy.management.MakeRasterLayer = refused
    active = _BandMap()
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    raster = tmp_path / "lousa_structure.tif"
    added = module.edge.add_structure_layers(str(raster), "Lousã 2024", visible=True)
    assert active.paths == [str(raster / "cover"), str(raster / "height")]
    assert [layer.name for layer in added] == ["Lousã 2024 cover", "Lousã 2024 height"]
    for layer, (low, high) in zip(added, ((0.0, 1.0), (0.0, 30.0)), strict=True):
        colorizer = layer.definition.colorizer
        assert layer.written == [layer.definition] and layer.visible is True
        assert (colorizer.stretchType, colorizer.statsType) == ("MinimumMaximum", "GlobalStats")
        assert (colorizer.stretchStats.min, colorizer.stretchStats.max) == (low, high)
        assert (colorizer.useCustomStretchMinMax, colorizer.customStretchMin, colorizer.customStretchMax) == (
            True, low, high)
    assert tools.STRETCHES == {"cover": (0.0, 1.0), "height": (0.0, 30.0)}

    class CIMRasterColorMapColorizer:  # how Pro draws a GeoTIFF with a colour table
        values = list(range(255))
        colors = [f"colour {i}" for i in range(255)]
        labels = [str(i) for i in range(255)]

    definition = types.SimpleNamespace(colorizer=CIMRasterColorMapColorizer())
    written: list[object] = []
    typed = types.SimpleNamespace(name=None, getDefinition=lambda version: definition, setDefinition=written.append)
    active = _Map(typed)
    monkeypatch.setattr(module.edge, "_active_map", lambda: active)
    raster.with_suffix(".json").write_text(json.dumps({"structure_type_names": {
        "0": "1: 2 m tall, 10% cover", "1": "2: 9 m tall, 60% cover", "2": "3: 18 m tall, 80% cover"}}),
        encoding="utf-8")
    assert module.edge.add_type_layer(str(raster), "Lousã 2024 type") is typed
    assert active.paths == [str(tmp_path / "lousa_structure_types.tif")] and typed.name == "Lousã 2024 type"
    assert written == [definition] and definition.colorizer.values == [0, 1, 2]
    assert definition.colorizer.labels == ["1: 2 m tall, 10% cover", "2: 9 m tall, 60% cover", "3: 18 m tall, 80% cover"]
    assert ("message", "Added layer: Lousã 2024 type.") in shown
