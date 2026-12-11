"""What the full run of the toolbox inside ArcGIS Pro 3.8.1 found, without ArcGIS (toolbox trial, 10 Dec 2026)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import sys
import textwrap
import types
from pathlib import Path

import pytest

from .toolbox_helpers import SHELL, load_helper

tools = load_helper("sfe_tools")
runner = load_helper("sfe_runner")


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
    loader = importlib.machinery.SourceFileLoader("sfe_v1_toolbox_trial", str(SHELL / "structure-from-embeddings.pyt"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    yield module
    sys.modules.pop("sfe_edge", None)


class _Layer(types.SimpleNamespace):
    def supports(self, what: str) -> bool:
        return what == "DATASOURCE" and getattr(self, "dataSource", None) is not None


class _Map:
    """An active map: added layers go to the bottom, as Pro puts a raster under the feature layers."""

    def __init__(self, *layers: _Layer) -> None:
        self.layers = list(layers)

    def addDataFromPath(self, path: str) -> _Layer:  # noqa: N802 - the arcpy name
        layer = _Layer(name=Path(path).stem, dataSource=path, visible=True)
        self.layers.append(layer)
        return layer

    def listLayers(self) -> list[_Layer]:  # noqa: N802 - the arcpy name
        return list(self.layers)

    def removeLayer(self, layer: _Layer) -> None:  # noqa: N802 - the arcpy name
        self.layers.remove(layer)

    def moveLayer(self, reference: _Layer, moved: _Layer, where: str) -> None:  # noqa: N802 - the arcpy name
        assert where == "BEFORE"
        self.layers.remove(moved)
        self.layers.insert(self.layers.index(reference), moved)


class _ProParameter:
    """A dialog parameter as Pro keeps it: a value set by the toolbox marks it altered, as a typed one."""

    def __init__(self, name: str, value: object) -> None:
        self.name, self._value, self.altered = name, value, False
        self.values = value if isinstance(value, list) else None
        self.enabled = True
        self.filter = types.SimpleNamespace(list=[])
        self.messages: list[tuple[str, str]] = []

    @property
    def value(self) -> object:
        return self._value

    @value.setter
    def value(self, given: object) -> None:
        self._value, self.altered = given, True

    @property
    def valueAsText(self) -> str | None:  # noqa: N802 - the arcpy name
        return None if self._value is None else str(self._value)


def test_a_notebook_s_matplotlib_backend_does_not_reach_the_commands() -> None:  # finding 1
    """A notebook opened in Pro sets MPLBACKEND to its inline backend; inherited, every map command ended in an
    internal error, as the package's matplotlib cannot import it."""
    env = runner.child_environment({"PATH": "x", "MPLBACKEND": "module://matplotlib_inline.backend_inline"})
    assert "MPLBACKEND" not in env and env["PATH"] == "x"


def test_a_rerun_releases_the_rasters_it_replaces_before_it_runs(pyt, tmp_path: Path, monkeypatch) -> None:
    """Finding 2: a rerun of 3.3 removed the hazard layer only after the run, and the hidden cover and height
    layers of <name>_structure.tif not at all; Pro held the file and the rerun failed. Every raster of the run
    is released from the map before it starts."""
    output = str(tmp_path / "maps" / "lousa.tif")
    structure = str(tmp_path / "maps" / "lousa_structure.tif")
    keep = _Layer(name="roads", dataSource=str(tmp_path / "roads.gpkg" / "main.roads"))
    active = _Map(keep, _Layer(name="old cover", dataSource=str(Path(structure, "cover")), visible=False),
                  _Layer(name="old height", dataSource=str(Path(structure, "height")), visible=False),
                  _Layer(name="old hazard", dataSource=output))
    order: list[object] = []
    monkeypatch.setattr(pyt.edge, "_active_map", lambda: active)
    monkeypatch.setattr(pyt.edge, "message", lambda kind, text: None)
    monkeypatch.setattr(pyt.edge, "layer_name", lambda value: "lousa")
    monkeypatch.setattr(pyt, "_prepare", lambda spec, parameters, output_name: (
        {"output": output, "year": 2024, "model": "m", "forest_field": None, "table": None, "cover_cut": 0.5,
         "height_cut": 8.0, "grid_crs": None, "overwrite": False, "sheet": False},
        types.SimpleNamespace(python=sys.executable, threads=1), str(tmp_path / "run")))
    monkeypatch.setattr(pyt, "_export_area", lambda value, run_dir: "aoi.gpkg")
    monkeypatch.setattr(pyt, "_forest_source", lambda value, run_dir: (None, None))
    monkeypatch.setattr(pyt, "_run", lambda *args, **kwargs: order.append([layer.name for layer in active.layers]))
    monkeypatch.setattr(pyt.edge, "add_structure_layers", lambda raster, prefix: order.append(("bands", raster)))
    monkeypatch.setattr(pyt.edge, "add_hazard_layer", lambda raster, name: order.append(("hazard", raster)))
    spec = tools.TOOLS["3.3"]
    parameters = [_ProParameter(p.name, None) for p in spec.parameters]
    pyt._hazard_map(spec, parameters)
    assert order == [["roads"], ("bands", structure), ("hazard", output)]  # nothing of the run drawn while it runs


def test_a_locked_output_is_an_input_problem_that_names_it(tmp_path: Path, monkeypatch) -> None:  # finding 2
    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.base.files import atomic_path

    target = tmp_path / "lousa.tif"

    def refuse(self: Path, other: Path) -> Path:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(Path, "replace", refuse)
    with (pytest.raises(ConfigError, match=r"lousa\.tif is in use by another program .*remove its layers"),
          atomic_path(target) as part):
        part.write_bytes(b"map")
    assert not (tmp_path / "lousa.tif.part").exists()


def test_the_main_of_a_geopackage_layer_stays_out_of_derived_names(pyt) -> None:  # finding 3
    """Pro names a GeoPackage layer main.<layer>: main.lousa_centro_plan.gpkg, landscapes main_lousa_centro_01
    and the title "Structural fire hazard, main.lousa_mapa, 2025" came of it."""
    assert tools.without_schema("main.lousa_centro") == "lousa_centro"
    assert tools.without_schema("Main.Serra da Lousã") == "Serra da Lousã"
    assert tools.without_schema("mainland") == "mainland" and tools.without_schema("main.") == "main."
    assert pyt.edge.layer_name(types.SimpleNamespace(name="main.lousa_mapa")) == "lousa_mapa"
    assert pyt.edge.layer_name("C:/data/main.areas.shp") == "areas"
    assert tools.split_catalog_path("C:\\d\\x.gpkg\\main.roads") == ("C:\\d\\x.gpkg", "roads")


def test_a_failure_shows_its_cause_not_the_warnings_before_it(tmp_path: Path) -> None:  # finding 6
    """A note the registry logs came first among the lines of a failure, and Pro showed it as the run's error
    instead of the refusal under it. A warning shows once, as a warning, however many commands repeat it."""
    child = tmp_path / "child.py"
    child.write_text(textwrap.dedent("""
        import json, sys
        argv = sys.argv[1:]
        print('@@sfe {"event": "warning", "message": "1 pair(s) of landscapes have grids closer than 500 m"}')
        print("warning: the echoed warning")
        if "--fail" in argv:
            print("landscape b overlaps a: move or shrink it")
            sys.exit(2)
        out = [a.split("=", 1)[1] for a in argv if a.startswith("--json-out=")][0]
        json.dump({"summary": [], "outputs": {}}, open(out, "w"))
    """), encoding="utf-8")
    shown: list[tuple[str, str]] = []
    run_dir = tmp_path / "run"
    outcome = runner.run_calls([["first", f"--json-out={run_dir / 'a.json'}"], ["second", "--fail", "--json-out=b"]],
                               [sys.executable, str(child)], lambda kind, text: shown.append((kind, text)),
                               run_dir=run_dir, env=runner.child_environment())
    assert outcome.code == 2 and outcome.tail == ["landscape b overlaps a: move or shrink it"]
    assert shown.count(("warning", "1 pair(s) of landscapes have grids closer than 500 m")) == 1
    closing = runner.final_messages(outcome)
    assert closing[:2] == [("error", "Input or configuration problem (exit 2)"),
                           ("error", "landscape b overlaps a: move or shrink it")]


def test_a_logged_warning_is_a_warning_event_in_events_mode(capsys) -> None:  # finding 6
    from structure_from_embeddings.base.jobs import close_job, open_job

    open_job(None, events=True)
    try:
        logging.getLogger("structure_from_embeddings.data.landscapes").warning("grids closer than %g m", 500.0)
        logging.getLogger("structure_from_embeddings.data.landscapes").error("an error")
    finally:
        close_job()
    out, err = capsys.readouterr()
    assert '@@sfe {"event": "warning", "message": "grids closer than 500 m"}' in out
    assert "grids closer" not in err and "an error" in err
    assert not [h for h in logging.getLogger("structure_from_embeddings").handlers
                if type(h).__name__ == "_WarningEvents"]


def test_a_default_follows_its_inputs_until_the_user_types_one(pyt, tmp_path: Path) -> None:  # finding 7
    """Pro marks a value the toolbox sets as altered, so 1.2's default output stayed on the first study area."""
    spec = tools.TOOLS["1.3"]
    values = {"name": None, "folder": str(tmp_path / "My Clouds"), "recursive": True, "crs": None, "year": None,
              "ground": "2", "exclude": "7,18"}
    parameters = [_ProParameter(p.name, values.get(p.name)) for p in spec.parameters]
    by_name = {p.name: p for p in parameters}
    pyt._update(spec, parameters)
    assert by_name["name"].value == "my-clouds" and by_name["name"].altered
    by_name["folder"].value = str(tmp_path / "Other")
    pyt._update(spec, parameters)
    assert by_name["name"].value == "other"  # the filled value follows the folder
    by_name["name"].value = "mine"  # typed
    by_name["folder"].value = str(tmp_path / "Third")
    pyt._update(spec, parameters)
    assert by_name["name"].value == "mine"


def test_added_layers_go_on_top_with_a_name_no_other_layer_has(pyt, tmp_path: Path, monkeypatch) -> None:
    """Findings 8 and 9: Pro put the rasters under a filled forest layer, which hid them, and two runs of 1.2
    with different outputs gave two layers of one name."""
    forest = _Layer(name="forest", dataSource=str(tmp_path / "cos.gpkg" / "main.cos"))
    active = _Map(forest)
    monkeypatch.setattr(pyt.edge, "_active_map", lambda: active)
    monkeypatch.setattr(pyt.edge, "message", lambda kind, text: None)
    monkeypatch.setattr(pyt.arcpy.management, "BuildRasterAttributeTable", lambda raster, mode: None, raising=False)
    monkeypatch.setattr(pyt.edge, "_label_colormap", lambda layer, legend, numbered=True: True)
    hazard = tmp_path / "lousa.tif"
    pyt.edge.add_hazard_layer(str(hazard), "lousa 2024 structural fire hazard")
    assert [layer.name for layer in active.layers] == ["lousa 2024 structural fire hazard", "forest"]
    first = tmp_path / "a_proposed.gpkg"
    second = tmp_path / "b_proposed.gpkg"
    pyt.edge.add_vector_layers(str(first), (("landscapes", "lousa proposed landscapes"),))
    pyt.edge.add_vector_layers(str(second), (("landscapes", "lousa proposed landscapes"),))
    names = [layer.name for layer in active.layers]
    assert "lousa proposed landscapes" in names and "lousa proposed landscapes (2)" in names
    pyt.edge.add_vector_layers(str(second), (("landscapes", "lousa proposed landscapes"),))  # a rerun replaces
    assert sorted(layer.name for layer in active.layers if "proposed" in layer.name) == [
        "lousa proposed landscapes", "lousa proposed landscapes (2)"]


def test_the_1_2_squares_keep_away_from_the_workspace_s_landscapes() -> None:  # finding 5
    values = {"aoi": "C:/ws/proposals/a_run/aoi.gpkg", "n": 3, "size_km": 1.0, "seed": 1, "prefix": "a",
              "forest": None, "forest_layer": None, "forest_field": None, "table": None, "min_forest": 0.5,
              "output": "C:/ws/proposals/a_proposed.gpkg", "workspace": "C:/ws"}
    (propose,) = tools.calls("1.2", values)
    assert "--registry=" + str(Path("C:/ws") / tools.REGISTRY_FILE).replace("/", "\\") in [
        a.replace("/", "\\") for a in propose]
    assert any(a.startswith("--data-root=") for a in propose)
    (without,) = tools.calls("1.2", {**values, "workspace": None})
    assert not any(a.startswith("--registry=") for a in without)


def test_a_download_estimate_counts_the_tiles_a_square_meets() -> None:  # finding 10
    """1.2 counted a square's own area: three squares were estimated at 0.7 GB and took 3.46 GB."""
    from shapely.geometry import box

    from structure_from_embeddings.data.propose import _tiled_m2

    provider = types.SimpleNamespace(tile={"size_m": [1000, 1000]}, crs="EPSG:3763")
    assert _tiled_m2(provider, box(0.0, 0.0, 2000.0, 2000.0), "EPSG:3763") == 4e6  # on the tile lines
    assert _tiled_m2(provider, box(40.0, 40.0, 2040.0, 2040.0), "EPSG:3763") == 9e6  # off them: nine tiles
    assert _tiled_m2(types.SimpleNamespace(tile={}, crs="EPSG:3763"), box(0, 0, 500, 500), "EPSG:3763") == 250_000


def test_the_texts_the_trial_flagged() -> None:  # finding 11
    from structure_from_embeddings.cli.map_update_commands import _years
    from structure_from_embeddings.data.landscapes import Landscape, _basis
    from structure_from_embeddings.maps.test import range_lines

    assert _years(1) == "1 year" and _years(7) == "7 years"
    a = Landscape("a", "a", 2024, (-8.2, 40.0, -8.19, 40.01))
    b = Landscape("b", "b", 2024, (-8.18, 40.0, -8.17, 40.01))
    assert _basis(a, b, None) == "boxes"
    stats = {"min": -0.05, "max": 0.77, "median": 0.6}
    lines = range_lines({"landscapes": ["a", "b", "c"], "rmse": {"height": stats}, "r2": {"height": stats},
                          "types": {}})
    assert "R2 -0.05 to 0.77 (median 0.60)" in lines[1]
    assert runner.header(3) == "Data problem"  # "rerun to resume" does not help an unusable input


def test_the_help_files_survive_pro_rewriting_them() -> None:  # finding 12
    """Pro rewrites the .pyt.xml files when it opens the toolbox: they are written as Pro writes them, and what
    it adds (its date stamp, the values of the user's lists as an expression) is undone for the test."""
    written = tools.metadata_files()["structure-from-embeddings.Accounts.pyt.xml"]
    assert written.startswith('<?xml version="1.0"?>\n<metadata xml:lang="en">\n\t<Esri>')
    rewritten = written.replace(
        "\t\t<SyncOnce>TRUE</SyncOnce>\n\t</Esri>",
        "\t\t<SyncOnce>TRUE</SyncOnce>\n\t\t<ModDate>20261210</ModDate><ModTime>132828</ModTime></Esri>").replace(
        'expression="action"', 'expression="Show state | Save and test | Test | Remove"')
    assert rewritten != written and tools.as_written(rewritten) == written
    toolbox = tools.metadata_files()["structure-from-embeddings.pyt.xml"]
    assert "<resTitle>structure-from-embeddings</resTitle>" in toolbox and "<toolsets/>" not in toolbox
