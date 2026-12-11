"""Toolbox tools 1.1 Plan a Study Area and 1.3 Add Local Point Clouds, without ArcGIS (T1)."""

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
    return load_helper(name, f"{name}_lidar_tools")


tools = _load("sfe_tools")
join = os.path.join  # the paths as the tools write them

PLAN = {"aoi": "C:/work/plans/lousa_plan_run/aoi.gpkg", "years": [2023, 2024],
        "output": "C:/work/plans/lousa_plan.gpkg", "grid_epsg": 25829}
LOCAL = {"workspace": "C:/work/ws", "name": "my-clouds", "folder": "D:/LiDAR/my clouds", "recursive": True,
         "crs_epsg": 25830, "year": 2023, "ground": "2", "exclude": "7, 12,18"}


def test_the_plan_tool_runs_data_plan_on_the_exported_area() -> None:
    (plan,) = tools.calls("1.1", PLAN)
    assert plan == ["data", "plan", "--aoi=C:/work/plans/lousa_plan_run/aoi.gpkg", "--years=2023,2024",
                    "--crs=EPSG:25829", "--output=C:/work/plans/lousa_plan.gpkg",
                    "--json-out=" + join("C:/work/plans/lousa_plan_run", "plan.json")]
    (plain,) = tools.calls("1.1", {**PLAN, "years": 2025, "grid_epsg": None})
    assert "--years=2025" in plain and not any(part.startswith("--crs") for part in plain)
    assert tools.tool_run_folder("1.1", PLAN) == "C:/work/plans/lousa_plan_run"
    with pytest.raises(tools.ToolError, match="must be a number"):
        tools.calls("1.1", {**PLAN, "years": ["2024"]})


def test_the_local_tool_runs_add_local_then_refreshes_the_provider_list() -> None:
    add, listed = tools.calls("1.3", LOCAL)
    run = join("C:/work/ws", "providers", "local-my-clouds_run")
    assert tools.tool_run_folder("1.3", LOCAL) == run
    assert add == ["data", "providers", "add-local", "my-clouds", "--folder=D:/LiDAR/my clouds", "--recursive",
                   "--crs=EPSG:25830", "--year=2023", "--ground=2", "--exclude=7,12,18",
                   "--json-out=" + join(run, "add-local.json")]
    assert listed == ["data", "providers", "list", "--json-out=" + join("C:/work/ws", "cache", "lists", "providers.json")]
    plain, _ = tools.calls("1.3", {**LOCAL, "recursive": False, "crs_epsg": None, "year": None, "exclude": "",
                                   "force": True})
    assert "--recursive" not in plain and plain[-1] == "--force" and "--exclude=" in plain
    assert not any(part.startswith(("--crs", "--year")) for part in plain)
    with pytest.raises(tools.ToolError, match="integers separated by commas"):
        tools.calls("1.3", {**LOCAL, "ground": "two"})


def test_the_plan_dialog_checks_its_values(tmp_path: Path) -> None:
    def messages(**changes):
        return {(name, level) for name, level, _text in tools.check("1.1", {**PLAN, **changes})}

    assert messages() == set()
    assert messages(study_area_crs=False) == {("study_area", "error")}
    assert messages(study_area_features=0) == {("study_area", "error")}
    assert messages(output="C:/work/plan.shp") == {("output", "error")}
    assert messages(output="C:/work/plans.gdb/plan") == {("output", "error")}
    assert messages(output="C:/Users/me/OneDrive - Org/plan.gpkg") == {("output", "warning")}
    existing = tmp_path / "plan.gpkg"
    existing.write_bytes(b"")
    assert messages(output=str(existing)) == {("output", "error")}
    assert messages(output=str(existing), overwrite=True) == set()
    assert messages(years=[]) == {("years", "error")}
    assert messages(grid_crs={"code": 4326, "projected": False, "unit": ""}) == {("grid_crs", "error")}
    assert messages(grid_crs={"code": 25829, "projected": True, "unit": "Meter"}) == set()


def test_the_local_dialog_checks_its_values(tmp_path: Path) -> None:
    folder = tmp_path / "clouds"
    (folder / "deep").mkdir(parents=True)
    (folder / "deep" / "tile.copc.laz").write_bytes(b"")
    base = {"name": "my-clouds", "folder": str(folder), "recursive": True, "ground": "2", "exclude": "7,18"}

    def messages(**changes):
        return {(name, level) for name, level, _text in tools.check("1.3", {**base, **changes})}

    assert messages() == set()
    assert messages(recursive=False) == {("folder", "error")}  # the only file is in a subfolder
    assert tools.holds_point_clouds(str(folder), True) and not tools.holds_point_clouds(str(folder), False)
    for wrong in ("ab", "My_Clouds", "x" * 41, "nuvens ç", "abc-", "-abc", "---"):
        assert messages(name=wrong) == {("name", "error")}, wrong
        with pytest.raises(tools.ToolError, match="start and end with a letter or digit"):
            tools.calls("1.3", {**LOCAL, "name": wrong})  # never a command line that cannot run
    assert messages(name="a--b") == set()
    assert messages(providers=["pt-dgt", "local-my-clouds"]) == {("name", "error")}
    assert messages(providers=["pt-dgt", "local-my-clouds"], overwrite=True) == set()
    assert messages(ground="2;3") == {("ground", "error")}
    assert messages(exclude="7,300") == {("exclude", "error")}
    assert messages(ground="2", exclude="2,7") == {("exclude", "error")}
    assert messages(exclude="") == set()
    assert messages(year=1950) == {("year", "error")}
    assert messages(crs={"code": 4326, "projected": False, "unit": ""}) == {("crs", "error")}
    texts = [text for _p, _l, text in tools.check("1.3", {**base, "recursive": False})]
    assert texts == [f"No LAS/LAZ file in {folder}."]


def test_defaults_that_follow_other_parameters() -> None:
    assert tools.derived_values("1.1", {}, {"study_area": "Lousã teste"}, "C:/ws") == {
        "output": join("C:/ws", "plans", "Lousã_teste_plan.gpkg")}
    assert tools.derived_values("1.1", {}, {"study_area": "x"}, None) == {} == tools.derived_values("1.1", {}, {}, "W")
    assert tools.derived_values("1.3", {"folder": "D:/PNOA LiDAR/La_Palma"}, {}, None) == {"name": "la-palma"}
    assert tools.derived_values("1.3", {"folder": ""}, {}, None) == {}
    assert tools.local_name("D:/LiDAR/ab") == "ab-clouds" and tools.local_name("D:/" + "y" * 60) == "y" * 40
    assert tools.local_name("D:/LiDAR/Ção") == "o-clouds" and tools.local_name("") == ""
    for folder in ("D:/-x-", "D:/__Las__", "D:/a", "D:/" + "z-" * 30):
        assert tools.NAME_PATTERN.match(tools.local_name(folder)), folder  # a default the dialog accepts


def test_the_name_rule_is_the_packages() -> None:
    from structure_from_embeddings.catalog.local import NAME_PATTERN

    assert tools.NAME_PATTERN.pattern == NAME_PATTERN.pattern


def test_the_class_list_rule_is_the_packages() -> None:
    """The dialog of 1.3 (``class_list``) and ``data providers add-local`` (``_class_numbers``) read a list of
    classes alike: the same classes, or both refuse it."""
    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.cli.provider_commands import _class_numbers

    for text in ("2", "7,18", " 7 , 12,18 ", "2,,9", "", ",", "0,255", "256", "-1", "a", "7;18", "7 18", "+3",
                 "1.0", "0x7", "٣"):
        try:
            package: list[int] | None = _class_numbers(text, "--ground")
        except ConfigError:
            package = None
        assert tools.class_list(text) == package, text


def test_the_dialogs_read_years_and_providers_from_the_list_caches(tmp_path: Path) -> None:
    lists = tmp_path / "cache" / "lists"
    lists.mkdir(parents=True)
    (lists / "years.json").write_text(json.dumps({"items": [2017, 2018, 2019]}), encoding="utf-8")
    (lists / "providers.json").write_text(json.dumps({"items": [{"id": "pt-dgt"}, {"id": "local-x"}]}),
                                          encoding="utf-8")
    defaults, values = tools.dialog_values("1.1", {"workspace": str(tmp_path)})
    assert values == {"years": (2017, 2018, 2019)} and defaults == {"years": 2019}
    assert tools.dialog_facts("1.3", str(tmp_path)) == {"providers": ["pt-dgt", "local-x"]}
    assert tools.dialog_facts("1.3", None) == {"providers": []} and tools.dialog_facts("1.1", str(tmp_path)) == {}
    old = 1e10
    assert [m[0] for m in tools.list_messages("1.1", str(tmp_path), now=old)] == ["years"]
    assert [m[0] for m in tools.list_messages("1.3", str(tmp_path), now=old)] == ["name"]
    assert tools.list_messages("1.3", str(tmp_path)) == []


def test_the_command_lines_of_both_tools_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T1: the argument lists of 1.3 and 1.1 run through the command line, offline."""
    pytest.importorskip("laspy")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from structure_from_embeddings.geo.area import reproject

    from .catalog.clouds import write_cloud

    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    workspace = tmp_path / "my workspace"
    assert CliRunner().invoke(app, ["config", "set", "--workspace", str(workspace)]).exit_code == 0
    folder = tmp_path / "Lousã clouds"
    for number in range(2):
        write_cloud(folder / "sub" / f"t{number}.laz", -6000.0 + 1000.0 * number, 46000.0)
    local = {"workspace": str(workspace), "name": tools.local_name(str(folder)), "folder": str(folder),
             "recursive": True, "crs_epsg": None, "year": None, "ground": "2", "exclude": "7,18"}
    for argv in tools.calls("1.3", local):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    assert "local-lous-clouds" in tools.dialog_facts("1.3", str(workspace))["providers"]
    added = json.loads(Path(tools.tool_run_folder("1.3", local), "add-local.json").read_text(encoding="utf-8"))
    assert Path(added["outputs"]["index"]).is_file()
    area = reproject(box(-7000.0, 45000.0, -3000.0, 47500.0), "EPSG:3763", "EPSG:4326")[0]
    aoi = tmp_path / "plans" / "lousa_plan_run" / "aoi.gpkg"
    aoi.parent.mkdir(parents=True)
    gpd.GeoDataFrame({"n": [1]}, geometry=[area], crs="EPSG:4326").to_file(aoi, layer="aoi", engine="pyogrio")
    plan = {"aoi": str(aoi), "years": [2024], "output": str(tmp_path / "plans" / "lousa_plan.gpkg"), "grid_epsg": None}
    for argv in tools.calls("1.1", plan):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    found = json.loads((tmp_path / "plans" / "lousa_plan_run" / "plan.json").read_text(encoding="utf-8"))
    assert "local-lous-clouds" in found["summary"][1] and found["summary"][0].endswith("grid EPSG:3763")
    assert set(gpd.read_file(plan["output"], layer="tiles")["name"]) == {"sub/t0.laz", "sub/t1.laz"}


@pytest.fixture
def pyt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The ``.pyt`` loaded with a stand-in for arcpy (no layer can be read)."""
    fake = types.ModuleType("arcpy")
    fake.env = types.SimpleNamespace(overwriteOutput=False)
    fake.ExecuteError = type("ExecuteError", (Exception,), {})

    def describe(value: str) -> object:
        raise OSError(f"{value} cannot be read here")

    fake.Describe = describe
    fake.management = types.SimpleNamespace(GetCount=lambda value: ["1"])
    monkeypatch.setitem(sys.modules, "arcpy", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SFE_PYTHON", sys.executable)
    monkeypatch.setenv("SFE_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    loader = importlib.machinery.SourceFileLoader("sfe_v1_toolbox_lidar", str(SHELL / "structure-from-embeddings.pyt"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    yield module
    sys.modules.pop("sfe_edge", None)


class _Parameter:
    def __init__(self, name: str, value: object) -> None:
        self.name, self.value = name, value
        self.values = value if isinstance(value, list) else None
        self.valueAsText = None if value is None else str(value)
        self.messages: list[tuple[str, str]] = []

    def setErrorMessage(self, text: str) -> None:  # noqa: N802 - the arcpy name
        self.messages.append(("error", text))

    def setWarningMessage(self, text: str) -> None:  # noqa: N802 - the arcpy name
        self.messages.append(("warning", text))


def test_the_dialogs_fill_the_defaults_that_follow_and_check_the_name(pyt, tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    lists = tmp_path / "ws" / "cache" / "lists"
    lists.mkdir(parents=True)
    (lists / "providers.json").write_text(json.dumps({"items": [{"id": "local-taken"}]}), encoding="utf-8")
    spec = tools.TOOLS["1.3"]
    values = {"name": None, "folder": str(tmp_path / "My Clouds"), "recursive": True, "crs": None, "year": None,
              "ground": "2", "exclude": "7,18"}
    parameters = [_Parameter(p.name, values.get(p.name)) for p in spec.parameters]
    by_name = {p.name: p for p in parameters}
    pyt._update(pyt.tools.TOOLS["1.3"], parameters)
    assert by_name["name"].value == "my-clouds"
    by_name["name"].altered = True  # a name the user typed is kept
    by_name["folder"].value = str(tmp_path / "Other")
    pyt._update(pyt.tools.TOOLS["1.3"], parameters)
    assert by_name["name"].value == "my-clouds"
    taken = [_Parameter(p.name, {**values, "name": "taken"}[p.name]) for p in spec.parameters]
    monkey_workspace = str(tmp_path / "ws")
    monkeypatch.setattr(pyt.runner, "saved_settings",
                        lambda environ=None: {"workspace": monkey_workspace, "python": sys.executable})
    pyt._validate(pyt.tools.TOOLS["1.3"], taken)
    named = next(p for p in taken if p.name == "name")
    assert named.messages and named.messages[0][0] == "error" and "local-taken exists" in named.messages[0][1]
    plan = pyt.tools.TOOLS["1.1"]
    parameters = [_Parameter(p.name, {"study_area": "C:/data/Lousa.gpkg", "years": [2024]}.get(p.name))
                  for p in plan.parameters]
    pyt._update(plan, parameters)
    assert parameters[2].value == join(monkey_workspace, "plans", "Lousa_plan.gpkg")
    assert pyt._derived(plan, parameters, {"output": None}, "output") == parameters[2].value  # filled at run time
    with pytest.raises(pyt.runner.RunnerError, match="Give the provider name"):
        pyt._derived(spec, [_Parameter(p.name, None) for p in spec.parameters], {"folder": None}, "name")
