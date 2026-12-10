"""``sfe data providers list | show | add-local`` and ``sfe data plan`` (tools 1.1 and 1.3), offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .helpers import plain

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")
pytest.importorskip("laspy")

from shapely.geometry import box  # noqa: E402

from ..catalog.clouds import write_cloud  # noqa: E402

X0, Y0 = -6000.0, 46000.0  # EPSG:3763, inside mainland Portugal


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A user settings folder of its own, with a workspace set as tool 0.1 sets it."""
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    folder = tmp_path / "ws"
    assert CliRunner().invoke(app, ["config", "set", "--workspace", str(folder)]).exit_code == 0
    return folder


def _area(tmp_path: Path, bounds: tuple[float, float, float, float], name: str, crs: str = "EPSG:4326") -> Path:
    path = tmp_path / f"{name}.gpkg"
    gpd.GeoDataFrame({"name": [name]}, geometry=[box(*bounds)], crs=crs).to_file(path, layer=name, driver="GPKG",
                                                                                  engine="pyogrio")
    return path


def _clouds(tmp_path: Path) -> Path:
    folder = tmp_path / "my clouds"
    for number in range(3):
        write_cloud(folder / f"t{number}.laz", X0 + 1000.0 * number, Y0)
    return folder


def test_the_providers_list_and_show(tmp_path: Path, workspace: Path) -> None:
    out = tmp_path / "lists" / "providers.json"
    result = CliRunner().invoke(app, ["data", "providers", "list", "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    assert "pt-dgt" in result.output and "not verified online" in result.output
    listed = json.loads(out.read_text(encoding="utf-8"))
    assert listed["command"] == "data providers list" and listed["status"] == "success"
    assert [item["id"] for item in listed["items"]][-1] == "pt-dgt"  # the national survey has the lowest priority
    item = next(item for item in listed["items"] if item["id"] == "es-navarra")
    assert item["surveys"] == [{"id": "2017", "years": [2017, 2017], "index": "file"},
                               {"id": "2024", "years": [2024, 2024], "index": "file"}]
    assert listed["summary"] == ["5 providers: 5 shipped, 0 of the user, 0 local", "0 verified online"]
    shown = CliRunner().invoke(app, ["data", "providers", "show", "pt-dgt", "--json-out", str(tmp_path / "s.json")])
    assert shown.exit_code == 0, shown.output
    assert "survey national 2024-2025: stac index, listed by a request" in plain(shown.output)
    item = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["items"][0]
    assert item["tiles_offline"] == {"national": False} and item["classification"]["exclude"] == [7, 18]
    unknown = CliRunner().invoke(app, ["data", "providers", "show", "xx-none"])
    assert unknown.exit_code == 2 and "no provider 'xx-none'" in plain(unknown.output)


def test_add_local_writes_the_entry_and_its_footprints(tmp_path: Path, workspace: Path) -> None:
    folder = _clouds(tmp_path)
    out = tmp_path / "run" / "add-local.json"
    argv = ["data", "providers", "add-local", "my-clouds", "--folder", str(folder), "--recursive",
            "--ground", "2", "--exclude", "7,12,18", "--json-out", str(out)]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    entry = workspace / "providers" / "local-my-clouds.yaml"
    result_json = json.loads(out.read_text(encoding="utf-8"))
    assert result_json["outputs"] == {"entry": str(entry), "index": str(entry.with_name("local-my-clouds_index.gpkg"))}
    assert result_json["summary"][0].startswith("local-my-clouds: 3 files, 1,200 points, 3.00 km2")
    footprints = gpd.read_file(entry.with_name("local-my-clouds_index.gpkg"), layer="tiles")
    assert list(footprints["name"]) == ["t0.laz", "t1.laz", "t2.laz"] and footprints.crs.to_epsg() == 3763
    listed = CliRunner().invoke(app, ["data", "providers", "list"])
    assert "local-my-clouds" in listed.output.splitlines()[0]  # local entries come first
    again = CliRunner().invoke(app, argv)
    assert again.exit_code == 2 and "give --force to replace it" in plain(again.output)
    assert CliRunner().invoke(app, [*argv, "--force"]).exit_code == 0
    wrong = CliRunner().invoke(app, ["data", "providers", "add-local", "x2", "--folder", str(folder),
                                     "--exclude", "7;18"])
    assert wrong.exit_code == 2 and "--exclude must be whole numbers" in plain(wrong.output)
    empty = tmp_path / "empty"
    empty.mkdir()
    none = CliRunner().invoke(app, ["data", "providers", "add-local", "none", "--folder", str(empty)])
    assert none.exit_code == 2 and "No LAS/LAZ file in" in plain(none.output)


def test_add_local_needs_a_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    result = CliRunner().invoke(app, ["data", "providers", "add-local", "abc", "--folder", str(tmp_path)])
    assert result.exit_code == 2 and "no workspace is set" in plain(result.output)


def test_a_plan_of_a_portuguese_area_with_local_clouds_and_sea(tmp_path: Path, workspace: Path) -> None:
    assert CliRunner().invoke(app, ["data", "providers", "add-local", "my-clouds", "--folder",
                                    str(_clouds(tmp_path))]).exit_code == 0
    from structure_from_embeddings.geo.area import reproject

    clouds = reproject(box(X0 - 1000.0, Y0 - 1000.0, X0 + 4000.0, Y0 + 2000.0), "EPSG:3763", "EPSG:4326")[0]
    aoi = _area(tmp_path, clouds.bounds, "lousa")
    output = tmp_path / "plans" / "lousa_plan.gpkg"
    out = tmp_path / "lousa_plan_run" / "plan.json"
    result = CliRunner().invoke(app, ["data", "plan", "--aoi", str(aoi), "--years", "2023,2024", "--output",
                                      str(output), "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    found = json.loads(out.read_text(encoding="utf-8"))
    assert found["outputs"] == {"plan": str(output)} and len(found["summary"]) <= 6
    assert found["summary"][0].startswith("lousa: ") and found["summary"][0].endswith("grid EPSG:3763")
    assert "local-my-clouds 20%" in found["summary"][1] and "pt-dgt 80%" in found["summary"][1]
    assert "local: 3 files" in found["summary"][2] and "pt-dgt from the nominal size" in found["summary"][2]
    assert found["summary"][3] == "embeddings: 2023, 2024, from AlphaEarth and TESSERA"
    parts = gpd.read_file(output, layer="parts")
    assert set(parts["provider"]) == {"local-my-clouds", "pt-dgt"} and parts.crs.to_epsg() == 3763
    assert parts["share"].sum() == pytest.approx(1.0, abs=1e-6)
    tiles = gpd.read_file(output, layer="tiles")
    assert sorted(tiles["name"]) == ["t0.laz", "t1.laz", "t2.laz"] and set(tiles["year"]) == {2023}
    assert gpd.read_file(output, layer="uncovered").empty
    assert sorted(p.name for p in output.parent.iterdir()) == ["lousa_plan.gpkg"]  # no part file left
    coast = _area(tmp_path, (-9.50, 38.68, -9.40, 38.75), "coast")  # partly at sea
    result = CliRunner().invoke(app, ["data", "plan", "--aoi", str(coast), "--output", str(tmp_path / "coast.gpkg"),
                                      "--json-out", str(tmp_path / "coast.json")])
    assert result.exit_code == 0, result.output
    warnings = json.loads((tmp_path / "coast.json").read_text(encoding="utf-8"))["warnings"]
    assert warnings and warnings[0].startswith("No provider covers ") and "add local point clouds" in warnings[0]
    uncovered = gpd.read_file(tmp_path / "coast.gpkg", layer="uncovered")
    assert list(uncovered["cause"]) == ["no provider"] and 0.1 < uncovered["share"].sum() < 0.5


def test_a_plan_lists_the_shipped_tiles_and_their_gaps(tmp_path: Path, workspace: Path) -> None:
    aoi = _area(tmp_path, (-1.70, 42.78, -1.60, 42.85), "pamplona")
    output = tmp_path / "pamplona.gpkg"
    result = CliRunner().invoke(app, ["data", "plan", "--aoi", str(aoi), "--output", str(output), "--crs",
                                      "EPSG:25830"])
    assert result.exit_code == 0, result.output
    text = plain(result.output)
    assert "es-navarra 100% (2024)" in text and "tiles listed" in text and "size still to be measured" in text
    tiles = gpd.read_file(output, layer="tiles")
    assert len(tiles) > 60 and set(tiles["year"]) == {2024} and set(tiles["provider"]) == {"es-navarra"}
    assert tiles["MB"].isna().all()  # no size in the list and no nominal size yet
    parts = gpd.read_file(output, layer="parts")
    assert list(parts["years"]) == ["2024"] and parts.crs.to_epsg() == 25830


def test_a_plan_refuses_a_year_without_embeddings_and_a_bad_crs(tmp_path: Path, workspace: Path) -> None:
    aoi = _area(tmp_path, (-8.25, 40.05, -8.15, 40.12), "lousa")
    result = CliRunner().invoke(app, ["data", "plan", "--aoi", str(aoi), "--years", "2026", "--output",
                                      str(tmp_path / "p.gpkg")])
    assert result.exit_code == 2 and "Year 2026 has no embeddings; available: 2017-2025" in plain(result.output)
    result = CliRunner().invoke(app, ["data", "plan", "--aoi", str(aoi), "--crs", "EPSG:4326", "--output",
                                      str(tmp_path / "p.gpkg")])
    assert result.exit_code == 2 and "projected" in plain(result.output)
    assert not (tmp_path / "p.gpkg").exists()


def test_config_check_lists_the_providers_and_reports_a_broken_entry(tmp_path: Path, workspace: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.base import machine

    monkeypatch.setattr(machine, "gpu_facts", lambda: {"torch": None, "cuda": False, "gpu": None, "memory_gb": None})
    out = tmp_path / "status.json"
    assert CliRunner().invoke(app, ["config", "check", "--json-out", str(out)]).exit_code == 0
    rows = {row["name"]: row for row in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert rows["LiDAR providers"]["state"] == "ok" and rows["LiDAR providers"]["value"].startswith("5: ")
    (workspace / "providers").mkdir(parents=True, exist_ok=True)
    (workspace / "providers" / "broken.yaml").write_text("schema: 1\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "check", "--json-out", str(out)])
    assert result.exit_code == 2
    rows = {row["name"]: row for row in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert rows["LiDAR providers"]["state"] == "error" and "broken.yaml" in rows["LiDAR providers"]["value"]
