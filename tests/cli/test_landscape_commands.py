"""``sfe data add --aoi``, ``sfe data build`` through the providers and ``sfe data propose`` (tools 1.2 and 1.4)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .helpers import plain

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")
pytest.importorskip("laspy")

from shapely.geometry import box  # noqa: E402

from structure_from_embeddings.lidar.blocks import GRID_RULE  # noqa: E402

from ..catalog.clouds import write_cloud  # noqa: E402
from ..lidar.scene import LEFT, SIDE, TOP, write_scene  # noqa: E402


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    folder = tmp_path / "ws"
    assert CliRunner().invoke(app, ["config", "set", "--workspace", str(folder), "--no-keep-point-clouds"]
                              ).exit_code == 0
    return folder


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def embedding_table(rows, cols, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"ae_00": np.asarray(rows) * 1.0, "te_000": np.asarray(cols) * 1.0})

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    return calls


def _layer(path: Path, shapes: dict[str, tuple[float, float, float, float]], crs: str = "EPSG:3763") -> Path:
    gpd.GeoDataFrame({"name": list(shapes)}, geometry=[box(*b) for b in shapes.values()], crs=crs).to_file(
        path, layer=path.stem, driver="GPKG", engine="pyogrio")
    return path


def _digests(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def _add_local(name: str, folder: Path) -> None:
    result = CliRunner().invoke(app, ["data", "providers", "add-local", name, "--folder", str(folder)])
    assert result.exit_code == 0, result.output


def test_a_polygon_landscape_is_added_and_built_from_local_point_clouds(
        tmp_path: Path, workspace: Path, fake_embeddings: list[dict]) -> None:
    clouds = tmp_path / "clouds"
    write_scene(clouds)
    before = _digests(clouds)
    _add_local("scene", clouds)
    aoi = _layer(tmp_path / "squares.gpkg", {"sq": (LEFT, TOP - SIDE, LEFT + SIDE, TOP)})
    # the footprints from the headers leave seams of 2 m between the tiles: the local entry still serves it all
    plan = CliRunner().invoke(app, ["data", "plan", "--aoi", str(aoi), "--output", str(tmp_path / "plan.gpkg")])
    assert plan.exit_code == 0 and "providers: local-scene 100% (survey local" in plan.output
    assert "uncovered 0%" in plan.output and "pt-dgt" not in plan.output
    registry, root, run = workspace / "landscapes.yaml", workspace / "landscapes", tmp_path / "run"
    added = CliRunner().invoke(app, ["data", "add", "--aoi", str(aoi), "--registry", str(registry),
                                     "--json-out", str(run / "add.json")])
    assert added.exit_code == 0, added.output
    result = json.loads((run / "add.json").read_text(encoding="utf-8"))
    assert result["landscapes"] == ["sq"] and result["outputs"] == {"registry": str(registry)}
    text = registry.read_text(encoding="utf-8")
    assert "sq: {" in text and "provider: local-scene" in text and 'survey: "local"' in text
    assert "year: 2023" in text and "year_from: index" in text and "POLYGON ((" in text
    again = CliRunner().invoke(app, ["data", "add", "--aoi", str(aoi), "--registry", str(registry)])
    assert again.exit_code == 0 and "0 landscape(s) added" in again.output
    assert registry.read_text(encoding="utf-8") == text

    argv = ["data", "build", "--registry", str(registry), "--data-root", str(root), "--names-from",
            str(run / "add.json"), "--json-out", str(run / "build.json")]
    built = CliRunner().invoke(app, argv)
    assert built.exit_code == 0, built.output
    table = pd.read_csv(root / "sq" / "table_40m.csv")
    assert len(table) == 169 and table["cell_id"].iloc[0] == "sq:r0:c0"
    assert {"height_p95", "cover_chm_2m", "n_all_8_16", "n_first_0_0p5", "ae_00", "te_000"} <= set(table.columns)
    assert table["height_p95"].max() == pytest.approx(12.0, abs=1e-3)
    record = json.loads((root / "sq" / "build.json").read_text(encoding="utf-8"))
    assert record["provider"] == "local-scene" and record["survey"] == "local" and record["status"] == "built"
    assert record["grid_rule"] == GRID_RULE and record["year"] == 2023
    assert record["year_source"] == "gps-time" and list(record["months"]) == ["2023-07"]
    assert record["cells"] == {"inside": 169, "with_targets": 169} and record["blocks"] == 4
    assert {tile["name"] for tile in record["tiles"]} == set(before) and all(t["sha256"] for t in record["tiles"])
    assert record["classes"]["kept"] == [2, 3, 4, 5]
    assert fake_embeddings[-1]["year"] == 2023 and fake_embeddings[-1]["crs"] == "EPSG:3763"
    status = gpd.read_file(root / "landscapes.gpkg", layer="landscapes")
    assert list(status["status"]) == ["built"] and list(status["months"]) == ["2023-07"]
    assert json.loads((run / "build.json").read_text(encoding="utf-8"))["outputs"] == {
        "status": str(root / "landscapes.gpkg")}
    assert _digests(clouds) == before  # local files are read in place, never changed
    # issue #93: the point clouds released, the rasters and the 10 m counts are kept all the same
    assert (root / "sq" / "mdt_2m.tif").is_file() and (root / "sq" / "targets" / "points_10m.npz").is_file()
    rerun = CliRunner().invoke(app, argv)
    assert rerun.exit_code == 0 and "table exists, skipped" in rerun.output
    forced = CliRunner().invoke(app, [*argv, "--force", "--keep-point-clouds"])
    assert forced.exit_code == 0, forced.output
    assert (root / "sq" / "mdt_2m.tif").is_file() and (root / "sq" / "mds_2m.tif").is_file()
    assert pd.read_csv(root / "sq" / "table_40m.csv").equals(table)


def test_a_landscape_across_two_local_folders_is_split(tmp_path: Path, workspace: Path,
                                                       fake_embeddings: list[dict]) -> None:
    west, east = tmp_path / "west", tmp_path / "east"
    for number in range(2):
        write_cloud(west / f"w{number}.laz", -10_000.0, 44_000.0 + 1000.0 * number, date=dt.date(2021, 5, 2))
        write_cloud(east / f"e{number}.laz", -9_000.0, 44_000.0 + 1000.0 * number, date=dt.date(2022, 9, 9))
    _add_local("west", west)
    _add_local("east", east)
    aoi = _layer(tmp_path / "wide.gpkg", {"wide": (-9_600.0, 44_200.0, -8_600.0, 45_200.0)})
    registry = workspace / "landscapes.yaml"
    added = CliRunner().invoke(app, ["data", "add", "--aoi", str(aoi), "--registry", str(registry)])
    assert added.exit_code == 0, added.output
    shown = plain(added.output)
    assert "wide crosses local-east and local-west: split into wide_local-east and wide_local-west" in shown
    text = registry.read_text(encoding="utf-8")
    assert "wide_local-east: {" in text and "year: 2022" in text and "wide_local-west: {" in text
    overlapping = _layer(tmp_path / "over.gpkg", {"over": (-9_800.0, 44_300.0, -9_200.0, 44_900.0)})
    clash = CliRunner().invoke(app, ["data", "add", "--aoi", str(overlapping), "--registry", str(registry)])
    assert clash.exit_code == 2 and "overlaps wide_local-west" in plain(clash.output)
    tiny = _layer(tmp_path / "tiny.gpkg", {"tiny": (-9_950.0, 45_500.0, -9_850.0, 45_600.0)})
    small = CliRunner().invoke(app, ["data", "add", "--aoi", str(tiny), "--registry", str(registry)])
    assert small.exit_code == 2 and "a landscape is 0.25 to 25 km2" in plain(small.output)


def test_data_add_checks_names_and_options(tmp_path: Path, workspace: Path) -> None:
    clouds = tmp_path / "clouds"
    write_cloud(clouds / "a.laz", -10_000.0, 44_000.0)
    _add_local("solo", clouds)
    registry = workspace / "landscapes.yaml"
    bad = _layer(tmp_path / "bad.gpkg", {"no good": (-9_900.0, 44_100.0, -9_300.0, 44_700.0)})
    refused = CliRunner().invoke(app, ["data", "add", "--aoi", str(bad), "--registry", str(registry)])
    assert refused.exit_code == 2 and "must be letters, digits, '_' or '-'" in plain(refused.output)
    named = CliRunner().invoke(app, ["data", "add", "whole", "--aoi", str(bad), "--registry", str(registry),
                                     "--year", "2020"])
    assert named.exit_code == 0, named.output
    assert "whole: {" in registry.read_text(encoding="utf-8") and "year_from: given" in registry.read_text(
        encoding="utf-8")
    both = CliRunner().invoke(app, ["data", "add", "x", "--aoi", str(bad), "--bbox", "1,2,3,4"])
    assert both.exit_code == 2 and "leave out --bbox" in plain(both.output)
    missing = CliRunner().invoke(app, ["data", "add", "x"])
    assert missing.exit_code == 2 and "give the landscape NAME and --year" in plain(missing.output)


def test_a_name_for_the_whole_layer_is_checked_as_the_names_of_a_field(tmp_path: Path, workspace: Path) -> None:
    """NAME becomes a folder of the data root: a space or a path in it is refused before anything is read."""
    clouds = tmp_path / "clouds"
    write_cloud(clouds / "a.laz", -10_000.0, 44_000.0)
    _add_local("solo", clouds)
    registry = workspace / "landscapes.yaml"
    layer = _layer(tmp_path / "one.gpkg", {"one": (-9_900.0, 44_100.0, -9_300.0, 44_700.0)})
    for name in ("bad name", "../outside", "x" * 65):
        refused = CliRunner().invoke(app, ["data", "add", name, "--aoi", str(layer), "--registry", str(registry)])
        assert refused.exit_code == 2, (name, refused.output)
        assert "the landscape NAME must be letters, digits, '_' or '-' (1 to 64 characters)" in plain(refused.output)
    assert not registry.exists()
    assert CliRunner().invoke(app, ["data", "add", "Whole_1", "--aoi", str(layer), "--registry",
                                    str(registry)]).exit_code == 0


def test_names_that_differ_only_in_case_are_refused(tmp_path: Path, workspace: Path) -> None:
    """On Windows 'Sq' and 'sq' are one folder: one landscape's cells would appear under two names."""
    clouds = tmp_path / "clouds"
    for i in range(2):
        write_cloud(clouds / f"t{i}.laz", -10_000.0 + 1000.0 * i, 44_000.0)
    _add_local("pair", clouds)
    registry = workspace / "landscapes.yaml"
    both = _layer(tmp_path / "both.gpkg", {"Sq": (-9_900.0, 44_100.0, -9_300.0, 44_700.0),
                                           "sq": (-8_900.0, 44_100.0, -8_300.0, 44_700.0)})
    refused = CliRunner().invoke(app, ["data", "add", "--aoi", str(both), "--registry", str(registry)])
    assert refused.exit_code == 2 and "must be unique, ignoring case" in plain(refused.output)
    assert "Sq, sq repeat" in plain(refused.output) and not registry.exists()
    first = _layer(tmp_path / "first.gpkg", {"Sq": (-9_900.0, 44_100.0, -9_300.0, 44_700.0)})
    assert CliRunner().invoke(app, ["data", "add", "--aoi", str(first), "--registry", str(registry)]).exit_code == 0
    text = registry.read_text(encoding="utf-8")
    second = _layer(tmp_path / "second.gpkg", {"sq": (-8_900.0, 44_100.0, -8_300.0, 44_700.0)})
    clash = CliRunner().invoke(app, ["data", "add", "--aoi", str(second), "--registry", str(registry)])
    assert clash.exit_code == 2 and "landscape sq differs from Sq only in case" in plain(clash.output)
    assert registry.read_text(encoding="utf-8") == text
    again = CliRunner().invoke(app, ["data", "add", "--aoi", str(first), "--registry", str(registry)])
    assert again.exit_code == 0 and "0 landscape(s) added" in again.output  # the same name is still kept
    boxed = CliRunner().invoke(app, ["data", "add", "sq", "--bbox", "-7.2,39.9,-7.1,40.0", "--year", "2022",
                                     "--registry", str(registry)])  # the box path reads the same registry
    assert boxed.exit_code == 2 and "landscape sq differs from Sq only in case" in plain(boxed.output)
    assert registry.read_text(encoding="utf-8") == text


def test_the_same_polygon_written_another_way_is_the_same_landscape(tmp_path: Path, workspace: Path) -> None:
    """ArcGIS Pro exports a square as a one-part MULTIPOLYGON with its rings turned the other way: rerunning 1.4
    from Pro on a landscape a terminal registered keeps it; a moved square is still refused (validation B11)."""
    from shapely.geometry import MultiPolygon, Polygon

    clouds = tmp_path / "clouds"
    write_cloud(clouds / "t0.laz", -10_000.0, 44_000.0)
    _add_local("one", clouds)
    registry = workspace / "landscapes.yaml"
    first = _layer(tmp_path / "first.gpkg", {"sq": (-9_900.0, 44_100.0, -9_300.0, 44_700.0)})
    assert CliRunner().invoke(app, ["data", "add", "--aoi", str(first), "--registry", str(registry)]).exit_code == 0
    text = registry.read_text(encoding="utf-8")
    turned = Polygon([(-9_900.0, 44_100.0), (-9_900.0, 44_700.0), (-9_300.0, 44_700.0), (-9_300.0, 44_100.0)])
    pro = tmp_path / "aoi.gpkg"
    gpd.GeoDataFrame({"name": ["sq"]}, geometry=[MultiPolygon([turned])], crs="EPSG:3763").to_file(
        pro, layer="aoi", driver="GPKG", engine="pyogrio")
    again = CliRunner().invoke(app, ["data", "add", "--aoi", str(pro), "--registry", str(registry)])
    assert again.exit_code == 0, again.output
    assert "0 landscape(s) added" in again.output and registry.read_text(encoding="utf-8") == text
    moved = _layer(tmp_path / "moved.gpkg", {"sq": (-9_880.0, 44_100.0, -9_280.0, 44_700.0)})
    refused = CliRunner().invoke(app, ["data", "add", "--aoi", str(moved), "--registry", str(registry)])
    assert refused.exit_code == 2 and "registered already" in plain(refused.output)


def test_a_box_landscape_built_from_the_providers_needs_an_account_where_one_is_needed(
        tmp_path: Path, workspace: Path) -> None:
    registry = tmp_path / "boxes.yaml"
    registry.write_text("landscapes:\n  inland: {label: Inland, year: 2024, bbox: [-8.20, 39.70, -8.18, 39.72]}\n",
                        encoding="utf-8")
    result = CliRunner().invoke(app, ["data", "build", "--registry", str(registry), "--data-root",
                                      str(tmp_path / "data"), "--from-providers"])
    assert result.exit_code == 2, result.output
    assert "No account for pt-dgt: run 0.2 Manage Accounts" in plain(result.output)


def test_propose_never_returns_a_square_across_two_surveys(tmp_path: Path, workspace: Path) -> None:
    """Two adjacent local folders: each square lies wholly in one, never across the line where they meet."""
    west, east = tmp_path / "west", tmp_path / "east"
    for i in range(2):  # folders 2 km wide, x -10 to -8 km and -8 to -6 km, flown in two years
        for j in range(4):
            write_cloud(west / f"w{i}{j}.laz", -10_000.0 + 1000.0 * i, 44_000.0 + 1000.0 * j,
                        date=dt.date(2021, 5, 2))
            write_cloud(east / f"e{i}{j}.laz", -8_000.0 + 1000.0 * i, 44_000.0 + 1000.0 * j,
                        date=dt.date(2022, 9, 9))
    _add_local("west", west)
    _add_local("east", east)
    aoi = _layer(tmp_path / "study.gpkg", {"study": (-10_000.0, 44_000.0, -6_000.0, 48_000.0)})
    out = tmp_path / "proposed.gpkg"

    def propose(n: str, size: str) -> list[str]:
        return ["data", "propose", "--aoi", str(aoi), "--n", n, "--size-km", size, "--seed", "7", "--output",
                str(out)]

    # 2.4 km is wider than either folder: a square fits only across the two, so none is proposed
    wide = CliRunner().invoke(app, propose("3", "2.4"))
    assert wide.exit_code == 3 and "No survey covers a full square of 2.4 km" in plain(wide.output)
    fitted = CliRunner().invoke(app, propose("6", "0.8"))
    assert fitted.exit_code == 0, fitted.output
    squares = gpd.read_file(out, layer="landscapes")
    assert len(squares) >= 2 and set(squares["provider"]) == {"local-west", "local-east"}
    folders = {"local-west": box(-10_000.0, 44_000.0, -8_000.0, 48_000.0),
               "local-east": box(-8_000.0, 44_000.0, -6_000.0, 48_000.0)}
    for provider, year, geometry in zip(squares["provider"], squares["year"], squares.geometry, strict=True):
        assert folders[provider].buffer(0.01).contains(geometry), (provider, geometry.bounds)
        assert year == {"local-west": 2021, "local-east": 2022}[provider]


def test_propose_draws_lattice_squares_inside_one_survey(tmp_path: Path, workspace: Path) -> None:
    clouds = tmp_path / "clouds"
    for i in range(3):
        for j in range(3):
            write_cloud(clouds / f"t{i}{j}.laz", -10_000.0 + 1000.0 * i, 44_000.0 + 1000.0 * j,
                        date=dt.date(2022, 6, 1))
    _add_local("grid", clouds)
    aoi = _layer(tmp_path / "study.gpkg", {"study": (-10_000.0, 44_000.0, -7_000.0, 47_000.0)})
    out = tmp_path / "proposed.gpkg"
    def propose(n: str = "3", size: str = "0.8", *extra: str) -> list[str]:
        return ["data", "propose", "--aoi", str(aoi), "--n", n, "--size-km", size, "--seed", "7", "--output",
                str(out), "--json-out", str(tmp_path / "propose.json"), *extra]

    argv = propose()
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    squares = gpd.read_file(out, layer="landscapes")
    assert list(squares["name"]) == ["study_01", "study_02", "study_03"]
    assert set(squares["provider"]) == {"local-grid"} and set(squares["year"]) == {2022}
    for geometry in squares.geometry:
        west, south, east, north = geometry.bounds
        assert east - west == pytest.approx(800.0) and north - south == pytest.approx(800.0)
        assert west % 40 == pytest.approx(0.0) and north % 40 == pytest.approx(0.0)
        assert box(-10_000.0, 44_000.0, -7_000.0, 47_000.0).contains(geometry)
    for i, a in enumerate(squares.geometry):
        for b in list(squares.geometry)[i + 1:]:
            assert a.distance(b) >= 1000.0
    assert CliRunner().invoke(app, argv).exit_code == 0
    assert gpd.read_file(out, layer="landscapes").geometry.equals(squares.geometry)  # the seed fixes the draw
    too_big = CliRunner().invoke(app, propose("3", "5.0"))
    assert too_big.exit_code == 3 and "No survey covers a full square of 5 km" in plain(too_big.output)
    odd = CliRunner().invoke(app, propose("3", "0.5"))
    assert odd.exit_code == 2 and "not a multiple of 0.04 km" in plain(odd.output)
    # a forest layer: only its western half is forest, so every square lies there
    forest = tmp_path / "forest.gpkg"
    gpd.GeoDataFrame({"kind": ["P", "X"]}, geometry=[box(-10_000.0, 44_000.0, -8_500.0, 47_000.0),
                                                     box(-8_500.0, 44_000.0, -7_000.0, 47_000.0)],
                     crs="EPSG:3763").to_file(forest, layer="forest", driver="GPKG", engine="pyogrio")
    table = tmp_path / "forest.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\nX,none\n", encoding="utf-8")
    woods = CliRunner().invoke(app, propose("2", "0.8", "--forest", str(forest), "--forest-field", "kind",
                                            "--forest-table", str(table), "--min-forest", "0.9"))
    assert woods.exit_code == 0, woods.output
    kept = gpd.read_file(out, layer="landscapes")
    assert len(kept) >= 1 and all(g.bounds[2] <= -8_500.0 + 1e-6 for g in kept.geometry)
    assert set(kept["forest_share"]) == {1.0}
    partial = CliRunner().invoke(app, propose("12"))
    assert partial.exit_code == 0 and "Only" in partial.output and "of 12 landscapes fit the coverage" in partial.output
    half = CliRunner().invoke(app, propose("3", "0.8", "--forest", str(forest)))
    assert half.exit_code == 2 and "go together" in plain(half.output)
    # the toolbox exports every study area as aoi.gpkg: the names come from --prefix, the layer's own name
    named = CliRunner().invoke(app, propose("2", "0.8", "--prefix", "Serra da Lousã"))
    assert named.exit_code == 0, named.output
    assert list(gpd.read_file(out, layer="landscapes")["name"]) == ["serra_da_lous_01", "serra_da_lous_02"]
