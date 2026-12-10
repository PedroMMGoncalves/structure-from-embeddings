"""``sfe map forest-table`` and ``sfe figures map-sheet``: the readable products through the command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.methods.hazard import GROUPS

gpd = pytest.importorskip("geopandas")
pytest.importorskip("rasterio")
pytest.importorskip("matplotlib")

from shapely.geometry import box  # noqa: E402

from ..figures.test_sheet import hazard_product  # noqa: E402


def _invoke(*argv: str) -> object:
    return CliRunner().invoke(app, list(argv))


def _stands(path: Path) -> Path:
    rows = [("P", box(500_000, 4_500_000, 502_000, 4_501_000)), ("E", box(502_000, 4_500_000, 503_000, 4_501_000))]
    gpd.GeoDataFrame({"kind": [v for v, _ in rows]}, geometry=[g for _, g in rows], crs="EPSG:32629").to_file(
        path, layer="stands", driver="GPKG", engine="pyogrio")
    return path


def test_forest_table_writes_the_table_its_result_and_its_manifest(tmp_path: Path) -> None:
    forest = _stands(tmp_path / "stands.gpkg")
    aoi = tmp_path / "area.gpkg"
    gpd.GeoDataFrame({"n": [1]}, geometry=[box(501_000, 4_500_000, 503_000, 4_501_000)], crs="EPSG:32629").to_file(
        aoi, layer="lousa", driver="GPKG", engine="pyogrio")
    table = tmp_path / "mappings" / "stands_kind.csv"
    result = _invoke("map", "forest-table", "--forest", str(forest), "--forest-layer", "stands", "--forest-field", "kind",
                     "--aoi", str(aoi), "--output", str(table), "--json-out", str(tmp_path / "run" / "table.json"))
    assert result.exit_code == 0, result.output
    assert "2 values of kind in stands inside lousa: 200 ha" in result.output
    assert "2 values to fill with one of: " + ", ".join([*sorted(GROUPS), "none"]) in result.output
    rows = table.read_text(encoding="utf-8-sig").splitlines()
    assert {row.split(",")[0] for row in rows[-2:]} == {"P", "E"}  # half of P and all of E lie inside: 100 ha each
    assert all(abs(float(row.split(",")[1]) - 100.0) < 0.2 for row in rows[-2:])
    assert "# study area: lousa" in rows
    payload = json.loads((tmp_path / "run" / "table.json").read_text(encoding="utf-8"))
    assert payload["command"] == "map forest-table" and payload["outputs"] == {"table": str(table)}
    manifest = json.loads((tmp_path / "mappings" / "stands_kind.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "map forest-table" and manifest["config"]["aoi_layer"] == "lousa"
    assert {"forest", "aoi"} <= set(manifest["inputs"])


def test_forest_table_refusals(tmp_path: Path) -> None:
    forest = _stands(tmp_path / "stands.gpkg")
    missing = _invoke("map", "forest-table", "--forest", str(forest), "--forest-field", "type", "--output",
                      str(tmp_path / "t.csv"))
    assert missing.exit_code == 2 and "Field type not found in stands" in missing.output
    wrong = _invoke("map", "forest-table", "--forest", str(forest), "--forest-field", "kind", "--output",
                    str(tmp_path / "t.xlsx"))
    assert wrong.exit_code == 2 and "ending in .csv" in wrong.output
    far = tmp_path / "far.gpkg"
    gpd.GeoDataFrame({"n": [1]}, geometry=[box(0, 0, 1000, 1000)], crs="EPSG:32629").to_file(
        far, layer="far", driver="GPKG", engine="pyogrio")
    outside = _invoke("map", "forest-table", "--forest", str(forest), "--forest-field", "kind", "--aoi", str(far),
                      "--output", str(tmp_path / "t.csv"))
    assert outside.exit_code == 3 and "No forest polygon intersects the study area" in outside.output
    assert not (tmp_path / "t.csv").exists()


def test_forest_table_still_runs_the_old_field_option_with_a_note(tmp_path: Path) -> None:
    forest = _stands(tmp_path / "stands.gpkg")
    for spelling in (["--field", "kind"], ["--field=kind"]):
        table = tmp_path / f"t{len(spelling)}.csv"
        result = _invoke("map", "forest-table", "--forest", str(forest), *spelling, "--output", str(table))
        assert result.exit_code == 0, result.output
        assert "--field is deprecated; use --forest-field" in result.output
        assert "2 values of kind in stands: 300 ha" in result.output and table.is_file()


def test_map_sheet_writes_the_pdf_and_the_png_with_the_limits(tmp_path: Path) -> None:
    hazard = hazard_product(tmp_path)
    result = _invoke("figures", "map-sheet", "--map", str(hazard), "--json-out", str(tmp_path / "run" / "sheet.json"))
    assert result.exit_code == 0, result.output
    pdf, png = tmp_path / "lousa_sheet.pdf", tmp_path / "lousa_sheet.png"
    assert pdf.read_bytes().startswith(b"%PDF") and png.is_file()
    payload = json.loads((tmp_path / "run" / "sheet.json").read_text(encoding="utf-8"))
    sidecar = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["outputs"] == {"sheet": str(pdf), "png": str(png)} and payload["limits"] == sidecar["limits"]
    assert payload["summary"][0] == "Structural fire hazard, Lousã teste, 2024: 5 classes, 400 ha with a class"
    manifest = json.loads((tmp_path / "lousa_sheet.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "figures map-sheet" and {"map", "sidecar"} <= set(manifest["inputs"])
    titled = _invoke("figures", "map-sheet", "--map", str(hazard), "--title", "Lousã, 2024",
                     "--output", str(tmp_path / "out" / "named.pdf"))
    assert titled.exit_code == 0 and (tmp_path / "out" / "named.png").is_file()


def test_map_sheet_refusals_exit_2(tmp_path: Path) -> None:
    hazard = hazard_product(tmp_path)
    lonely = tmp_path / "lonely.tif"
    lonely.write_bytes(hazard.read_bytes())
    result = _invoke("figures", "map-sheet", "--map", str(lonely))
    assert result.exit_code == 2 and "has no sidecar: the sheet needs the product record" in result.output
    long_title = _invoke("figures", "map-sheet", "--map", str(hazard), "--title", "x" * 81)
    assert long_title.exit_code == 2 and "at most 80" in long_title.output
    png = _invoke("figures", "map-sheet", "--map", str(hazard), "--output", str(tmp_path / "s.png"))
    assert png.exit_code == 2 and not (tmp_path / "lousa_sheet.pdf").exists()
