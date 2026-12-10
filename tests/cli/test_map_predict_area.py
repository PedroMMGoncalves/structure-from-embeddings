"""``sfe map predict --aoi``: a study area on its grid, the same cells as a box, the limits and the cap."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.maps.geotiff import NODATA
from structure_from_embeddings.maps.limits import LIMIT_TEXTS, UNTESTED

from .helpers import plain

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from shapely.geometry import box  # noqa: E402

BOX = (-8.10, 40.00, -8.09, 40.01)


@pytest.fixture
def cell_embeddings(data, monkeypatch):
    """Embeddings that depend only on where a cell is, so that a cell gets the same values in any request."""
    features = embedding_columns(data)
    calls: list[dict] = []

    def embedding_table(rows, cols, *, left, top, n_rows, n_cols, year, crs, cell_m=40.0):
        calls.append({"rows": len(rows), "n_rows": n_rows, "n_cols": n_cols, "crs": crs, "year": year})
        x = left + (np.asarray(cols) + 0.5) * cell_m
        y = top - (np.asarray(rows) + 0.5) * cell_m
        import pandas as pd

        values = {name: np.sin(x / (300.0 + 70 * i)) + np.cos(y / (410.0 + 50 * i)) for i, name in enumerate(features)}
        table = pd.DataFrame(values)
        table.iloc[0] = np.nan  # the first cell asked for has no embeddings
        return table

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    return calls


@pytest.fixture
def model_file(data_root, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("model")
    registry = folder / "landscapes.yaml"
    registry.write_text(
        "landscapes:\n"
        "  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n",
        encoding="utf-8",
    )
    path = folder / "ridge.joblib"
    result = CliRunner().invoke(app, ["map", "train", "--output", str(path), "--model", "ridge",
                                      "--registry", str(registry), "--data-root", str(data_root)])
    assert result.exit_code == 0, result.output
    return path


def _aoi(tmp_path: Path, geometry, crs: str = "EPSG:4326", name: str = "lousa") -> Path:
    path = tmp_path / f"{name}.gpkg"
    gpd.GeoDataFrame({"name": [name]}, geometry=[geometry], crs=crs).to_file(
        path, layer=name, driver="GPKG", engine="pyogrio")
    return path


def _predict(*arguments: str) -> object:
    return CliRunner().invoke(app, ["map", "predict", "--year", "2023", *arguments])


def test_an_area_gives_the_cells_of_the_same_box(tmp_path, model_file, cell_embeddings, monkeypatch, data) -> None:
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    aoi = _aoi(tmp_path, box(*BOX))
    by_box = tmp_path / "box.tif"
    by_area = tmp_path / "area.tif"
    ok = _predict("--bbox", ",".join(str(v) for v in BOX), "--output", str(by_box), "--model-file", str(model_file))
    assert ok.exit_code == 0, ok.output
    ok = _predict("--aoi", str(aoi), "--crs", "EPSG:3763", "--output", str(by_area), "--model-file", str(model_file),
                  "--json-out", str(tmp_path / "area_run" / "predict.json"))
    assert ok.exit_code == 0, ok.output
    with rasterio.open(by_box) as first, rasterio.open(by_area) as second:
        assert first.transform == second.transform and first.shape == second.shape and first.crs == second.crs
        assert first.descriptions == second.descriptions
        a, b = first.read(), second.read()
        tags = second.tags()
    inside = b[0] != NODATA
    assert 0.8 * inside.size < inside.sum() < inside.size
    # the box run has its own first cell without embeddings: compare the cells both runs predicted
    both = inside & (a[0] != NODATA)
    assert both.sum() == inside.sum() - (0 if a[0][inside].min() != NODATA else 1)
    np.testing.assert_array_equal(a[:, both], b[:, both])
    assert (b[:, ~inside] == NODATA).all()
    assert tags["LIMITS_1"] == LIMIT_TEXTS["L1"] and tags["LIMITS_2"] == UNTESTED
    sidecar = json.loads(by_area.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["limits"] == [LIMIT_TEXTS["L1"], UNTESTED] and sidecar["test"] is None
    assert sidecar["area"]["cells_inside"] == int(inside.sum()) + 1  # one inside cell has no embeddings
    assert sidecar["cells_without_embeddings"] == 1
    assert sidecar["cells_outside_area"] == inside.size - sidecar["area"]["cells_inside"]
    assert "bbox_wgs84" not in sidecar and sidecar["crs"] == "EPSG:3763"
    assert sum(e["columns"] for e in sidecar["embeddings"]) == len(embedding_columns(data))  # named on the sheet
    with rasterio.open(by_area.with_name("area_types.tif")) as types:
        assert types.tags()["LIMITS_2"] == UNTESTED and "TYPOLOGY" not in types.tags()  # a model file has none
    result = json.loads((tmp_path / "area_run" / "predict.json").read_text(encoding="utf-8"))
    assert result["command"] == "map predict" and result["status"] == "success"
    assert {"map", "sidecar", "types"} <= set(result["outputs"]) and len(result["summary"]) <= 6
    assert UNTESTED in result["warnings"] and result["limits"] == sidecar["limits"] and result["test"] is None
    manifest = json.loads((tmp_path / "area.manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["aoi"] == str(aoi) and manifest["config"]["crs"] == "EPSG:3763"
    assert manifest["config"]["crs_rule"] == "given" and UNTESTED in manifest["warnings"]
    assert "aoi" in manifest["inputs"]
    # the embeddings are read for the grid, only the cells inside are predicted
    assert cell_embeddings[-1]["rows"] == sidecar["area"]["cells_inside"]


def test_the_crs_of_an_area_follows_the_providers_else_the_utm_zone(tmp_path, model_file, cell_embeddings,
                                                                     monkeypatch) -> None:
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    output = tmp_path / "served.tif"
    ok = _predict("--aoi", str(_aoi(tmp_path, box(*BOX))), "--output", str(output), "--model-file", str(model_file))
    assert ok.exit_code == 0, ok.output
    with rasterio.open(output) as written:
        assert written.crs.to_epsg() == 3763  # the grid CRS of pt-dgt, the provider of the whole area
        assert written.transform.c % 40 == 0 and written.transform.f % 40 == 0
    assert cell_embeddings[-1]["crs"] == "EPSG:3763"
    assert "warning: " + UNTESTED in ok.output
    manifest = json.loads((tmp_path / "served.manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["crs_rule"] == "auto: the grid CRS of pt-dgt, the provider with the largest share"
    at_sea = tmp_path / "sea.tif"  # no provider covers the open sea: the UTM zone of the centre
    sea = _aoi(tmp_path, box(-10.60, 39.40, -10.59, 39.41), name="sea")
    ok = _predict("--aoi", str(sea), "--output", str(at_sea), "--model-file", str(model_file))
    assert ok.exit_code == 0, ok.output
    with rasterio.open(at_sea) as written:
        assert written.crs.to_epsg() == 32629
    manifest = json.loads((tmp_path / "sea.manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["crs_rule"] == "auto: the UTM zone (WGS 84) of the area's centre"


def test_one_place_is_given_and_refusals_exit_2(tmp_path, model_file, cell_embeddings) -> None:
    common = ["--model-file", str(model_file)]
    neither = _predict("--output", str(tmp_path / "x.tif"), *common)
    assert neither.exit_code == 2 and "--bbox or --aoi" in neither.output
    aoi = _aoi(tmp_path, box(*BOX))
    both = _predict("--bbox", ",".join(str(v) for v in BOX), "--aoi", str(aoi), "--output", str(tmp_path / "x.tif"),
                    *common)
    assert both.exit_code == 2
    degrees = _predict("--aoi", str(aoi), "--crs", "EPSG:4326", "--output", str(tmp_path / "x.tif"), *common)
    assert degrees.exit_code == 2 and "projected" in degrees.output
    tiny = _aoi(tmp_path, box(-8.1, 40.0, -8.09999, 40.00001), name="tiny")
    assert _predict("--aoi", str(tiny), "--output", str(tmp_path / "t.tif"), *common).exit_code == 2
    late = CliRunner().invoke(app, ["map", "predict", "--year", "2026", "--aoi", str(aoi), "--output",
                                    str(tmp_path / "late.tif"), *common])
    assert late.exit_code == 2 and "Year 2026 has no embeddings; available: 2017-2025" in plain(late.output)
    assert not cell_embeddings  # every refusal came before any read


def test_an_area_above_the_old_cap_is_mapped_tile_by_tile(tmp_path, model_file, cell_embeddings, monkeypatch) -> None:
    """B1 refused a grid above 500 km2; B3 maps it one 10 km tile at a time, each read bounded by its tile."""
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    big = _aoi(tmp_path, box(-8.6, 40.0, -8.3, 40.3), name="big")  # about 25 x 33 km: an 860 km2 grid
    ok = _predict("--aoi", str(big), "--output", str(tmp_path / "big.tif"), "--model-file", str(model_file),
                  "--json-out", str(tmp_path / "big_run" / "predict.json"))
    assert ok.exit_code == 0, ok.output
    sidecar = json.loads((tmp_path / "big.json").read_text(encoding="utf-8"))
    assert sidecar["area"]["grid"]["rows"] * sidecar["area"]["grid"]["cols"] * 0.0016 > 500  # above the old cap
    with rasterio.open(tmp_path / "big.tif") as written:
        rows, cols = np.nonzero(written.read(1) != NODATA)
        x = written.transform.c + (cols + 0.5) * 40.0
        y = written.transform.f - (rows + 0.5) * 40.0
    squares = {(int(a), int(b)) for a, b in zip(np.floor(x / 10_000), np.floor(y / 10_000), strict=True)}
    assert len(squares) > 9 and len(cell_embeddings) == len(squares)  # one read per 10 km square of the lattice
    assert all(call["n_rows"] <= 250 and call["n_cols"] <= 250 for call in cell_embeddings)
    assert sum(call["rows"] for call in cell_embeddings) == sidecar["area"]["cells_inside"]
    summary = json.loads((tmp_path / "big_run" / "predict.json").read_text(encoding="utf-8"))["summary"]
    tiles = f"{len(squares)} tile(s) of 10 km: {len(squares)} read, 0 from the embedding cache, 0 kept from an earlier run"
    assert tiles in summary


def test_a_box_with_crs_auto_follows_the_providers(tmp_path, model_file, cell_embeddings, monkeypatch) -> None:
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    output = tmp_path / "auto.tif"
    ok = _predict("--bbox", ",".join(str(v) for v in BOX), "--crs", "auto", "--output", str(output),
                  "--model-file", str(model_file), "--json-out", str(tmp_path / "run" / "predict.json"))
    assert ok.exit_code == 0, ok.output
    assert cell_embeddings[-1]["crs"] == "EPSG:3763"
    ok = _predict("--bbox", "-10.60,39.40,-10.59,39.41", "--crs", "auto", "--output", str(tmp_path / "sea.tif"),
                  "--model-file", str(model_file))
    assert ok.exit_code == 0, ok.output
    assert cell_embeddings[-1]["crs"] == "EPSG:32629"  # at sea no provider: the UTM zone
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert "limits" not in sidecar  # the box product keeps its sidecar of 0.3
    assert json.loads((tmp_path / "run" / "predict.json").read_text(encoding="utf-8"))["outputs"]["map"] == str(output)


def test_an_area_map_then_its_hazard_map(tmp_path, model_file, cell_embeddings, monkeypatch) -> None:
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    aoi = _aoi(tmp_path, box(*BOX).buffer(-0.002))
    mapped = tmp_path / "lousa_structure.tif"
    assert _predict("--aoi", str(aoi), "--output", str(mapped), "--model-file", str(model_file)).exit_code == 0
    forest = tmp_path / "stands.gpkg"
    gpd.GeoDataFrame({"kind": ["P", "M"]}, geometry=[box(-8.2, 39.9, -8.095, 40.1), box(-8.095, 39.9, -8.0, 40.1)],
                     crs="EPSG:4326").to_file(forest, layer="stands", driver="GPKG", engine="pyogrio")
    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\n", encoding="utf-8")
    hazard = tmp_path / "lousa.tif"
    ok = CliRunner().invoke(app, ["map", "hazard", "--structure", str(mapped), "--forest", str(forest),
                                  "--forest-field", "kind", "--forest-table", str(table), "--output", str(hazard),
                                  "--json-out", str(tmp_path / "lousa_run" / "hazard.json")])
    assert ok.exit_code == 0, ok.output
    with rasterio.open(mapped) as source:
        inside = source.read(1) != NODATA
    with rasterio.open(hazard) as source:
        classes = source.read(1)
        assert source.crs.to_epsg() == 3763 and source.tags()["LIMITS_4"] == UNTESTED
    assert (classes[~inside] == 255).all()  # outside the area: no data
    assert set(np.unique(classes[inside])) <= {0, 1, 2, 3, 4} and (classes[inside] == 0).any()
    sidecar = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["area"]["layer"] == "lousa" and sidecar["year"] == 2023
    assert sidecar["unmapped"][0]["value"] == "M" and len(sidecar["limits"]) == 5


def test_the_hazard_tool_command_lines_run_end_to_end(tmp_path, model_file, cell_embeddings, monkeypatch) -> None:
    """T1: the argument lists of toolbox tool 3.3 run through the command line and give its outputs."""
    import importlib.util

    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    shell = Path(__file__).resolve().parents[2] / "shells" / "arcgis" / "sfe_tools"
    spec = importlib.util.spec_from_file_location("sfe_tools_round_trip", shell / "__init__.py",
                                                  submodule_search_locations=[str(shell)])
    tools = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tools)  # dataclasses look their module up
    spec.loader.exec_module(tools)
    forest = tmp_path / "stands.gpkg"
    gpd.GeoDataFrame({"kind": ["P"]}, geometry=[box(-8.2, 39.9, -8.0, 40.1)], crs="EPSG:4326").to_file(
        forest, layer="stands", driver="GPKG", engine="pyogrio")
    table = tmp_path / "my table.csv"
    table.write_text("value,hazard_type\nP,eucalypt\n", encoding="utf-8")
    output = tmp_path / "maps" / "lousa hazard.tif"
    values = {"aoi": str(_aoi(tmp_path, box(*BOX))), "year": 2023, "model": str(model_file), "forest": str(forest),
              "forest_layer": "stands", "forest_field": "kind", "table": str(table), "output": str(output),
              "cover_cut": 0.55, "height_cut": 9.0, "grid_epsg": 3763, "sheet": True,
              "title": tools.hazard_title("Lousã teste", 2023)}
    for argv in tools.calls("3.3", values):
        result = CliRunner().invoke(app, argv)
        assert result.exit_code == 0, (argv, result.output)
    run = Path(tools.run_folder(str(output)))
    predicted = json.loads((run / "predict.json").read_text(encoding="utf-8"))
    hazard = json.loads((run / "hazard.json").read_text(encoding="utf-8"))
    assert Path(predicted["outputs"]["map"]) == output.with_name("lousa hazard_structure.tif")
    assert Path(hazard["outputs"]["map"]) == output and len(hazard["limits"]) == 5
    sheet = json.loads((run / "sheet.json").read_text(encoding="utf-8"))  # the sheet tick (B9)
    assert Path(sheet["outputs"]["sheet"]) == output.with_name("lousa hazard_sheet.pdf")
    assert Path(sheet["outputs"]["png"]).is_file() and sheet["limits"] == hazard["limits"]
    assert sheet["summary"][0].startswith("Structural fire hazard, Lousã teste, 2023: 5 classes")
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["cover_cut"] == 0.55 and sidecar["height_cut"] == 9.0 and sidecar["crs"] == "EPSG:3763"


def test_the_memory_of_one_pass_follows_the_measured_rate() -> None:
    from structure_from_embeddings.geo.area import Grid
    from structure_from_embeddings.maps.predict import memory_gb

    municipality = Grid(0.0, 0.0, 456, 594, "EPSG:32629")  # the measured 300 km2 area: a 433 km2 grid
    assert 8.0 < memory_gb(municipality) < 9.5  # measured: 8.6 GB
    tile = Grid(0.0, 0.0, 250, 250, "EPSG:32629")  # one tile of 10 km, the most a study area holds in memory
    assert 2.0 < memory_gb(tile) < 2.5


def test_a_run_folder_resumes_refuses_other_values_and_restarts(tmp_path, model_file, cell_embeddings,
                                                                 monkeypatch) -> None:
    """T19 through the command line: the 3.3 rerun after a cancel keeps the finished structure map."""
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    aoi = _aoi(tmp_path, box(*BOX))
    run = tmp_path / "lousa_run"
    output = tmp_path / "lousa_structure.tif"

    def predict(*extra: str, year: str = "2023") -> object:
        return CliRunner().invoke(app, ["--run-dir", str(run), "--progress", "events", "map", "predict", "--aoi",
                                        str(aoi), "--year", year, "--output", str(output), "--model-file",
                                        str(model_file), "--json-out", str(run / "predict.json"), *extra])

    first = predict()
    assert first.exit_code == 0, first.output
    phases = [json.loads(line[6:]) for line in first.output.splitlines() if line.startswith("@@sfe ")]
    progress = [(e["phase"], e["done"], e["total"]) for e in phases if e["event"] == "progress"]
    assert [step for step in progress if step[0] == "structure map"] == [("structure map", i, 4) for i in range(5)]
    assert [step for step in progress if step[0] == "tiles"] == [("tiles", 0, 1), ("tiles", 1, 1)]  # one tile
    assert {"map", "sidecar", "types"} <= {e["key"] for e in phases if e["event"] == "output"}
    reads = len(cell_embeddings)
    (run / "predict.json").unlink()
    again = predict()
    assert again.exit_code == 0, again.output
    assert len(cell_embeddings) == reads  # nothing was read or predicted again
    assert "finished in an earlier run with the same values" in again.output
    assert json.loads((run / "predict.json").read_text(encoding="utf-8"))["outputs"]["map"] == str(output)
    other = predict(year="2022")
    assert other.exit_code == 2 and "other values of year" in plain(other.output)
    restarted = predict("--force", year="2022")
    assert restarted.exit_code == 0 and len(cell_embeddings) == reads + 1
    made = output.read_bytes()
    with output.open("r+b") as handle:  # an output changed since: made again, from the tiles kept in the run folder
        handle.seek(200)
        handle.write(b"\x00\x01\x02")
    remade = predict(year="2022")
    assert remade.exit_code == 0 and len(cell_embeddings) == reads + 1, remade.output
    assert output.read_bytes() == made and "0 read, 0 from the embedding cache, 1 kept" in remade.output
    stamps = json.loads((run / "request.json").read_text(encoding="utf-8"))["commands"]["map predict"]["stamps"]
    assert stamps["year"] == 2022 and len(stamps["model_file sha256"]) == 64 and "area cells" in stamps
    forest = tmp_path / "stands.gpkg"

    def export(kind: str) -> bytes:  # as tool 3.3 exports a filtered layer at each run
        forest.unlink(missing_ok=True)
        gpd.GeoDataFrame({"kind": [kind]}, geometry=[box(-8.2, 39.9, -8.0, 40.1)], crs="EPSG:4326").to_file(
            forest, layer="stands", driver="GPKG", engine="pyogrio")
        return forest.read_bytes()

    first_export = export("P")
    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\n", encoding="utf-8")
    hazard = ["--run-dir", str(run), "map", "hazard", "--structure", str(output), "--forest", str(forest),
              "--forest-field", "kind", "--forest-table", str(table), "--output", str(tmp_path / "lousa.tif")]
    assert CliRunner().invoke(app, hazard).exit_code == 0
    stamps = json.loads((run / "request.json").read_text(encoding="utf-8"))["commands"]["map hazard"]["stamps"]
    assert stamps["forest features"].startswith("features:") and "forest sha256" not in stamps
    kept = CliRunner().invoke(app, hazard)
    assert kept.exit_code == 0 and "finished in an earlier run" in kept.output
    time.sleep(1.1)  # a GeoPackage records when it was written: a new export has other bytes
    assert export("P") != first_export
    again = CliRunner().invoke(app, hazard)  # the same features: the finished map is kept
    assert again.exit_code == 0 and "finished in an earlier run" in again.output, again.output
    table.write_text("value,hazard_type\nP,eucalypt\n", encoding="utf-8")
    changed = CliRunner().invoke(app, hazard)
    assert changed.exit_code == 2 and "forest_table sha256" in plain(changed.output)
    (run / "cancel.request").write_text("{}", encoding="utf-8")
    cancelled = CliRunner().invoke(app, [*hazard, "--force"])
    assert cancelled.exit_code == 5 and not (run / "cancel.request").exists()
    assert not list(tmp_path.glob("*.part"))


def test_a_shapefile_whose_attributes_change_is_not_replayed(tmp_path, model_file, cell_embeddings,
                                                              monkeypatch) -> None:
    """The forest types of a shapefile live in its .dbf: an edit of them alone is another request."""
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    structure_map = tmp_path / "lousa_structure.tif"
    assert _predict("--aoi", str(_aoi(tmp_path, box(*BOX))), "--output", str(structure_map), "--model-file",
                    str(model_file)).exit_code == 0
    forest = tmp_path / "stands.shp"

    def stands(kind: str) -> None:
        gpd.GeoDataFrame({"kind": [kind]}, geometry=[box(-8.2, 39.9, -8.0, 40.1)], crs="EPSG:4326").to_file(
            forest, driver="ESRI Shapefile", engine="pyogrio")

    stands("P")
    shapes = forest.read_bytes()
    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\nE,eucalypt\n", encoding="utf-8")
    run = tmp_path / "lousa_run"
    hazard = ["--run-dir", str(run), "map", "hazard", "--structure", str(structure_map), "--forest", str(forest),
              "--forest-field", "kind", "--forest-table", str(table), "--output", str(tmp_path / "lousa.tif")]
    first = CliRunner().invoke(app, hazard)
    assert first.exit_code == 0, first.output
    cells = json.loads((tmp_path / "lousa.json").read_text(encoding="utf-8"))["hazard_type_cells"]
    assert cells["maritime_pine"] > 0 and cells["eucalypt"] == 0
    stands("E")
    assert forest.read_bytes() == shapes  # the geometry file alone is unchanged
    changed = CliRunner().invoke(app, hazard)
    assert changed.exit_code == 2 and "forest features" in plain(changed.output), changed.output
    again = CliRunner().invoke(app, [*hazard, "--force"])
    assert again.exit_code == 0 and "finished in an earlier run" not in again.output
    cells = json.loads((tmp_path / "lousa.json").read_text(encoding="utf-8"))["hazard_type_cells"]
    assert cells["maritime_pine"] == 0 and cells["eucalypt"] > 0  # made again from the edited attributes
