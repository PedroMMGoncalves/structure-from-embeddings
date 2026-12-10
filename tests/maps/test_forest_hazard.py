"""The hazard map with the forest types of any polygon layer (T14) and its limits (T21)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.data.forest import ready_made_tables
from structure_from_embeddings.maps.geotiff import write_geotiff
from structure_from_embeddings.maps.limits import LIMIT_TEXTS, UNTESTED

from .conftest import LEFT, N_SIDE, TOP

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from structure_from_embeddings.maps.cos_hazard import hazard_map  # noqa: E402
from structure_from_embeddings.maps.forest_hazard import (  # noqa: E402
    FOREST_HAZARD_CLASSES,
    forest_hazard_map,
)
from structure_from_embeddings.maps.hazard import HAZARD_NODATA  # noqa: E402

ROWS, COLS = (a.ravel() for a in np.mgrid[0:N_SIDE, 0:N_SIDE])
# cover and height per block of 10 rows: every structure, and both thresholds; no missing value
STRUCTURES = ((0.8, 12.0), (0.8, 4.0), (0.3, 12.0), (0.3, 4.0), (0.5, 8.0), (0.49, 7.9))
TABLE = "pt-cos2025-n4.csv"


def _structure(path: Path, *, missing_rows: int = 0, sidecar: dict | None = None) -> Path:
    cover = np.array([STRUCTURES[r // 10][0] for r in ROWS])
    height = np.array([STRUCTURES[r // 10][1] for r in ROWS])
    first_rows = ROWS < missing_rows  # noqa: SIM300 - an array, not a constant
    cover[first_rows] = np.nan
    predictions = pd.DataFrame({"cover": cover, "height": height, "shrub": 0.1, "stype": 1.0})
    written = write_geotiff(predictions, ROWS, COLS, path, left=LEFT, top=TOP, n_rows=N_SIDE, n_cols=N_SIDE,
                            crs="EPSG:3763")
    if sidecar is not None:
        written.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return written


def _band(path: Path) -> np.ndarray:
    with rasterio.open(path) as source:
        return source.read(1)


def _hazard(*arguments: str) -> object:
    return CliRunner().invoke(app, ["map", "hazard", *arguments])


def test_the_cos_table_gives_the_classes_of_the_cos_path(cos_gpkg, tmp_path) -> None:
    structure = _structure(tmp_path / "structure.tif")
    hazard_map(structure, cos_gpkg, tmp_path / "cos.tif")
    ok = _hazard("--structure", str(structure), "--forest", str(cos_gpkg), "--output", str(tmp_path / "forest.tif"))
    assert ok.exit_code == 0, ok.output
    by_cos, by_forest = _band(tmp_path / "cos.tif"), _band(tmp_path / "forest.tif")
    np.testing.assert_array_equal(by_cos, by_forest)
    assert set(np.unique(by_forest)) == {0, 1, 2, 3, 4, HAZARD_NODATA}
    with rasterio.open(tmp_path / "cos.tif") as first, rasterio.open(tmp_path / "forest.tif") as second:
        assert first.profile == second.profile and first.colormap(1) == second.colormap(1)
    manifest = json.loads((tmp_path / "forest.manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["forest_field"] == "cos25v1_n4_c" and manifest["config"]["shipped_table"] is True
    assert manifest["config"]["forest_table"] == TABLE and "forest_table" not in manifest["inputs"]
    # the crops of columns 0-9 are not a forest type: reported with their area
    assert "Values without a mapping are shown as class 0: '2.1.1.1' 96 ha" in ok.output


def test_classes_counts_limits_and_the_record(cos_gpkg, tmp_path) -> None:
    test = {"landscapes": 4, "rmse": {"height": {"min": 2.0, "max": 3.0}, "cover": {"min": 0.1, "max": 0.2}}}
    structure = _structure(tmp_path / "s.tif", missing_rows=3, sidecar={"area": {"cells_inside": 3420},
                                                                         "year": 2023, "test": test})
    table = next(p for p in ready_made_tables() if p.name == TABLE)
    sidecar = forest_hazard_map(structure, cos_gpkg, tmp_path / "h.tif", layer="cos2025v1", field="cos25v1_n4_c",
                                table=table)
    grid = _band(tmp_path / "h.tif")
    cells = sidecar["cells"]
    assert cells["total"] == grid.size == sum(v for k, v in cells.items() if k != "total")
    assert cells["no_structure"] == 3 * N_SIDE and (grid[:3] == HAZARD_NODATA).all()  # no structure: no data
    assert cells["no_forest_polygon"] == 10 * (N_SIDE - 3)  # columns 50-59 have no polygon
    assert cells["not_assessed"] == 10 * (N_SIDE - 3) == int((grid == 0).sum())
    assert sidecar["unmapped"] == [{"value": "2.1.1.1", "cells": 570, "ha": 91.2}]
    assert sidecar["hazard_type_cells"]["acacia"] == 10 * (N_SIDE - 3)
    assert sidecar["forest"]["table_declares"]["field"] == "cos25v1_n4_c" and len(sidecar["forest"]["table_sha256"]) == 64
    assert sidecar["year"] == 2023 and sidecar["area"] == {"cells_inside": 3420} and sidecar["test"] == test
    assert sidecar["forest"]["table"] == TABLE and sidecar["forest"]["shipped_table"] is True  # named, not located
    expected = [LIMIT_TEXTS["L1"], LIMIT_TEXTS["L2"], LIMIT_TEXTS["L3"],
                "Unseen-landscape test: 4 landscapes; height RMSE 2.0-3.0 m; cover RMSE 0.10-0.20.",
                f"Forest types from cos2025v1 (cos25v1_n4_c) through {TABLE}; hazard rules derived from "
                "Portuguese forest types."]
    assert sidecar["limits"] == expected
    with rasterio.open(tmp_path / "h.tif") as source:
        tags, band_tags = source.tags(), source.tags(1)
    assert [tags[f"LIMITS_{i}"] for i in range(1, 6)] == expected
    assert band_tags["CLASS_0"] == FOREST_HAZARD_CLASSES[0]
    assert [entry["value"] for entry in sidecar["legend"]] == [0, 1, 2, 3, 4, HAZARD_NODATA]


def test_a_forest_layer_in_degrees_matches_the_projected_one(cos_gpkg, tmp_path) -> None:
    import shapely

    frame = gpd.read_file(cos_gpkg, layer="cos2025v1", engine="pyogrio")
    frame["geometry"] = shapely.segmentize(frame.geometry.to_numpy(), 10.0)
    degrees = tmp_path / "cos_degrees.gpkg"
    frame.to_crs("EPSG:4326").to_file(degrees, layer="cos2025v1", driver="GPKG", engine="pyogrio")
    structure = _structure(tmp_path / "s.tif")
    for name, layer in (("projected", cos_gpkg), ("degrees", degrees)):
        result = _hazard("--structure", str(structure), "--forest", str(layer), "--output", str(tmp_path / f"{name}.tif"))
        assert result.exit_code == 0, result.output
    differ = _band(tmp_path / "projected.tif") != _band(tmp_path / "degrees.tif")
    assert differ.mean() <= 0.01


def test_an_own_table_with_unknown_types_exits_2_and_one_forest_source_is_given(cos_gpkg, tmp_path) -> None:
    structure = _structure(tmp_path / "s.tif")
    bad = tmp_path / "bad.csv"
    bad.write_text("value,hazard_type\n5.1.2.1,pinus\n", encoding="utf-8")
    refused = _hazard("--structure", str(structure), "--forest", str(cos_gpkg), "--forest-field", "cos25v1_n4_c",
                      "--forest-table", str(bad), "--output", str(tmp_path / "h.tif"))
    assert refused.exit_code == 2 and "The mapping table has unknown hazard types: pinus" in refused.output
    both = _hazard("--structure", str(structure), "--forest", str(cos_gpkg), "--cos", str(cos_gpkg),
                   "--output", str(tmp_path / "h.tif"))
    assert both.exit_code == 2
    alone = _hazard("--structure", str(structure), "--forest-table", str(bad), "--output", str(tmp_path / "h.tif"))
    assert alone.exit_code == 2 and "go with --forest" in alone.output
    missing = _hazard("--structure", str(structure), "--forest", str(cos_gpkg), "--forest-field", "nope",
                      "--output", str(tmp_path / "h.tif"))
    assert missing.exit_code == 2 and "Field nope not found in cos2025v1" in missing.output


def test_a_table_in_the_ansi_code_page_exits_2_with_the_fix(cos_gpkg, tmp_path) -> None:
    structure = _structure(tmp_path / "s.tif")
    ansi = tmp_path / "ansi.csv"
    ansi.write_bytes("value;hazard_type;label\n5.1.2.1;eucalypt;eucalipto (não regado)\n".encode("cp1252"))
    refused = _hazard("--structure", str(structure), "--forest", str(cos_gpkg), "--forest-field", "cos25v1_n4_c",
                      "--forest-table", str(ansi), "--output", str(tmp_path / "h.tif"))
    assert refused.exit_code == 2, refused.output
    assert "is not UTF-8 text (line 2): save it as 'CSV UTF-8 (comma delimited)'" in refused.output
    assert not (tmp_path / "h.tif").exists()


def test_an_own_table_maps_every_class_and_the_json_result(cos_gpkg, tmp_path) -> None:
    structure = _structure(tmp_path / "s.tif")
    own = tmp_path / "own.csv"
    own.write_text("value,hazard_type\n2.1.1.1,none\n5.1.2.1,eucalypt\n5.1.1.6,eucalypt\n5.1.1.1,cork_oak\n"
                   "5.1.1.7,acacia\n5.1.1.3,maritime_pine\n", encoding="utf-8")
    out = tmp_path / "run" / "hazard.json"
    ok = _hazard("--structure", str(structure), "--forest", str(cos_gpkg), "--forest-field", "cos25v1_n4_c",
                 "--forest-table", str(own), "--cover-cut", "0.3", "--output", str(tmp_path / "h.tif"),
                 "--json-out", str(out))
    assert ok.exit_code == 0, ok.output
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["command"] == "map hazard" and set(result["outputs"]) == {"map", "sidecar"}
    assert result["limits"][3] == UNTESTED and result["test"] is None and len(result["limits"]) == 5
    assert any("outside the tested range 0.4-0.6" in text for text in result["warnings"])
    assert not any("Values without a mapping" in text for text in result["warnings"])  # crops mapped to none
    sidecar = json.loads((tmp_path / "h.json").read_text(encoding="utf-8"))
    assert sidecar["hazard_type_cells"]["eucalypt"] == 19 * N_SIDE  # pine read as eucalypt, plus eucalypt
    assert sidecar["forest"]["table"] == str(own) and sidecar["forest"]["shipped_table"] is False
