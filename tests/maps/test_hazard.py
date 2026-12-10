"""The structural fire hazard map: classes, sidecar, update rasters, forest types and errors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.data.targets import CONTINUOUS_TARGETS
from structure_from_embeddings.maps.geotiff import NODATA, write_class_raster, write_geotiff

from .conftest import CELL_M, LEFT, N_SIDE, TOP

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from rasterio.transform import Affine  # noqa: E402

from structure_from_embeddings.maps.cos_hazard import COS_DECLARES, hazard_map  # noqa: E402
from structure_from_embeddings.maps.hazard import (  # noqa: E402
    HAZARD_DESCRIPTION,
    HAZARD_NODATA,
    HAZARD_WARNING,
)

ROWS, COLS = (a.ravel() for a in np.mgrid[0:N_SIDE, 0:N_SIDE])
# cover and height per block of 10 rows: closed tall, closed low, open tall, open low, no cover, on both thresholds
STRUCTURES = ((0.8, 12.0), (0.8, 4.0), (0.3, 12.0), (0.3, 4.0), (np.nan, 12.0), (0.5, 8.0))
# expected group per block of 10 columns (tests/maps/conftest.py) and block of rows, from Fernandes (2009)
EXPECTED = {
    "crops": (0, 0, 0, 0, 0, 0),  # outside the COS forest classes, whatever the structure
    "maritime_pine": (2, 4, 1, 3, 255, 2),
    "deciduous_oak": (1, 2, 1, 3, 255, 1),  # column 10: the tie between the oak strip and the pine
    "eucalypt": (2, 4, 2, 3, 255, 2),
    "cork_oak": (1, 2, 1, 3, 255, 1),
    "acacia": (1, 4, 1, 3, 255, 1),
    "none": (255,) * 6,  # no COS class
}


def _predicted_map(path: Path) -> Path:
    """A map with the four bands of ``sfe map predict``, its structure set by blocks of 10 rows."""
    cover = np.array([STRUCTURES[r // 10][0] for r in ROWS])
    height = np.array([STRUCTURES[r // 10][1] for r in ROWS])
    predictions = pd.DataFrame({"cover": cover, "height": height, "shrub": 0.1, "stype": 1.0})
    return write_geotiff(predictions, ROWS, COLS, path, left=LEFT, top=TOP, n_rows=N_SIDE, n_cols=N_SIDE,
                         crs="EPSG:3763")


def _expected_grid() -> np.ndarray:
    columns = ["crops"] * 10 + ["deciduous_oak"] + ["maritime_pine"] * 9 + ["eucalypt"] * 10 + ["cork_oak"] * 10
    columns += ["acacia"] * 10 + ["none"] * 10
    return np.array([[EXPECTED[columns[c]][r // 10] for c in range(N_SIDE)] for r in range(N_SIDE)], dtype=np.uint8)


def test_classes_follow_the_class_rule_and_the_sidecar_partitions_the_cells(tmp_path, cos_gpkg) -> None:
    structure = _predicted_map(tmp_path / "map.tif")
    structure.with_suffix(".json").write_text("{}", encoding="utf-8")
    output = tmp_path / "out" / "hazard.tif"
    sidecar = hazard_map(structure, cos_gpkg, output)
    expected = _expected_grid()
    with rasterio.open(output) as source:
        assert (source.count, source.dtypes[0], source.nodata) == (1, "uint8", HAZARD_NODATA)
        assert source.crs.to_string() == "EPSG:3763" and source.transform == Affine(CELL_M, 0, LEFT, 0, -CELL_M, TOP)
        assert source.descriptions == (HAZARD_DESCRIPTION,)
        np.testing.assert_array_equal(source.read(1), expected)
        colours = source.colormap(1)
        tags, names = source.tags(1), source.tags()["CLASS_NAMES"]
    assert colours[0] == (183, 181, 174, 255) and colours[4] == (0x6B, 0x18, 0x10, 255)
    assert colours[255] == (0, 0, 0, 0)
    assert tags["CLASS_0"] == "outside the COS forest classes" and tags["CLASS_4"] == "group 4 (highest)"
    assert names.startswith("outside the COS forest classes; group 1 (lowest); ")
    assert json.loads(output.with_suffix(".json").read_text(encoding="utf-8")) == sidecar
    cells = sidecar["cells"]
    assert list(cells) == ["no_land_cover", "outside_forest", "no_structure", "group_1", "group_2", "group_3",
                           "group_4", "total"]
    assert (cells["no_land_cover"], cells["outside_forest"], cells["no_structure"]) == (600, 600, 400)
    assert all(cells[f"group_{g}"] == int((expected == g).sum()) for g in range(1, 5))
    assert sum(v for k, v in cells.items() if k != "total") == cells["total"] == N_SIDE * N_SIDE
    assert sidecar["forest_type_cells"] == {"diverse": 0, "cork_oak": 600, "deciduous_oak": 60,
                                            "maritime_pine": 540, "eucalypt": 600, "acacia": 600}
    assert sidecar["warning"] == HAZARD_WARNING
    assert sidecar["structure_raster"] == str(structure)
    assert sidecar["structure_sidecar"] == str(structure.with_suffix(".json"))
    assert sidecar["land_cover"] == {"path": str(cos_gpkg), "layer": "cos2025v1", "field": "cos25v1_n4_c",
                                     "crs": "EPSG:3763", "table_declares": COS_DECLARES}
    assert (sidecar["crs"], sidecar["cell_size_m"], sidecar["cover_cut"], sidecar["height_cut"]) == (
        "EPSG:3763", 40.0, 0.5, 8.0)
    assert set(sidecar["classes"]) == {"0", "1", "2", "3", "4", "255"}


def test_three_band_update_raster_is_classified(tmp_path, cos_gpkg, data) -> None:
    from structure_from_embeddings.data.landcover import dominant_classes
    from structure_from_embeddings.methods.hazard import forest_type, hazard_group

    north = data[data["landscape"] == "north"]
    rows, cols = north["row"].to_numpy(), north["col"].to_numpy()
    structure = write_geotiff(north[list(CONTINUOUS_TARGETS)].reset_index(drop=True), rows, cols,
                              tmp_path / "solo_2025.tif", left=LEFT, top=TOP, n_rows=N_SIDE, n_cols=N_SIDE,
                              crs="EPSG:3763", bands=CONTINUOUS_TARGETS)
    with rasterio.open(structure) as source:
        assert source.descriptions == CONTINUOUS_TARGETS
    sidecar = hazard_map(structure, cos_gpkg, tmp_path / "hazard.tif", cover_cut=0.6, height_cut=10.0)
    assert sidecar["structure_sidecar"] is None and (sidecar["cover_cut"], sidecar["height_cut"]) == (0.6, 10.0)
    codes = dominant_classes(cos_gpkg, left=LEFT, top=TOP, n_rows=N_SIDE, n_cols=N_SIDE, cell_m=CELL_M,
                             crs="EPSG:3763")[rows, cols]
    forest = forest_type(codes)
    stored = {band: north[band].to_numpy(np.float32).astype(float) for band in ("cover", "height")}  # as written
    groups = hazard_group(forest, stored["cover"], stored["height"], 0.6, 10.0)
    expected = np.full((N_SIDE, N_SIDE), HAZARD_NODATA, dtype=np.uint8)
    expected[rows, cols] = np.where(codes == "", HAZARD_NODATA, np.where(forest == "", 0, groups.astype(int)))
    with rasterio.open(tmp_path / "hazard.tif") as source:
        np.testing.assert_array_equal(source.read(1), expected)
    assert {1, 2, 3, 4} & set(np.unique(expected).tolist())  # forest cells were classified
    assert sidecar["cells"]["total"] == N_SIDE * N_SIDE


def test_forest_types_match_the_reference_table(tmp_path, cos_gpkg) -> None:
    from structure_from_embeddings.data.landcover import (
        REFERENCE_TABLE,
        build_reference,
        dominant_classes,
    )
    from structure_from_embeddings.geo.grid import PIXEL_M
    from structure_from_embeddings.geo.rasters import write_raster
    from structure_from_embeddings.methods.hazard import forest_type

    folder = tmp_path / "north"
    pixels = round(N_SIDE * CELL_M / PIXEL_M)
    for name in ("mdt_2m.tif", "mds_2m.tif"):
        write_raster(np.zeros((pixels, pixels)), folder / name, left=LEFT, top=TOP, crs="EPSG:3763")
    pd.DataFrame({"cell_id": [f"north:r{r}:c{c}" for r, c in zip(ROWS, COLS, strict=True)], "row": ROWS,
                  "col": COLS}).to_csv(folder / "table_40m.csv", index=False)
    build_reference(folder, cos_gpkg)
    reference = pd.read_parquet(folder / REFERENCE_TABLE)
    codes = dominant_classes(cos_gpkg, left=LEFT, top=TOP, n_rows=N_SIDE, n_cols=N_SIDE, cell_m=CELL_M,
                             crs="EPSG:3763")[ROWS, COLS]
    assert reference["cos_n4"].tolist() == codes.tolist()
    assert forest_type(reference["cos_n4"]).tolist() == forest_type(codes).tolist()
    assert set(codes) == {"", "2.1.1.1", "5.1.1.1", "5.1.1.3", "5.1.1.6", "5.1.1.7", "5.1.2.1"}


def _raster(path: Path, *, transform: Affine | None = None, crs: str | None = "EPSG:3763",
            bands: tuple[str, ...] = ("cover", "height")) -> Path:
    with rasterio.open(path, "w", driver="GTiff", height=4, width=4, count=len(bands), dtype="float32", crs=crs,
                       nodata=NODATA, transform=transform or Affine(CELL_M, 0, LEFT, 0, -CELL_M, TOP)) as dst:
        for index, band in enumerate(bands, 1):
            dst.write(np.full((4, 4), 0.5, dtype=np.float32), index)
            dst.set_band_description(index, band)
    return path


def _types_raster(path: Path) -> Path:
    grid = np.zeros((4, 4), dtype=np.uint8)
    return write_class_raster(grid, path, transform=Affine(CELL_M, 0, LEFT, 0, -CELL_M, TOP), crs="EPSG:3763",
                              colours={0: (1, 2, 3, 255)}, description="structure type", class_names={0: "type 0"})


ERRORS = {
    # name: (inputs and options, exit code, part of the message, run opened)
    "missing raster": (lambda t, cos: [t / "absent.tif", cos], 3, "structure map not found", True),
    "unreadable raster": (lambda t, cos: [_text(t / "bad.tif"), cos], 3, "is not a readable raster", True),
    "no cover band": (lambda t, cos: [_types_raster(t / "types.tif"), cos], 2,
                      "no band named cover and height (its bands: structure type); give a map written by "
                      "sfe map predict or sfe map update", True),
    "rotated grid": (lambda t, cos: [_raster(t / "r.tif", transform=Affine(CELL_M, 5, LEFT, 5, -CELL_M, TOP)), cos],
                     2, "not on a north-up grid", True),
    "cells not of 10 m": (lambda t, cos: [_raster(t / "c.tif", transform=Affine(25, 0, LEFT, 0, -25, TOP)), cos],
                          2, "not a whole multiple of the 10 m COS pixel", True),
    "no CRS": (lambda t, cos: [_raster(t / "n.tif", crs=None), cos], 2,
               "has no CRS; the COS map is in EPSG:3763; write the structure map with --crs EPSG:3763", True),
    "cover cut": (lambda t, cos: [_raster(t / "m.tif"), cos, "--cover-cut", "1.0"], 2,
                  "the cover threshold must lie between 0 and 1", False),
    "height cut": (lambda t, cos: [_raster(t / "m.tif"), cos, "--height-cut", "0"], 2,
                   "the height threshold must be positive", False),
    "missing COS": (lambda t, cos: [_raster(t / "m.tif"), t / "absent.gpkg"], 3, "with --cos", True),
    "other CRS": (lambda t, cos: [_raster(t / "m.tif", crs="EPSG:25830"), cos], 2,
                  "is in EPSG:25830; the COS map is in EPSG:3763; write the structure map with --crs EPSG:3763", True),
    "no COS polygon": (lambda t, cos: [_raster(t / "m.tif", transform=Affine(CELL_M, 0, 50_000, 0, -CELL_M, TOP)),
                                       cos], 3, "no land-cover polygon intersects", True),
}


def _text(path: Path) -> Path:
    path.write_text("not a raster", encoding="utf-8")
    return path


@pytest.mark.parametrize("name", list(ERRORS))
def test_map_hazard_errors_exit_with_their_codes(name, tmp_path, cos_gpkg) -> None:
    build, code, message, opened = ERRORS[name]
    structure, cos, *options = build(tmp_path, cos_gpkg)
    output = tmp_path / "out" / "hazard.tif"
    result = CliRunner().invoke(app, ["map", "hazard", "--structure", str(structure), "--cos", str(cos),
                                      "--output", str(output), *options])
    assert result.exit_code == code, result.output
    assert message in " ".join(result.output.split())
    assert not output.exists()
    manifest = tmp_path / "out" / "hazard.manifest.json"
    assert manifest.is_file() == opened  # the thresholds are refused before the run opens
    if opened:
        assert json.loads(manifest.read_text(encoding="utf-8"))["status"] == "error"


def test_map_hazard_writes_the_raster_sidecar_and_manifest(tmp_path, cos_gpkg) -> None:
    structure = _predicted_map(tmp_path / "map.tif")
    output = tmp_path / "hazard.tif"
    result = CliRunner().invoke(app, ["map", "hazard", "--structure", str(structure), "--cos", str(cos_gpkg),
                                      "--output", str(output), "--cover-cut", "0.4"])
    assert result.exit_code == 0, result.output
    assert f"wrote {output}" in result.output
    manifest = json.loads((tmp_path / "hazard.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "map hazard" and manifest["status"] == "success"
    assert manifest["config"] == {"structure": str(structure), "cos": str(cos_gpkg), "cover_cut": 0.4,
                                  "height_cut": 8.0}
    assert set(manifest["outputs"]) == {"map", "sidecar"}
    assert json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))["cover_cut"] == 0.4


def test_map_hazard_with_cos_records_its_limits_and_source(tmp_path, cos_gpkg) -> None:
    structure = _predicted_map(tmp_path / "map.tif")
    structure.with_suffix(".json").write_text(
        json.dumps({"area": "area: 1 km2", "year": 2024, "test": None, "limits": ["an inherited line"]}),
        encoding="utf-8")
    output = tmp_path / "hazard.tif"
    result = CliRunner().invoke(app, ["map", "hazard", "--structure", str(structure), "--cos", str(cos_gpkg),
                                      "--output", str(output)])
    assert result.exit_code == 0, result.output
    record = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(record["limits"]) == 6 and record["limits"][-1] == "an inherited line"
    assert "the package's built-in rule" in record["limits"][4]
    assert record["area"] == "area: 1 km2" and record["year"] == 2024 and record["test"] is None
    assert record["land_cover"]["table_declares"] == {
        "attribution": "Direção-Geral do Território (DGT), Carta de Uso e Ocupação do Solo 2025",
        "licence": "CC BY 4.0"}


def test_map_hazard_without_a_source_names_both_ways_and_reads_the_workspace(tmp_path, cos_gpkg, monkeypatch) -> None:
    import shutil

    from structure_from_embeddings.cli import cos_hazard as module

    structure = _predicted_map(tmp_path / "map.tif")
    workspace = tmp_path / "ws"
    monkeypatch.setattr(module, "settings_workspace", lambda required: workspace)
    args = ["map", "hazard", "--structure", str(structure), "--data-root", str(tmp_path / "none"),
            "--output", str(tmp_path / "hazard.tif")]
    missing = CliRunner().invoke(app, args)
    assert missing.exit_code == 3, missing.output
    assert "--forest" in missing.output and "--cos" in missing.output and str(workspace) in missing.output
    (workspace / "raw" / "cos").mkdir(parents=True)
    shutil.copy(cos_gpkg, workspace / "raw" / "cos" / "cos2025v1.gpkg")
    found = CliRunner().invoke(app, args)
    assert found.exit_code == 0, found.output

