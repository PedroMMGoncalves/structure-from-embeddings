"""The mapping table written from a forest layer's field (``sfe map forest-table``, tool 3.2)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data import forest
from structure_from_embeddings.data.forest import (
    NULL_VALUE,
    TABLE_HEADER,
    read_table,
    table_declarations,
    value_areas,
    write_forest_table,
)
from structure_from_embeddings.methods.hazard import GROUPS

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from shapely.geometry import box  # noqa: E402

ALLOWED = tuple(GROUPS)
# 1 km squares in a projected CRS (UTM 29N), side by side: P twice, E once, M a quarter, one without a value
SQUARES = [("P", box(500_000, 4_500_000, 501_000, 4_501_000)), ("E", box(501_000, 4_500_000, 502_000, 4_501_000)),
           ("P", box(502_000, 4_500_000, 503_000, 4_501_000)), ("M", box(503_000, 4_500_000, 503_500, 4_500_500)),
           (None, box(503_500, 4_500_000, 504_000, 4_500_500))]


def _layer(path: Path, rows=SQUARES, crs: str = "EPSG:32629", field: str = "kind", layer: str = "stands") -> Path:
    frame = gpd.GeoDataFrame({field: [value for value, _ in rows]}, geometry=[geometry for _, geometry in rows],
                             crs="EPSG:32629")
    frame.to_crs(crs).to_file(path, layer=layer, driver="GPKG", engine="pyogrio")
    return path


def test_areas_hold_in_any_crs_and_are_summed_per_value(tmp_path: Path) -> None:
    projected = value_areas(_layer(tmp_path / "utm.gpkg"), layer="stands", field_name="kind")
    assert set(projected) == {"P", "E", "M", NULL_VALUE}
    assert projected["P"] == pytest.approx(200.0, rel=2e-3) and projected["E"] == pytest.approx(100.0, rel=2e-3)
    assert projected["M"] == pytest.approx(25.0, rel=2e-3)
    degrees = value_areas(_layer(tmp_path / "wgs84.gpkg", crs="EPSG:4326"), layer="stands", field_name="kind")
    for value, hectares in projected.items():
        assert degrees[value] == pytest.approx(hectares, rel=1e-3)  # the same ground, on an equal-area projection


def test_a_study_area_clips_the_polygons_and_reading_in_chunks_changes_nothing(tmp_path, monkeypatch) -> None:
    path = _layer(tmp_path / "utm.gpkg")
    area = box(500_500, 4_500_000, 502_500, 4_501_000)  # half of the first P, all of E, half of the second P
    clipped = value_areas(path, layer="stands", field_name="kind", within=area, within_crs="EPSG:32629")
    assert set(clipped) == {"P", "E"}  # M and the empty value lie outside
    assert clipped["P"] == pytest.approx(100.0, rel=2e-3) and clipped["E"] == pytest.approx(100.0, rel=2e-3)
    whole = value_areas(path, layer="stands", field_name="kind")
    monkeypatch.setattr(forest, "CHUNK_FEATURES", 2)
    assert value_areas(path, layer="stands", field_name="kind") == pytest.approx(whole)
    assert value_areas(path, layer="stands", field_name="kind", within=area, within_crs="EPSG:32629") == \
        pytest.approx(clipped)


def test_the_table_lists_values_by_area_with_its_declarations_and_reads_back(tmp_path: Path) -> None:
    table = tmp_path / "out" / "stands_kind.csv"
    record = write_forest_table(_layer(tmp_path / "s.gpkg"), table, layer=None, field_name="kind", allowed=ALLOWED)
    raw = table.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # a spreadsheet opens it as UTF-8
    text = raw.decode("utf-8-sig")
    lines = text.splitlines()
    header = lines.index(",".join(TABLE_HEADER))
    assert [line.split(",")[0] for line in lines[header + 1:]] == ["P", "E", "M", NULL_VALUE]  # largest first
    assert lines[header + 1].startswith("P,200.") and lines[header + 1].endswith(",,")
    declares = table_declarations(table)
    assert declares["layer"] == "stands" and declares["field"] == "kind" and declares["from"] == "s.gpkg"
    assert declares["hazard_types"] == ", ".join([*sorted(ALLOWED), "none"])
    assert "study area: none, the whole layer" in text and "Fill hazard_type" in text
    assert record["values"] == 4 and record["to_fill"] == 4 and record["prefilled_from"] is None
    assert record["area_ha"] == pytest.approx(350.0, rel=2e-3) and record["warnings"] == []
    read = read_table(table, ALLOWED)  # nothing filled yet: every value is listed, none mapped
    assert read.types == {} and set(read.unfilled) == {"P", "E", "M", NULL_VALUE}


def test_types_come_from_the_existing_table_then_from_a_shipped_one(tmp_path: Path) -> None:
    rows = [("5.1.1.7", box(500_000, 4_500_000, 501_000, 4_501_000)),  # acacia in the shipped COS table
            ("2.1.1.1", box(501_000, 4_500_000, 501_500, 4_501_000)),  # crops: not listed there
            ("5.1.2.1", box(501_500, 4_500_000, 501_700, 4_501_000))]
    layer = _layer(tmp_path / "cos.gpkg", rows, field="cos25v1_n4_c", layer="cos")
    table = tmp_path / "cos.csv"
    record = write_forest_table(layer, table, layer="cos", field_name="cos25v1_n4_c", allowed=ALLOWED)
    assert record["prefilled_from"] == "pt-cos2025-n4.csv" and record["prefilled"] == 2 and record["to_fill"] == 1
    assert read_table(table, ALLOWED).types == {"5.1.1.7": "acacia", "5.1.2.1": "maritime_pine"}
    assert "pre-filled from: pt-cos2025-n4.csv" in table.read_text(encoding="utf-8-sig")
    # the user fills the crops, changes the pine and leaves a label: a rerun keeps all of it
    text = re.sub(r"(?m)^(2\.1\.1\.1,[0-9.]+),,$", r"\1,None,my crops", table.read_text(encoding="utf-8-sig"))
    text = text.replace(",maritime_pine,", ",Diverse,")
    table.write_text(text, encoding="utf-8")
    again = write_forest_table(layer, table, layer="cos", field_name="cos25v1_n4_c", allowed=ALLOWED)
    read = read_table(table, ALLOWED)
    assert read.types == {"5.1.1.7": "acacia", "2.1.1.1": "none", "5.1.2.1": "diverse"}
    assert read.labels["2.1.1.1"] == "my crops" and again["kept"] == 3 and again["prefilled"] == 0


def test_unknown_types_already_in_the_table_are_kept_and_named(tmp_path: Path, monkeypatch) -> None:
    layer = _layer(tmp_path / "s.gpkg")
    table = tmp_path / "t.csv"
    table.write_text("value,hazard_type\nP,pine\n", encoding="utf-8")
    monkeypatch.setattr(forest, "MANY_VALUES", 3)
    record = write_forest_table(layer, table, layer="stands", field_name="kind", allowed=ALLOWED)
    assert any("unknown hazard types, kept as written: pine" in text for text in record["warnings"])
    assert any("has 4 values" in text for text in record["warnings"])
    assert "P,200." in table.read_text(encoding="utf-8-sig") and ",pine," in table.read_text(encoding="utf-8-sig")


def test_refusals(tmp_path: Path) -> None:
    layer = _layer(tmp_path / "s.gpkg")
    with pytest.raises(ConfigError, match="Field kinds not found in stands") as caught:
        write_forest_table(layer, tmp_path / "t.csv", layer=None, field_name="kinds", allowed=ALLOWED)
    assert caught.value.exit_code == 2
    with pytest.raises(DataError, match="No forest polygon intersects the study area") as caught:
        write_forest_table(layer, tmp_path / "t.csv", layer=None, field_name="kind", allowed=ALLOWED,
                           within=box(0, 0, 1000, 1000), within_crs="EPSG:32629", within_name="far")
    assert caught.value.exit_code == 3 and not (tmp_path / "t.csv").exists()
    ansi = tmp_path / "ansi.csv"  # a filled table saved in a code page: refused, never overwritten
    ansi.write_bytes("value;hazard_type;label\nP;maritime_pine;pinheiro (não regado)\n".encode("cp1252"))
    with pytest.raises(ConfigError, match="is not UTF-8 text"):
        write_forest_table(layer, ansi, layer=None, field_name="kind", allowed=ALLOWED)
    assert ansi.read_bytes().endswith("(não regado)\n".encode("cp1252"))
