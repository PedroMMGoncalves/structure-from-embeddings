"""Forest-type mapping tables and the dominant value of a polygon layer per cell."""

from __future__ import annotations

from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.forest import (
    NULL_VALUE,
    dominant_values,
    read_table,
    ready_made_for,
    ready_made_tables,
    resolve_mapping,
    table_declarations,
)
from structure_from_embeddings.methods.hazard import FOREST_TYPES, GROUPS

ALLOWED = tuple(GROUPS)


def _write(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


def test_a_table_maps_values_to_types_with_none_and_unfilled_rows(tmp_path: Path) -> None:
    table = read_table(_write(tmp_path / "t.csv", (
        "# layer: forest\n# field: kind\n# a free comment\n"
        "value,hazard_type,label\nP,Maritime_Pine,pine\nE, eucalypt ,\nM,none,shrubland\nX,,to be filled\n")),
        ALLOWED)
    assert table.types == {"P": "maritime_pine", "E": "eucalypt", "M": "none"}
    assert table.labels == {"P": "pine", "M": "shrubland", "X": "to be filled"}
    assert table.declares == {"layer": "forest", "field": "kind"} and table.unfilled == ("X",)
    assert len(table.sha256) == 64 and table.name == "t.csv"


def test_a_spreadsheet_table_with_semicolons_and_a_bom_reads(tmp_path: Path) -> None:
    path = tmp_path / "excel.csv"
    path.write_bytes("﻿value;hazard_type\n312;acacia\n".encode())
    assert read_table(path, ALLOWED).types == {"312": "acacia"}


def test_a_table_in_the_ansi_code_page_exits_2_and_says_how_to_save_it(tmp_path: Path) -> None:
    # what "CSV (comma delimited)" of a spreadsheet on Windows writes: cp1252, semicolons in some locales
    text = "# field: kind\nvalue;hazard_type;label\nP;maritime_pine;pinheiro (não regado)\n"
    path = tmp_path / "ansi.csv"
    path.write_bytes(text.encode("cp1252"))
    with pytest.raises(ConfigError, match=r"ansi\.csv is not UTF-8 text \(line 3\): save it as 'CSV UTF-8") as caught:
        read_table(path, ALLOWED)
    assert caught.value.exit_code == 2
    with pytest.raises(ConfigError, match="is not UTF-8 text"):
        table_declarations(path)
    path.write_bytes(text.encode("utf-8-sig"))  # the same table saved as CSV UTF-8
    table = read_table(path, ALLOWED)
    assert table.types == {"P": "maritime_pine"} and table.labels == {"P": "pinheiro (não regado)"}
    path.write_bytes(text.replace("não", "nao").encode("cp1252"))  # plain ASCII is UTF-8 in any code page
    assert read_table(path, ALLOWED).types == {"P": "maritime_pine"}


def test_unknown_types_and_bad_tables_exit_2(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"unknown hazard types: oak, pinus; allowed: acacia, .*, none") as caught:
        read_table(_write(tmp_path / "u.csv", "value,hazard_type\nA,oak\nB,pinus\nC,acacia\n"), ALLOWED)
    assert caught.value.exit_code == 2
    with pytest.raises(ConfigError, match="needs the columns value and hazard_type"):
        read_table(_write(tmp_path / "c.csv", "code,type\nA,acacia\n"), ALLOWED)
    with pytest.raises(ConfigError, match="two types"):
        read_table(_write(tmp_path / "d.csv", "value,hazard_type\nA,acacia\nA,eucalypt\n"), ALLOWED)
    with pytest.raises(ConfigError, match="not found"):
        read_table(tmp_path / "absent.csv", ALLOWED)


def test_the_shipped_cos_table_is_the_rule_of_methods_hazard() -> None:
    (path,) = [p for p in ready_made_tables() if p.name == "pt-cos2025-n4.csv"]
    declares = table_declarations(path)
    assert declares["layer"] == "cos2025v1" and declares["field"] == "cos25v1_n4_c"
    assert read_table(path, ALLOWED).types == FOREST_TYPES
    assert ready_made_for("cos25v1_n4_c") == path and ready_made_for("other") is None
    assert b"\r\n" not in path.read_bytes()  # one sha256 on every platform


gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")
pytest.importorskip("rasterio")

from shapely.geometry import box  # noqa: E402


def _forest(tmp_path: Path, crs: str = "EPSG:3763") -> Path:
    """Two bands of 400 m with integer codes, a polygon without a value, and nothing on the east."""
    path = tmp_path / "forest.gpkg"
    frame = gpd.GeoDataFrame(
        {"code": [312, 313, None], "kind": ["P", "E", None]},
        geometry=[box(0, 99_600, 400, 100_000), box(400, 99_600, 800, 100_000), box(800, 99_600, 840, 100_000)],
        crs="EPSG:3763",
    )
    frame.to_crs(crs).to_file(path, layer="stands", driver="GPKG", engine="pyogrio")
    return path


def test_the_dominant_value_per_cell_reads_integers_and_nulls(tmp_path: Path) -> None:
    path = _forest(tmp_path)
    grid = dict(left=0.0, top=100_000.0, n_rows=10, n_cols=25, cell_m=40.0, crs="EPSG:3763")
    codes = dominant_values(path, layer="stands", field_name="code", **grid)
    kinds = dominant_values(path, layer="stands", field_name="kind", **grid)
    assert codes.shape == (10, 25)
    assert set(codes[:, :10].ravel()) == {"312"} and set(codes[:, 10:20].ravel()) == {"313"}
    assert set(kinds[:, :10].ravel()) == {"P"} and set(kinds[:, 20].ravel()) == {NULL_VALUE}
    assert set(kinds[:, 21:].ravel()) == {""}  # no polygon
    with pytest.raises(DataError, match="No forest polygon intersects the study area"):
        dominant_values(path, layer="stands", field_name="code", left=50_000.0, top=100_000.0, n_rows=2,
                        n_cols=2, cell_m=40.0, crs="EPSG:3763")
    with pytest.raises(ConfigError, match="Field nope not found in stands"):
        dominant_values(path, layer="stands", field_name="nope", **grid)


def test_a_layer_in_degrees_is_reprojected_to_the_grid(tmp_path: Path) -> None:
    projected = dominant_values(_forest(tmp_path), layer="stands", field_name="kind", left=0.0, top=100_000.0,
                                n_rows=10, n_cols=25, cell_m=40.0, crs="EPSG:3763")
    other = tmp_path / "degrees"
    other.mkdir()
    degrees = dominant_values(_forest(other, crs="EPSG:4326"), layer="stands", field_name="kind", left=0.0,
                              top=100_000.0, n_rows=10, n_cols=25, cell_m=40.0, crs="EPSG:3763")
    assert (projected != degrees).mean() <= 0.01


def test_a_layer_is_stamped_by_its_features_not_by_its_bytes(tmp_path: Path, monkeypatch) -> None:
    import pyogrio

    from structure_from_embeddings.data import forest

    path = tmp_path / "forest.gpkg"

    def written(kinds: list[str], day: int, *, reverse: bool = False, east: float = 800.0) -> tuple[bytes, str]:
        """The layer written again at ``path`` on another day, as an export at each run writes it."""
        frame = gpd.GeoDataFrame({"kind": kinds}, geometry=[box(0, 99_600, 400, 100_000), box(400, 99_600, east, 100_000)],
                                 crs="EPSG:3763")
        path.unlink(missing_ok=True)
        pyogrio.set_gdal_config_options({"OGR_CURRENT_DATE": f"2026-01-{day:02d}T00:00:00.000Z"})
        try:
            (frame.iloc[::-1] if reverse else frame).to_file(path, layer="forest", driver="GPKG", engine="pyogrio")
        finally:
            pyogrio.set_gdal_config_options({"OGR_CURRENT_DATE": None})
        return path.read_bytes(), forest.layer_stamp(path, "forest", "kind")

    first_bytes, first = written(["P", "E"], 1)
    again_bytes, again = written(["P", "E"], 2)
    assert again_bytes != first_bytes and again == first and first.startswith("features:")
    monkeypatch.setattr(forest, "STAMP_CHUNK", 1)  # read one feature at a time: the same stamp
    assert forest.layer_stamp(path, "forest", "kind") == first
    others = [written(["P", "P"], 3)[1], written(["P", "E"], 4, reverse=True)[1], written(["P", "E"], 5, east=840.0)[1]]
    assert len({first, *others}) == 4  # a value, the order and a geometry each change it
    with pytest.raises(ConfigError, match="Field nope not found in forest"):
        forest.layer_stamp(path, "forest", "nope")


def test_gaps_are_filled_from_the_shipped_tables(tmp_path: Path) -> None:
    cos = tmp_path / "cos.gpkg"
    gpd.GeoDataFrame({"cos25v1_n4_c": ["5.1.2.1"]}, geometry=[box(0, 0, 400, 400)], crs="EPSG:3763").to_file(
        cos, layer="cos2025v1", driver="GPKG", engine="pyogrio")
    layer, field, table, shipped = resolve_mapping(cos, None, None, None)
    assert (layer, field, table.name, shipped) == ("cos2025v1", "cos25v1_n4_c", "pt-cos2025-n4.csv", True)
    own = _write(tmp_path / "own.csv", "value,hazard_type\nP,maritime_pine\n")
    assert resolve_mapping(_forest(tmp_path), "stands", "kind", own) == ("stands", "kind", own, False)
    with pytest.raises(ConfigError, match="give --forest-field"):
        resolve_mapping(_forest(tmp_path), None, None, None)
    with pytest.raises(ConfigError, match="give --forest-table"):
        resolve_mapping(_forest(tmp_path), None, "kind", None)
    with pytest.raises(ConfigError, match="Field type not found in stands"):
        resolve_mapping(_forest(tmp_path), None, "type", own)
