"""The context inputs of a model (data.context) and the DEM they read (data.dem)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data import context, dem
from structure_from_embeddings.data.context import (
    BLOCKS,
    POSITIONS,
    CellGrid,
    ContextSources,
    block_columns,
    context_columns,
    fire_features,
    neighbour_means,
    neighbourhood,
    parse_blocks,
    sources_from_record,
    years_block,
)

EMB = ["ae_00", "te_000"]


def test_blocks_are_named_by_a_list_or_by_study_and_kept_in_one_order() -> None:
    assert parse_blocks("study") == BLOCKS
    assert parse_blocks(" years, ctx ") == ("ctx", "years")
    assert parse_blocks("") == () and parse_blocks(None) == ()
    with pytest.raises(ConfigError, match="unknown input block 'slope'"):
        parse_blocks("ctx,slope")


def test_the_columns_of_the_blocks_and_the_layout_of_the_yearly_block() -> None:
    columns = context_columns(BLOCKS, EMB)
    assert columns[:2] == ["nb_ae_00", "nb_te_000"]
    assert columns[2:8] == [f"ft_{t}" for t in context.FOREST_TYPES]
    assert columns[8:12] == list(context.FIRE_COLUMNS) and columns[12:16] == list(context.TERRAIN_COLUMNS)
    assert columns[16:20] == ["y0_ae_00", "y0_te_000", "y1_ae_00", "y1_te_000"] and columns[-1] == "yok8"
    assert context.known_columns(EMB) == set(columns)
    from structure_from_embeddings.methods.families.base import FamilyError
    from structure_from_embeddings.methods.families.temporal_net import sequence_layout

    layout = sequence_layout([*EMB, *columns])  # the temporal family finds the yearly block by these names
    assert layout["other"] == list(range(18)) and layout["years"][0] == [18, 19] and layout["ok"][0] == 18 + 18
    with pytest.raises(FamilyError, match="yearly inputs"):
        sequence_layout([*EMB, *block_columns("ctx", EMB)])
    with pytest.raises(FamilyError, match="yearly inputs"):
        sequence_layout([c for c in columns if c != "yok3"])


def test_the_neighbourhood_is_the_mean_of_the_neighbours_present() -> None:
    r, c = np.array([0, 0, 1, 1, 5]), np.array([0, 1, 0, 1, 5])
    e = np.array([[1.0], [2.0], [3.0], [np.nan], [9.0]])  # (1, 1) has no value: it is not a neighbour
    out = neighbourhood(e, r, c)
    assert out[0, 0] == pytest.approx(2.5)  # (0,1) and (1,0)
    assert out[3, 0] == pytest.approx(2.0)  # the cell without value still gets the mean of its neighbours
    assert np.isnan(out[4, 0])  # alone
    # the same cells shifted give the same means: only the offsets between cells count
    np.testing.assert_array_equal(neighbourhood(e, r + 7, c - 3), out)


def test_neighbour_means_read_the_ring_and_give_a_lonely_cell_its_own_values() -> None:
    asked = []

    def read(year, rows, cols):
        asked.append((year, len(rows)))
        values = np.where((rows == 10) & (cols == 10), 5.0, rows * 100.0 + cols)
        values = np.where((rows >= 20), np.nan, values)  # nothing beyond row 19
        return pd.DataFrame({"ae_00": values, "te_000": -values})

    out = neighbour_means(read, 2024, np.array([1, 19]), np.array([1, 1]), EMB)
    assert asked == [(2024, 18)]  # two cells and their rings, read at once
    assert out["nb_ae_00"].iloc[0] == pytest.approx(101.0)  # the ring of (1, 1) averages to its centre
    assert out["nb_ae_00"].iloc[1] == pytest.approx(np.mean([1800, 1801, 1802, 1900, 1902]))  # row 20 has none
    lonely = neighbour_means(lambda y, r, c: pd.DataFrame({"ae_00": np.where((r == 3) & (c == 3), 7.0, np.nan),
                                                           "te_000": 1.0}), 2024, np.array([3]), np.array([3]), EMB)
    assert lonely.iloc[0].tolist() == [7.0, 1.0]


def test_the_fire_history_reads_only_the_years_before_the_survey() -> None:
    burned = pd.DataFrame({"cell_id": ["a", "b", "c"], "burned_1975_1989": [1.0, 0.0, 0.0],
                           "burned_2015": [0.6, 0.4, 0.0], "burned_2024": [1.0, 1.0, 1.0]})
    out = fire_features(burned, 2024)
    assert out["cell_id"].tolist() == ["a", "b", "c"]
    assert out["fire_years_since"].tolist() == [9.0, 60.0, 60.0]  # 0.4 burned is not a fire; 2024 is not before
    assert out["fire_count"].tolist() == [2.0, 0.0, 0.0]
    assert out["fire_share_10y"].tolist() == [0.6, 0.4, 0.0] and out["fire_share_20y"].tolist() == [0.6, 0.4, 0.0]
    assert "cell_id" not in fire_features(burned.drop(columns="cell_id"), 2024).columns


def test_the_yearly_block_holds_the_year_and_the_years_before_it_back_to_2017() -> None:
    def read(year, rows, cols):
        values = np.full(len(rows), float(year))
        if year == 2021:
            values[0] = np.nan  # one cell lacks 2021
        return pd.DataFrame({"ae_00": values, "te_000": values + 0.5})

    out = years_block(read, 2024, np.array([0, 1]), np.array([0, 0]), EMB)
    assert list(out.columns) == block_columns("years", EMB)
    assert out["y0_ae_00"].tolist() == [2024.0, 2024.0] and out["y7_te_000"].tolist() == [2017.5, 2017.5]
    assert out["yok3"].tolist() == [0.0, 1.0] and out["y3_ae_00"].tolist() == [0.0, 2021.0]
    assert out["yok8"].tolist() == [0.0, 0.0] and out["y8_ae_00"].tolist() == [0.0, 0.0]  # 2016: no embeddings
    assert np.isfinite(out.to_numpy()).all()
    assert years_block(read, 2017, np.array([0]), np.array([0]), EMB)[[f"yok{p}" for p in range(POSITIONS)]] \
        .to_numpy().tolist() == [[1.0] + [0.0] * 8]


def test_the_sources_of_a_map_are_those_given_else_those_of_the_model(tmp_path) -> None:
    record = {"blocks": ["fire", "terrain"], "burned": {"path": "icnf", "field": None},
              "dem": {"source": "copernicus", "id": dem.COPERNICUS_ID}, "forest": None}
    with pytest.raises(ConfigError, match=r"fire history from icnf: give those burned areas again \(--burned\)"):
        sources_from_record(record)  # a portable record names the folder without where it was
    given = ContextSources(burned="mine.gpkg", burned_field="ano", dem="")
    assert sources_from_record(record, given) == ContextSources(None, "mine.gpkg", "ano", "copernicus")
    earlier = {**record, "burned": {"path": str(tmp_path / "icnf"), "field": None}}  # a record of 0.3 era
    assert sources_from_record(earlier) == ContextSources(None, str(tmp_path / "icnf"), None, "copernicus")
    typed = {"blocks": ["type"], "forest": {"path": "cos.gpkg", "layer": "cos", "field": "n4",
                                           "table": "structure_from_embeddings/data/mappings/pt-cos2025-n4.csv"}}
    with pytest.raises(ConfigError, match=r"forest type from cos.gpkg \(layer cos, field n4, table "):
        sources_from_record(typed)
    typed["forest"]["path"] = str(tmp_path / "cos.gpkg")  # the shipped table is found in this installation
    assert sources_from_record(typed).forest.table.name == "pt-cos2025-n4.csv"
    assert sources_from_record(typed).forest.table.is_file()
    with pytest.raises(ConfigError, match=r"terrain from dem.tif: give that terrain model again"):
        sources_from_record({"blocks": ["terrain"], "dem": {"source": "dem.tif"}})
    with pytest.raises(ConfigError, match="burned-area layers"):
        context.check_sources(["fire"], ContextSources())
    with pytest.raises(ConfigError, match="forest layer"):
        context.check_sources(["type"], ContextSources())
    with pytest.raises(ConfigError, match="DEM not found"):
        context.check_sources(["terrain"], ContextSources(dem=str(tmp_path / "none.tif")))


def test_a_grid_box_shifts_the_corner_and_the_cells() -> None:
    grid = CellGrid("EPSG:3763", 1000.0, 5000.0)
    sub, n_rows, n_cols, r, c = grid.box(np.array([3, 5]), np.array([10, 12]), margin=1)
    assert (sub.left, sub.top, n_rows, n_cols) == (1000.0 + 9 * 40.0, 5000.0 - 2 * 40.0, 5, 5)
    assert r.tolist() == [1, 3] and c.tolist() == [1, 3]


# ---------------------------------------------------------------- GIS-backed blocks

rasterio = pytest.importorskip("rasterio")


def _plane(path: Path, *, left: float, top: float, size: int, pixel: float, crs: str = "EPSG:3763") -> Path:
    """A DEM rising 0.1 m per metre toward the south (a slope facing north of atan(0.1))."""
    from rasterio.transform import Affine

    rows = np.arange(size)[:, None] * pixel + pixel / 2
    elevation = np.repeat(100.0 + 0.1 * rows, size, axis=1).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=1, dtype="float32", crs=crs,
                       transform=Affine(pixel, 0, left, 0, -pixel, top), nodata=-9999.0) as out:
        out.write(elevation, 1)
    return path


def test_the_terrain_block_reads_a_dem_file_on_10_m_pixels(tmp_path) -> None:
    path = _plane(tmp_path / "dem.tif", left=0.0, top=10_000.0, size=400, pixel=5.0)
    grid = CellGrid("EPSG:3763", 0.0, 10_000.0)
    out = context.terrain_block(str(path), grid, np.array([5, 20]), np.array([5, 30]))
    assert list(out.columns) == list(context.TERRAIN_COLUMNS)
    np.testing.assert_allclose(out["ter_slope"], np.degrees(np.arctan(0.1)), rtol=1e-3)
    np.testing.assert_allclose(out["ter_northness"], 1.0, atol=1e-6)
    np.testing.assert_allclose(out["ter_eastness"], 0.0, atol=1e-6)
    np.testing.assert_allclose(out["ter_elevation"], [100.0 + 0.1 * 220, 100.0 + 0.1 * 820], atol=0.5)
    sea = context.terrain_block(str(path), grid, np.array([400]), np.array([5]))  # beyond the DEM: NaN
    assert np.isnan(sea.to_numpy()).all()


def test_the_copernicus_tiles_of_a_box_and_a_tile_the_bucket_lacks() -> None:
    from rasterio.errors import RasterioIOError
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    assert dem.copernicus_name(38, -9) == "Copernicus_DSM_COG_10_N38_00_W009_00_DEM"
    assert dem.copernicus_name(-1, 0) == "Copernicus_DSM_COG_10_S01_00_E000_00_DEM"
    urls = list(dem.copernicus_tiles(-9.2, 39.9, -8.9, 40.1))
    assert len(urls) == 4 and urls[0].endswith("N39_00_W010_00_DEM/Copernicus_DSM_COG_10_N39_00_W010_00_DEM.tif")
    memory = MemoryFile()
    with memory.open(driver="GTiff", height=360, width=360, count=1, dtype="float32", crs="EPSG:4326",
                     transform=from_origin(-9.0, 41.0, 1 / 360, 1 / 360)) as tile:  # a coarse stand-in of a tile
        tile.write(np.full((360, 360), 250.0, dtype=np.float32), 1)
    opened = []

    def opener(path):
        opened.append(path)
        if "W009" not in path:
            raise RasterioIOError("404")
        return memory.open()

    # a 1 km box at (-8.5, 40.5) in EPSG:3763, within the tile N40 W009
    out = dem.read_dem("copernicus", left=-41_000.0, top=56_000.0, rows=10, cols=10, pixel_m=100.0,
                       crs="EPSG:3763", opener=opener)
    assert opened and all(p.startswith("/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/") for p in opened)
    np.testing.assert_allclose(out, 250.0)
    with pytest.raises(ConfigError, match="DEM not found"):
        dem.check_dem("missing.tif")
    assert dem.dem_record("copernicus")["id"] == dem.COPERNICUS_ID


def test_the_fire_block_reads_a_layer_with_a_year_field_in_another_crs(tmp_path) -> None:
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    from shapely.geometry import box

    # cells 0-9 of rows 0-4 burned in 2015, the whole grid in 2024 (after the survey: left out)
    frame = gpd.GeoDataFrame({"ano": [2015, 2024, None]},
                             geometry=[box(0, 9_800, 400, 10_000), box(0, 0, 4_000, 10_000), box(0, 0, 10, 10)],
                             crs="EPSG:3763").to_crs("EPSG:4326")
    path = tmp_path / "burned.gpkg"
    frame.to_file(path, driver="GPKG", engine="pyogrio")
    sources = ContextSources(burned=str(path), burned_field="ano")
    grid = CellGrid("EPSG:3763", 0.0, 10_000.0)
    out = context.fire_block(sources, grid, np.array([0, 4, 6]), np.array([0, 9, 0]), 2024)
    assert out["fire_years_since"].tolist() == [9.0, 9.0, 60.0]
    assert out["fire_count"].tolist() == [1.0, 1.0, 0.0]
    with pytest.raises(ConfigError, match="burned-field"):
        context.fire_block(ContextSources(burned=str(path)), grid, np.array([0]), np.array([0]), 2024)


def test_a_landscape_reads_its_table_for_its_year_and_keeps_the_other_years(tmp_path, monkeypatch) -> None:
    from structure_from_embeddings.base.errors import DataError
    from structure_from_embeddings.data import embedding_product

    cells = pd.DataFrame({"row": [0, 0, 1], "col": [0, 1, 0], "x_center": [20.0, 60.0, 20.0],
                          "y_center": [980.0, 980.0, 940.0], "ae_00": [1.0, 2.0, 3.0], "te_000": [4.0, 5.0, 6.0]})
    grid = context.landscape_grid(cells, "EPSG:3763")
    assert (grid.left, grid.top) == (0.0, 1000.0)
    reads = []

    def landscape_embeddings(path, rows, cols, *, left, top, n_rows, n_cols, year, crs, reuse=True):
        reads.append(year)
        if year == 2019:
            raise DataError("no tile")
        return pd.DataFrame({"ae_00": rows * 10.0 + year, "te_000": cols * 1.0})

    monkeypatch.setattr(embedding_product, "landscape_embeddings", landscape_embeddings)
    read = context.landscape_reader(tmp_path, cells, 2024, grid, EMB, log=lambda _: None)
    own = read(2024, np.array([1, 5]), np.array([0, 5]))
    assert own["ae_00"].iloc[0] == 3.0 and np.isnan(own["ae_00"].iloc[1])  # (5, 5) is not a cell of the table
    assert read(2020, np.array([1]), np.array([0]))["ae_00"].tolist() == [2030.0]
    assert np.isnan(read(2019, np.array([0]), np.array([0])).to_numpy()).all()
    read(2019, np.array([0]), np.array([0]))
    assert reads == [2020, 2019] and (tmp_path / "missing_2019.txt").is_file()
    again = context.landscape_reader(tmp_path, cells, 2024, grid, EMB, log=lambda _: None)
    again(2019, np.array([0]), np.array([0]))
    assert reads == [2020, 2019]  # the note is kept: the year is not asked again


def test_a_forest_type_table_other_than_the_model_s_is_named_in_a_warning(tmp_path) -> None:
    from structure_from_embeddings.base.manifest import sha256_file

    trained, other = tmp_path / "trained.csv", tmp_path / "other.csv"
    trained.write_text("value,hazard_type\n311,maritime_pine\n", encoding="utf-8")
    other.write_text("value,hazard_type\n311,eucalypt\n", encoding="utf-8")
    record = {"blocks": ["type"], "forest": {"path": "cos.gpkg", "layer": "cos", "field": "n4",
                                            "table": "trained.csv", "table_sha256": sha256_file(trained)}}
    same = ContextSources(forest=context.ForestSource(tmp_path / "cos.gpkg", "cos", "n4", trained))
    assert context.source_warnings(record, same) == []
    given = ContextSources(forest=context.ForestSource(tmp_path / "cos.gpkg", "cos", "n4", other))
    (warning,) = context.source_warnings(record, given)
    assert "other.csv is not the one the model was trained with (trained.csv)" in warning
    assert context.source_warnings({**record, "blocks": ["ctx"]}, given) == []
