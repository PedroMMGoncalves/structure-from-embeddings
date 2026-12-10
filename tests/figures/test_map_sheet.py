"""The map sheet of a test landscape: its tables are the hazard-head measures, and it draws in every fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.hazard_heads.measures import head_measures, margin
from structure_from_embeddings.figures import map_frame, map_sheet
from structure_from_embeddings.figures.map_sheet import CellGrid, SheetInput

from .conftest import N_CELLS, write_terrain

TYPES = np.array(["maritime_pine", "eucalypt", "cork_oak", "acacia", "diverse", ""], dtype=object)
QUICK = map_frame.SheetStyle(dpi=40)  # the sheet at a low resolution: the tests check what it holds
LEFT, TOP = 500_000.0, 4_500_000.0  # the corner of the terrain model of the fixtures (EPSG:3763 metres)


def landscape(name: str, seed: int, typed: bool = True, side: int = N_CELLS) -> pd.DataFrame:
    """Cells of a ``side`` x ``side`` landscape with known groups: LiDAR cover and height, a prediction near
    them, forest types (none when not ``typed``)."""
    rng = np.random.default_rng(seed)
    rows, cols = (a.ravel() for a in np.mgrid[0:side, 0:side])
    n = rows.size
    cover, height = rng.uniform(0.05, 0.95, n), rng.uniform(1.0, 20.0, n)
    kinds = TYPES[rng.integers(0, len(TYPES), n)] if typed else np.full(n, "", dtype=object)
    return pd.DataFrame({"landscape": name, "row": rows, "col": cols, "forest_type": kinds, "cover": cover,
                         "height": height, "cover_hat": np.clip(cover + rng.normal(0, 0.15, n), 0, 1),
                         "height_hat": height + rng.normal(0, 3.0, n)})


def sheet(cells: pd.DataFrame, others: pd.DataFrame, **changes) -> SheetInput:
    grid = CellGrid(LEFT, TOP, N_CELLS, N_CELLS, crs="EPSG:3763")
    values = {"name": "north", "label": "North", "cells": cells, "others": others, "grid": grid,
              "boxes": {"north": (-8.21, 40.55, -8.15, 40.6), "south": (-8.0, 38.0, -7.95, 38.05)}}
    values.update(changes)
    return SheetInput(**values)


def test_map_sheet_tables_match_measures(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    cells = landscape("north", 1)
    cells.loc[:7, ["cover_hat", "height_hat"]] = np.nan  # cells without a prediction leave both
    others = pd.concat([cells, landscape("south", 2)], ignore_index=True)
    result = map_sheet.map_sheet_figure(sheet(cells, others), tmp_path / "sheet.png", command="test", style=QUICK)
    assert result.hazard
    for frame, table in ((cells, result.here), (others, result.everywhere)):
        types = frame["forest_type"].replace("", None).to_numpy(dtype=object)
        c, h = frame["cover_hat"].to_numpy(), frame["height_hat"].to_numpy()
        found = head_measures(types, frame["cover"].to_numpy(), frame["height"].to_numpy(),
                              frame["forest_type"].to_numpy() != "", c, h, margin(c, h))
        assert table.loc["all", "right"] == pytest.approx(found["agreement"])
        assert table.loc["all", "under"] == pytest.approx(found["under"])
        assert table.loc["all", "over"] == pytest.approx(found["over"])
        assert table.loc[3, "right"] == pytest.approx(found["g3 found"])
        assert table.loc[4, "right"] == pytest.approx(found["g4 found"])
        assert table.loc[[1, 2, 3, 4], "share"].sum() == pytest.approx(1.0)
        assert table.loc[1, "under"] != table.loc[1, "under"]  # nothing lies below group 1
    assert result.path.stat().st_size > 10_000


def test_map_sheet_draws_without_terrain_file(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    cells = landscape("north", 3)
    result = map_sheet.map_sheet_figure(sheet(cells, cells, terrain=tmp_path / "none" / "mdt_2m.tif"),
                                        tmp_path / "flat.png", command="test", style=QUICK)
    assert result.path.is_file()
    assert result.warnings == (map_sheet.NO_TERRAIN.format(name="north"),)
    assert "No terrain model" in result.note


def test_map_sheet_over_a_terrain_model_with_a_locator(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import MultiPolygon, box

    terrain = write_terrain(tmp_path / "north")
    outlines = tmp_path / "countries.gpkg"
    land = MultiPolygon([box(-9.5, 37.0, -6.2, 42.1), box(-28.0, 37.0, -25.0, 39.0)])  # a mainland and islands
    gpd.GeoDataFrame({"name": ["home", "next"]}, geometry=[land, box(-6.2, 36.0, 3.0, 43.8)],
                     crs="EPSG:4326").to_file(outlines)
    cells = landscape("north", 4)
    result = map_sheet.map_sheet_figure(sheet(cells, cells, terrain=terrain, basemap=outlines),
                                        tmp_path / "relief.png", command="test", style=QUICK)
    assert result.warnings == ()
    assert "hillshade of the 2 m terrain model" in result.note
    frame, _, home = map_frame.locator_frame({"north": (-8.21, 40.55, -8.15, 40.6)}, "north", outlines)
    assert home == 0 and frame[0] > -10.0 and frame[1] < -5.5  # the mainland part, not its islands


def test_map_sheet_counts_cells_missing_from_the_predictions(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    cells = landscape("north", 5)
    gone = cells.index[:12]
    cells.loc[gone, ["cover_hat", "height_hat"]] = np.nan
    expected = int((cells.loc[gone, "forest_type"] != "").sum())
    result = map_sheet.map_sheet_figure(sheet(cells, cells), tmp_path / "gaps.png", command="test", style=QUICK)
    assert result.missing == expected > 0
    assert f"{expected} forest cells of North have no prediction" in result.note
    assert result.here.loc["all", "cells"] == ((result.here.loc[[1, 2, 3, 4], "cells"]).sum())


def test_a_landscape_without_forest_types_falls_back_to_structure_classes(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    cells = landscape("abroad", 6, typed=False)
    grid = CellGrid(400_000.0, 4_700_000.0, N_CELLS, N_CELLS, crs="EPSG:25830")
    result = map_sheet.map_sheet_figure(sheet(cells, cells, name="abroad", label="Abroad", grid=grid,
                                              boxes={"abroad": (-4.2, 42.4, -4.1, 42.45)}),
                                        tmp_path / "abroad.png", command="test", style=QUICK)
    assert not result.hazard
    k = map_sheet.sheet_classes(cells, hazard=False)
    assert set(np.unique(k.lidar)) <= {0, 1, 2, 3, 4} and (k.lidar > 0).any()
    low = (cells["height"] < 5.0) | (cells["cover"] < 0.1)
    assert (k.lidar[low.to_numpy()] == 0).all()  # not forest by its own cover and height
    assert np.isnan(result.here.loc["all", "under"])  # structures have no order
    assert result.here.loc["all", "other"] == pytest.approx(1 - result.here.loc["all", "right"])


def test_the_grid_of_the_cells(tmp_path: Path) -> None:
    rows, cols = np.array([0, 1, 4]), np.array([0, 2, 3])
    x, y = 1000.0 + (cols + 0.5) * 40.0, 9000.0 - (rows + 0.5) * 40.0
    grid = map_sheet.cell_grid(rows, cols, x=x, y=y)
    assert (grid.left, grid.top, grid.n_rows, grid.n_cols, grid.crs) == (1000.0, 9000.0, 5, 4, None)
    assert grid.extent == (1000.0, 1160.0, 8800.0, 9000.0)
    terrain = write_terrain(tmp_path / "t")
    from_terrain = map_sheet.cell_grid(rows, cols, terrain=terrain)
    assert (from_terrain.left, from_terrain.top, from_terrain.crs) == (LEFT, TOP, "EPSG:3763")
    assert map_sheet.cell_grid(rows, cols).extent == (0.0, 160.0, 0.0, 200.0)


def test_frame_parts() -> None:
    assert map_frame.dms(-8.2, "lon") == "8° 12′ W"
    assert map_frame.dms(40.55, "lat") == "40° 33′ N"
    assert map_frame.dms(-0.99999, "lat") == "1° 00′ S"
    assert map_frame.graticule_step(0.059) == pytest.approx(1 / 60)
    assert map_frame.graticule_step(0.5) == pytest.approx(5 / 60)
    assert map_frame.graticule_step(30.0) == pytest.approx(2.0)
    assert map_frame.bar_length(5040.0) == 2000.0
    assert map_frame.bar_length(400.0) == 100.0
    frame, world, home = map_frame.locator_frame({"a": (0.0, 0.0, 1.0, 1.0), "b": (4.0, 4.0, 5.0, 5.0)}, "a", None)
    assert world is None and home is None
    assert frame[0] < 0.5 < 4.5 < frame[1]
