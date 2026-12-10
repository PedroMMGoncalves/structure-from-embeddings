from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data.landcover import (
    class_fractions,
    cos_class_grid,
    cos_crs,
    cos_fractions,
    default_cos_path,
    dominant_classes,
    same_crs,
    terrain_features,
)


def test_class_fractions_sum_to_coverage() -> None:
    grid = np.zeros((4, 8), dtype=int)
    grid[:2, :2] = 1  # block (0, 0) fully class 1
    grid[:2, 2:4] = [[1, 2], [2, 0]]  # block (0, 1): one quarter unclassified
    fractions = class_fractions(grid, n_classes=2, factor=2)
    assert fractions.shape == (2, 4, 2)
    assert fractions[0, 0].tolist() == [1.0, 0.0]
    assert fractions[0, 1].tolist() == [0.25, 0.5]
    assert fractions[1].sum() == 0.0


def test_default_cos_path_is_under_the_data_root(tmp_path: Path) -> None:
    assert default_cos_path(tmp_path) == tmp_path / "raw" / "cos" / "cos2025v1.gpkg"


def test_cos_fractions_are_read_from_the_class_grid(tmp_path: Path) -> None:
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    pytest.importorskip("rasterio")
    from shapely.geometry import box

    path = tmp_path / "cos.gpkg"
    # a 2 x 2 grid of 40 m cells at (0, 80); the west half is 5.1.1.1 drawn over the 2.1.1.1 square
    polygons = gpd.GeoDataFrame(
        {"cos25v1_n4_c": ["2.1.1.1", "5.1.1.1"], "cos25v1_n4_l": ["crops", "forest"]},
        geometry=[box(0.0, 40.0, 60.0, 80.0), box(0.0, 0.0, 40.0, 80.0)],
        crs="EPSG:3763",
    )
    polygons.to_file(path, layer="cos2025v1", driver="GPKG")
    grid, codes, factor = cos_class_grid(path, left=0.0, top=80.0, n_rows=2, n_cols=2, cell_m=40.0)
    assert (codes, factor, grid.shape) == (["2.1.1.1", "5.1.1.1"], 4, (8, 8))
    assert (grid[:, :4] == 2).all() and (grid[:4, 4:6] == 1).all() and (grid[4:, 4:] == 0).all()
    rows, cols = np.array([0, 0, 1]), np.array([0, 1, 1])
    fractions = cos_fractions(path, rows, cols, left=0.0, top=80.0, n_rows=2, n_cols=2)
    assert list(fractions.columns) == ["cos_2.1.1.1", "cos_5.1.1.1"]
    assert fractions.to_numpy().tolist() == [[0.0, 1.0], [0.5, 0.0], [0.0, 0.0]]
    # the dominant class of each cell: "" where no pixel has a class; the grid must be in the COS CRS
    dominant = dominant_classes(path, left=0.0, top=80.0, n_rows=2, n_cols=2, cell_m=40.0, crs="EPSG:3763")
    assert dominant.tolist() == [["5.1.1.1", "2.1.1.1"], ["5.1.1.1", ""]]
    assert cos_crs(path) == "EPSG:3763"
    with pytest.raises(ConfigError, match="the grid is in EPSG:25830"):
        dominant_classes(path, left=0.0, top=80.0, n_rows=2, n_cols=2, cell_m=40.0, crs="EPSG:25830")
    with pytest.raises(ConfigError, match="the grid has no CRS"):
        dominant_classes(path, left=0.0, top=80.0, n_rows=2, n_cols=2, cell_m=40.0, crs="")


def test_same_crs_compares_crs_strings_and_never_matches_a_missing_one() -> None:
    pytest.importorskip("rasterio")
    assert same_crs("EPSG:3763", "EPSG:3763") and not same_crs("EPSG:3763", "EPSG:25830")
    for missing in ("", "None", "not a CRS"):
        assert not same_crs(missing, "EPSG:3763") and not same_crs("EPSG:3763", missing)


def test_terrain_features_on_a_plane_dropping_to_the_north() -> None:
    # rows increase southward; elevation rises 1 m per 2 m pixel toward the south
    rows = np.arange(40, dtype=float)[:, None]
    dtm = np.repeat(rows, 40, axis=1)
    out = terrain_features(dtm, np.array([0, 1]), np.array([0, 1]), pixel_m=2.0, cell_m=40.0)
    assert out["ter_slope"].tolist() == pytest.approx([np.degrees(np.arctan(0.5))] * 2)
    assert out["ter_northness"].tolist() == pytest.approx([1.0, 1.0])  # faces north
    assert out["ter_eastness"].abs().max() < 1e-6
    assert out["ter_elevation"].tolist() == pytest.approx([9.5, 29.5])


def test_terrain_features_on_a_plane_dropping_to_the_east() -> None:
    cols = np.arange(40, dtype=float)[None, :]
    dtm = np.repeat(-cols, 40, axis=0)  # elevation falls toward the east
    out = terrain_features(dtm, np.array([0]), np.array([0]), pixel_m=2.0, cell_m=40.0)
    assert out["ter_eastness"].iloc[0] == pytest.approx(1.0)
    assert abs(out["ter_northness"].iloc[0]) < 1e-6
