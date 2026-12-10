"""Study areas on the 40 m lattice (T11, without tiles)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.geo.area import (
    AUTO_CRS_RULE,
    area_grid,
    area_record,
    area_warnings,
    cell_mask,
    crs_text,
    read_area,
    utm_crs,
)
from structure_from_embeddings.geo.grid import box_grid

gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")
pytest.importorskip("pyogrio")

from shapely.geometry import LineString, Polygon, box  # noqa: E402


def _layer(tmp_path: Path, geometries: list, crs: str | None = "EPSG:3763", name: str = "area") -> Path:
    path = tmp_path / f"{name}.gpkg"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pyogrio warns when a layer is written without a CRS
        gpd.GeoDataFrame({"id": list(range(len(geometries)))}, geometry=geometries, crs=crs).to_file(
            path, layer=name, driver="GPKG", engine="pyogrio"
        )
    return path


def _centres_inside(grid, geometry) -> int:
    """An independent count: every cell centre tested as a point."""
    xs = grid.left + (np.arange(grid.cols) + 0.5) * grid.cell_m
    ys = grid.top - (np.arange(grid.rows) + 0.5) * grid.cell_m
    points = shapely.points(np.repeat(xs[np.newaxis, :], grid.rows, 0), np.repeat(ys[:, np.newaxis], grid.cols, 1))
    return int(shapely.contains(geometry, points).sum())


def test_an_aligned_10_km_square_gives_250_by_250_cells(tmp_path: Path) -> None:
    area = read_area(_layer(tmp_path, [box(-40_000.0, 100_000.0, -30_000.0, 110_000.0)]))
    grid = area_grid(area, "EPSG:3763")
    assert (grid.left, grid.top, grid.rows, grid.cols) == (-40_000.0, 110_000.0, 250, 250)
    assert grid.crs == "EPSG:3763" and grid.transformation is None
    mask = cell_mask(grid)
    assert mask.shape == (250, 250) and mask.all()
    record = area_record(area, grid, mask)
    assert record["cells_inside"] == 62_500 and record["km2"] == pytest.approx(100.0)
    assert record["features"] == 1 and record["repaired"] == 0


def test_bounds_snap_outward_to_the_lattice(tmp_path: Path) -> None:
    area = read_area(_layer(tmp_path, [box(-39_990.0, 100_010.0, -39_000.5, 100_999.0)]))
    grid = area_grid(area, "EPSG:3763")
    assert (grid.left, grid.top) == (-40_000.0, 101_000.0)
    assert grid.left + grid.cols * 40.0 >= -39_000.5 and grid.top - grid.rows * 40.0 <= 100_010.0
    assert grid.left % 40.0 == 0.0 and grid.top % 40.0 == 0.0


def test_a_hole_and_two_parts_give_the_shapely_centre_count(tmp_path: Path) -> None:
    outer = Polygon([(0, 0), (2_000, 0), (2_000, 2_000), (0, 2_000)],
                    holes=[[(500, 500), (1_500, 500), (1_500, 1_500), (500, 1_500)]])
    triangle = Polygon([(3_000, 0), (4_013, 0), (3_500, 1_731)])
    area = read_area(_layer(tmp_path, [outer, triangle]))
    assert area.features == 2 and area.geometry.geom_type == "MultiPolygon"
    grid = area_grid(area, "EPSG:3763")
    mask = cell_mask(grid)
    assert int(mask.sum()) == _centres_inside(grid, area.geometry)
    assert not mask[grid.rows // 2, round(1_000 / 40)]  # the centre of the hole is out


def test_a_bow_tie_is_repaired_and_counted(tmp_path: Path) -> None:
    bow_tie = Polygon([(0, 0), (1_000, 1_000), (1_000, 0), (0, 1_000), (0, 0)])
    assert not bow_tie.is_valid
    area = read_area(_layer(tmp_path, [bow_tie, box(2_000, 0, 3_000, 1_000)]))
    assert area.repaired == 1 and area.dropped == 0
    assert area.geometry.is_valid and area.geometry.area == pytest.approx(500_000 + 1_000_000)
    grid = area_grid(area, "EPSG:3763")
    assert int(cell_mask(grid).sum()) == _centres_inside(grid, area.geometry)


def test_z_values_are_dropped_and_lines_do_not_count(tmp_path: Path) -> None:
    polygon_z = Polygon([(0, 0, 5), (400, 0, 5), (400, 400, 5), (0, 400, 5)])
    area = read_area(_layer(tmp_path, [polygon_z, LineString([(0, 0), (900, 900)])]))
    assert not area.geometry.has_z and area.dropped == 1
    with pytest.raises(ConfigError, match="no polygon left"):
        read_area(_layer(tmp_path, [LineString([(0, 0), (900, 900)])], name="lines"))


def test_no_crs_no_file_and_no_feature_exit_2(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no coordinate system") as caught:
        read_area(_layer(tmp_path, [box(0, 0, 400, 400)], crs=None, name="nocrs"))
    assert caught.value.exit_code == 2
    with pytest.raises(ConfigError, match="not found"):
        read_area(tmp_path / "absent.gpkg")
    empty = tmp_path / "empty.gpkg"
    gpd.GeoDataFrame({"id": []}, geometry=[], crs="EPSG:3763").to_file(
        empty, layer="empty", driver="GPKG", engine="pyogrio")
    with pytest.raises(ConfigError, match="no feature"):
        read_area(empty)


def test_the_area_takes_the_name_its_geopackage_records_for_it(tmp_path: Path) -> None:
    """A table name holds no space, so the toolbox exports "Serra da Lousã" into the layer Serra_da_Lousã and
    records the user's spelling as the layer's identifier (gpkg_contents): products name the area so."""
    import sqlite3
    from contextlib import closing

    path = _layer(tmp_path, [box(0, 0, 400, 400)], name="Serra_da_Lousã")
    plain = read_area(path)
    assert (plain.title, plain.name) == (None, "Serra_da_Lousã")
    grid = area_grid(plain)
    assert "name" not in area_record(plain, grid, cell_mask(grid))  # a layer without its own name: as before
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("UPDATE gpkg_contents SET identifier = 'Serra da Lousã' WHERE table_name = 'Serra_da_Lousã'")
    named = read_area(path)
    assert (named.layer, named.title, named.name) == ("Serra_da_Lousã", "Serra da Lousã", "Serra da Lousã")
    record = area_record(named, grid, cell_mask(grid))
    assert (record["layer"], record["name"]) == ("Serra_da_Lousã", "Serra da Lousã")


def test_a_narrow_area_warns(tmp_path: Path) -> None:
    strip = read_area(_layer(tmp_path, [box(0, 0, 100, 2_000)], name="strip"))
    grid = area_grid(strip, "EPSG:3763")
    assert any("narrower than 3 cells" in text for text in area_warnings(strip, grid))
    wide = read_area(_layer(tmp_path, [box(0, 0, 1_000, 1_000)], name="wide"))
    assert area_warnings(wide, area_grid(wide, "EPSG:3763")) == []


def test_the_grid_crs_is_given_or_the_utm_zone_of_the_centre(tmp_path: Path) -> None:
    assert utm_crs(-8.2, 40.1) == "EPSG:32629"
    assert utm_crs(-1.6, 42.8) == "EPSG:32630"
    assert utm_crs(150.0, -33.0) == "EPSG:32756"
    area = read_area(_layer(tmp_path, [box(-8.25, 40.05, -8.15, 40.12)], crs="EPSG:4326", name="degrees"))
    grid = area_grid(area, None)
    assert grid.crs == "EPSG:32629" and grid.crs_rule == AUTO_CRS_RULE
    assert area_grid(area, "auto").crs == "EPSG:32629"
    assert grid.transformation and grid.geometry.area == pytest.approx(area_grid(area, "EPSG:3763").geometry.area,
                                                                         rel=2e-3)
    for wrong in ("EPSG:4326", "EPSG:2249", "not a crs"):  # degrees, US feet, nonsense
        with pytest.raises(ConfigError, match="--crs"):
            area_grid(area, wrong)


def test_a_wgs84_rectangle_gives_the_grid_of_the_same_box() -> None:
    from structure_from_embeddings.geo.area import Area

    bbox = (-8.10, 40.00, -8.09, 40.01)
    area = Area(geometry=box(*bbox), crs="EPSG:4326", path="box", layer="box", features=1, repaired=0, dropped=0)
    grid = area_grid(area, "EPSG:3763")
    assert (grid.left, grid.top, grid.rows, grid.cols) == box_grid(bbox, "EPSG:3763")
    mask = cell_mask(grid)
    assert 0.8 * mask.size < mask.sum() < mask.size  # the outline, not the box, leaves edge cells out


def test_esri_only_crs_is_never_sent_as_epsg() -> None:
    assert crs_text("EPSG:3763") == "EPSG:3763"
    text = crs_text("ESRI:54009")  # World Mollweide: no EPSG code
    assert not text.startswith("EPSG:") and text.startswith("PROJCRS")


def test_a_polygon_with_a_spike_keeps_its_area_when_reprojected() -> None:
    """GEOS densifies a polygon whole and rebuilds an invalid result with buffer(0), which can drop all of it.

    The spike (two edges that fold back within 1e-14 degrees, as an overlay of
    coverages and tiles leaves them) is valid, but densified whole it comes back
    with no area; densified ring by ring and repaired, it keeps its area.
    """
    from pyproj import Geod

    from structure_from_embeddings.geo.area import reproject

    spike = Polygon([(-2.11825, 42.98265), (-2.11175, 42.9773), (-2.1169215426965917, 42.98155657745027),
                     (-2.13, 42.9)])
    assert spike.is_valid and shapely.segmentize(spike, 1e-4).area < 1e-12  # what GEOS does to it
    km2 = abs(Geod(ellps="WGS84").geometry_area_perimeter(spike)[0]) / 1e6
    moved = reproject(spike, "EPSG:4326", "EPSG:25830")[0]
    assert moved.is_valid and moved.area / 1e6 == pytest.approx(km2, rel=1e-3)
    back = reproject(moved, "EPSG:25830", "EPSG:4326")[0]
    assert back.is_valid and back.area == pytest.approx(spike.area, rel=1e-6)
