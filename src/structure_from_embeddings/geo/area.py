"""Study areas: a polygon layer laid on the 40 m lattice of a grid CRS.

``read_area`` reads every feature of a polygon layer (GeoPackage, shapefile,
file geodatabase), drops Z and M, repairs each geometry, keeps its polygonal
parts and unites the features, holes kept. ``area_grid`` reprojects the area
once to the grid CRS, with the best transformation pyproj offers, and snaps
its bounds outward to multiples of the cell size, as ``geo.grid.box_grid``
does for a box: the lattice is anchored at the origin of the grid CRS, so two
areas in one CRS share cell boundaries. ``cell_mask`` marks the cells whose
centre lies inside the area.

The grid CRS is the one given, which must be projected and in metres, or
``auto``: the UTM zone (WGS 84) of the area's centre. Nothing here assumes a
country or a land-cover map. Tiling of large areas comes later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError
from .grid import CELL_SIZE_M

AUTO_CRS = "auto"
AUTO_CRS_RULE = "auto: the UTM zone (WGS 84) of the area's centre"
GIVEN_CRS_RULE = "given"
NARROW_CELLS = 3  # an area narrower than this many cells everywhere gets a warning
DENSIFY_DEGREES = 1e-4  # vertex spacing before a reprojection from a geographic CRS (about 11 m)
DENSIFY_METRES = 10.0  # the same from a projected CRS


@dataclass(frozen=True)
class Area:
    """A study area as read: one (multi)polygon in the layer's own CRS, with the counts of the read."""

    geometry: Any
    crs: str
    path: str
    layer: str
    features: int
    repaired: int
    dropped: int
    title: str | None = None  # the layer's own name as its file records it, when it differs from the layer name

    @property
    def name(self) -> str:
        """The name a product of this area carries: the layer's own name as its file records it (the identifier
        of a GeoPackage layer, which may hold the spaces a table name cannot), else the layer name."""
        return self.title or self.layer


@dataclass(frozen=True, eq=False)
class Grid:
    """Cells of ``cell_m`` from the top-left corner (``left``, ``top``) in ``crs``; row 0 at the top.

    A grid made from an area carries the area in the grid CRS (``geometry``),
    how its CRS was chosen and the transformation used to bring the area there.
    """

    left: float
    top: float
    rows: int
    cols: int
    crs: str
    cell_m: float = CELL_SIZE_M
    geometry: Any = None
    crs_rule: str = GIVEN_CRS_RULE
    transformation: str | None = None
    accuracy_m: float | None = None

    @property
    def km2(self) -> float:
        """The area of the whole grid, inside the area or not."""
        return self.rows * self.cols * self.cell_m * self.cell_m / 1e6

    def bounds(self) -> tuple[float, float, float, float]:
        """Left, bottom, right and top in the grid CRS."""
        return (self.left, self.top - self.rows * self.cell_m, self.left + self.cols * self.cell_m, self.top)


def crs_text(crs: Any) -> str:
    """A CRS as the package passes it on: ``authority:code`` when it is exactly an EPSG CRS, else its WKT.

    An Esri-only WKID is never written with the EPSG prefix: it goes on as WKT.
    """
    from pyproj import CRS  # noqa: PLC0415

    found = CRS.from_user_input(crs)
    authority = found.to_authority(auth_name="EPSG", min_confidence=100)
    return ":".join(authority) if authority else str(found.to_wkt())


def _polygonal(geometry: Any) -> Any:
    """The polygonal part of a geometry, or None: points and lines are dropped."""
    import shapely  # noqa: PLC0415

    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    parts = [part for part in shapely.get_parts(geometry) if part.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else None


def read_area(path: str | Path, layer: str | None = None) -> Area:
    """Read, repair and unite every feature of a polygon layer (ConfigError, exit 2, when nothing is left)."""
    import pyogrio  # noqa: PLC0415
    import shapely  # noqa: PLC0415
    from pyogrio.errors import DataLayerError, DataSourceError  # noqa: PLC0415

    path = Path(path)
    if not path.exists():
        raise ConfigError(f"study area not found: {path}")
    try:
        name = layer if layer is not None else str(pyogrio.list_layers(path)[0][0])
        frame = pyogrio.read_dataframe(path, layer=name)
    except (DataSourceError, DataLayerError, IndexError) as exc:
        raise ConfigError(f"{path} is not a readable polygon layer: {exc}") from exc
    if len(frame) == 0:
        raise ConfigError(f"{path} ({name}) has no feature: the study area needs at least one polygon")
    if frame.crs is None:
        raise ConfigError(f"{path} ({name}) has no coordinate system: define one, then run again")
    geometries = shapely.force_2d(np.asarray(frame.geometry.to_numpy(), dtype=object))
    present = np.array([g is not None and not g.is_empty for g in geometries], dtype=bool)
    valid = np.array([bool(g.is_valid) if ok else True for g, ok in zip(geometries, present, strict=True)])
    repaired = [shapely.make_valid(g) if ok and not good else g
                for g, ok, good in zip(geometries, present, valid, strict=True)]
    kept = [part for part in (_polygonal(g) for g in repaired) if part is not None]
    if not kept:
        raise ConfigError(f"{path} ({name}) has no polygon left after repair: give a polygon layer")
    geometry = shapely.union_all(kept)
    if geometry.is_empty or geometry.area <= 0:
        raise ConfigError(f"{path} ({name}) is empty after repair: give a polygon layer")
    return Area(geometry=geometry, crs=crs_text(frame.crs), path=str(path), layer=name, features=len(frame),
                repaired=int((present & ~valid).sum()), dropped=len(frame) - len(kept),
                title=_identifier(path, name))


def _identifier(path: Path, layer: str) -> str | None:
    """The identifier a GeoPackage records for a layer (``gpkg_contents``) when it is not the layer's name: the
    name as its maker wrote it (the toolbox records the user's layer name there); None otherwise."""
    import pyogrio  # noqa: PLC0415
    from pyogrio.errors import DataLayerError, DataSourceError  # noqa: PLC0415

    try:
        found = (pyogrio.read_info(path, layer=layer).get("layer_metadata") or {}).get("IDENTIFIER")
    except (DataSourceError, DataLayerError):
        return None
    return str(found) if found and str(found) != layer else None


def read_features(path: str | Path, layer: str | None = None, field: str | None = None
                  ) -> tuple[str, str, list[tuple[object, Any]]]:
    """Each polygon of a layer on its own: the layer name, its CRS, and (value of ``field``, geometry) per feature.

    Geometries are repaired as `read_area` repairs them (Z and M dropped,
    ``make_valid``, polygonal parts kept); a feature with nothing left is left
    out. ConfigError (exit 2) for a missing file, a layer without features or
    without a coordinate system, or a field the layer lacks.
    """
    import pyogrio  # noqa: PLC0415
    import shapely  # noqa: PLC0415
    from pyogrio.errors import DataLayerError, DataSourceError  # noqa: PLC0415

    path = Path(path)
    if not path.exists():
        raise ConfigError(f"polygon layer not found: {path}")
    try:
        name = layer if layer is not None else str(pyogrio.list_layers(path)[0][0])
        fields = [str(f) for f in pyogrio.read_info(path, layer=name)["fields"]]
        if field is not None and field not in fields:
            raise ConfigError(f"Field {field} not found in {name} (its fields: {', '.join(fields) or 'none'})")
        frame = pyogrio.read_dataframe(path, layer=name, columns=[field] if field is not None else [])
    except (DataSourceError, DataLayerError, IndexError) as exc:
        raise ConfigError(f"{path} is not a readable polygon layer: {exc}") from exc
    if len(frame) == 0:
        raise ConfigError(f"{path} ({name}) has no feature")
    if frame.crs is None:
        raise ConfigError(f"{path} ({name}) has no coordinate system: define one, then run again")
    values = list(frame[field]) if field is not None else [None] * len(frame)
    found: list[tuple[object, Any]] = []
    for value, geometry in zip(values, shapely.force_2d(np.asarray(frame.geometry.to_numpy(), dtype=object)),
                               strict=True):
        if geometry is None or geometry.is_empty:
            continue
        part = _polygonal(geometry if geometry.is_valid else shapely.make_valid(geometry))
        if part is not None and part.area > 0:
            found.append((value, part))
    return name, crs_text(frame.crs), found


def utm_crs(lon: float, lat: float) -> str:
    """The WGS 84 UTM zone CRS (``authority:code``) of a longitude and latitude in degrees."""
    from pyproj.aoi import AreaOfInterest  # noqa: PLC0415
    from pyproj.database import query_utm_crs_info  # noqa: PLC0415

    if not (-180.0 <= lon <= 180.0 and -80.0 <= lat <= 84.0):
        raise ConfigError(f"no UTM zone covers longitude {lon}, latitude {lat}: give the grid CRS")
    zone = min(int((lon + 180.0) // 6.0) + 1, 60)
    label = f"UTM zone {zone}{'N' if lat >= 0.0 else 'S'}"
    found = query_utm_crs_info(datum_name="WGS 84", area_of_interest=AreaOfInterest(lon, lat, lon, lat))
    for info in found:
        if info.name.endswith(label):
            return f"{info.auth_name}:{info.code}"
    raise ConfigError(f"pyproj has no WGS 84 {label}: give the grid CRS")


def check_grid_crs(crs: str) -> str:
    """``crs`` as ``crs_text`` gives it, after checking that it is projected and in metres (ConfigError)."""
    from pyproj import CRS  # noqa: PLC0415
    from pyproj.exceptions import CRSError  # noqa: PLC0415

    try:
        found = CRS.from_user_input(crs)
    except CRSError as exc:
        raise ConfigError(f"--crs {crs} is not a coordinate system pyproj knows: {exc}") from exc
    units = {axis.unit_name for axis in found.axis_info}
    if not found.is_projected or units != {"metre"}:
        raise ConfigError(f"--crs {crs} must be a projected coordinate system in metres "
                          f"(it is {'projected' if found.is_projected else 'not projected'}, "
                          f"in {', '.join(sorted(units)) or 'no unit'})")
    return crs_text(found)


def grid_crs(area: Area, crs: str | None) -> tuple[str, str]:
    """The grid CRS of an area and how it was chosen: ``crs``, or for None and ``auto`` the UTM zone."""
    if crs is not None and crs.strip().lower() != AUTO_CRS:
        return check_grid_crs(crs), GIVEN_CRS_RULE
    from pyproj import CRS, Transformer  # noqa: PLC0415

    centre = area.geometry.centroid
    source = CRS.from_user_input(area.crs)
    to_degrees = Transformer.from_crs(source, source.geodetic_crs, always_xy=True)
    lon, lat = to_degrees.transform(centre.x, centre.y)
    return utm_crs(float(lon), float(lat)), AUTO_CRS_RULE


def _densified(geometry: Any, spacing: float) -> Any:
    """``geometry`` with no edge longer than ``spacing``, one ring at a time.

    GEOS densifies a polygon as a whole and, when rounding leaves the result
    invalid, rebuilds it with buffer(0), which can drop most of a long thin
    polygon; densifying the rings keeps every point and the area.
    """
    import shapely  # noqa: PLC0415
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon  # noqa: PLC0415

    if geometry.is_empty:
        return geometry
    if geometry.geom_type == "Polygon":
        return Polygon(shapely.segmentize(geometry.exterior, spacing),
                       [shapely.segmentize(ring, spacing) for ring in geometry.interiors])
    if geometry.geom_type == "MultiPolygon":
        return MultiPolygon([_densified(part, spacing) for part in geometry.geoms])
    if geometry.geom_type == "GeometryCollection":
        return GeometryCollection([_densified(part, spacing) for part in geometry.geoms])
    return shapely.segmentize(geometry, spacing)


def _polygons(geometry: Any) -> Any:
    """An invalid polygonal geometry made valid, keeping its polygons only."""
    import shapely  # noqa: PLC0415

    fixed = shapely.make_valid(geometry)
    if fixed.geom_type == "GeometryCollection":
        fixed = shapely.union_all([part for part in fixed.geoms if part.geom_type in ("Polygon", "MultiPolygon")])
    return fixed


def reproject(geometry: Any, source: str, target: str) -> tuple[Any, str | None, float | None]:
    """``geometry`` from ``source`` to ``target``: the geometry, the transformation and its accuracy in m.

    The geometry is densified first, so that its edges bend as they should.
    Unchanged (with no transformation) when the two CRS are the same. A
    polygon that crosses itself once moved (a narrow neck, a sliver) is made
    valid with all its area.
    """
    import shapely  # noqa: PLC0415
    from pyproj import CRS, Transformer  # noqa: PLC0415

    if CRS.from_user_input(source) == CRS.from_user_input(target):
        return geometry, None, None
    spacing = DENSIFY_DEGREES if CRS.from_user_input(source).is_geographic else DENSIFY_METRES
    transformer = Transformer.from_crs(source, target, always_xy=True)
    moved = shapely.transform(_densified(geometry, spacing), lambda xy: np.column_stack(
        transformer.transform(xy[:, 0], xy[:, 1])))
    if geometry.geom_type in ("Polygon", "MultiPolygon") and not moved.is_valid:
        moved = _polygons(moved)
    accuracy = float(transformer.accuracy)
    return moved, str(transformer.description), (accuracy if accuracy >= 0 else None)


def area_grid(area: Area, crs: str | None = None, cell_m: float = CELL_SIZE_M) -> Grid:
    """The lattice-snapped grid of an area in its grid CRS (``grid_crs``), carrying the area reprojected."""
    target, rule = grid_crs(area, crs)
    geometry, transformation, accuracy = reproject(area.geometry, area.crs, target)
    west, south, east, north = geometry.bounds
    left = math.floor(west / cell_m) * cell_m
    top = math.ceil(north / cell_m) * cell_m
    cols = max(math.ceil((east - left) / cell_m), 1)
    rows = max(math.ceil((top - south) / cell_m), 1)
    return Grid(float(left), float(top), int(rows), int(cols), target, cell_m, geometry, rule,
                transformation, accuracy)


def cell_mask(grid: Grid, geometry: Any = None) -> np.ndarray:
    """``(rows, cols)`` booleans, True where the cell centre lies inside the area (``shapely.contains_xy``)."""
    import shapely  # noqa: PLC0415

    shape = grid.geometry if geometry is None else geometry
    if shape is None:
        raise ConfigError("the grid carries no area: give the geometry")
    xs = grid.left + (np.arange(grid.cols) + 0.5) * grid.cell_m
    ys = grid.top - (np.arange(grid.rows) + 0.5) * grid.cell_m
    shapely.prepare(shape)
    return np.asarray(shapely.contains_xy(shape, xs[np.newaxis, :], ys[:, np.newaxis]), dtype=bool)


def area_warnings(area: Area, grid: Grid) -> list[str]:
    """What the user should know about an area before trusting its map."""
    found = []
    if grid.transformation and "ballpark" in grid.transformation.lower():
        found.append(f"Only a ballpark transformation brings {area.name} into {grid.crs} ({grid.transformation}): "
                     "its outline may be off by metres or more")
    if grid.geometry is not None and grid.geometry.buffer(-NARROW_CELLS * grid.cell_m / 2.0).is_empty:
        found.append(f"{area.name} is narrower than {NARROW_CELLS} cells ({NARROW_CELLS * grid.cell_m:g} m) "
                     "everywhere: most of its cells lie on its edge")
    return found


def area_record(area: Area, grid: Grid, mask: np.ndarray) -> dict[str, Any]:
    """The record of an area and its grid, for a product's sidecar and manifest."""
    return {
        "path": area.path,
        "layer": area.layer,
        **({"name": area.title} if area.title else {}),  # the area's own name, when its file records another
        "features": area.features,
        "repaired": area.repaired,
        "dropped": area.dropped,
        "crs": area.crs,
        "grid_crs": grid.crs,
        "crs_rule": grid.crs_rule,
        "transformation": grid.transformation,
        "accuracy_m": grid.accuracy_m,
        "km2": round(float(grid.geometry.area) / 1e6, 4) if grid.geometry is not None else None,
        "cells_inside": int(mask.sum()),
        "grid": {"left": grid.left, "top": grid.top, "rows": grid.rows, "cols": grid.cols, "cell_m": grid.cell_m},
        "rule": "a cell belongs to the area when its centre lies inside it",
    }


__all__ = [
    "AUTO_CRS",
    "AUTO_CRS_RULE",
    "GIVEN_CRS_RULE",
    "Area",
    "Grid",
    "area_grid",
    "area_record",
    "area_warnings",
    "cell_mask",
    "check_grid_crs",
    "crs_text",
    "grid_crs",
    "read_area",
    "read_features",
    "reproject",
    "utm_crs",
]
