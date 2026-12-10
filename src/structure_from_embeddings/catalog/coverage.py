"""Who covers a study area: the lookup, the split across providers and the grid CRS (SPEC_v1 5.1.3).

1. The study area is brought to EPSG:4326, for the lookup only.
2. Providers are taken by priority, highest first; at equal priority the one
   with the newest survey first, then by id. Each part is the area within a
   provider's coverage that the tiles of one of its surveys cover (where its
   index is read offline), less the parts already assigned. A part smaller
   than both 1 km2 and 1% of the area goes to the uncovered rest.
3. A part uses the latest survey whose tiles cover it, unless a survey is
   named: the area within a provider's coverage goes first to its latest
   survey, and what that survey's tiles miss to its older surveys, newest
   first. So one provider may have one part per survey.
4. The area a provider's coverage holds but the tiles of none of its surveys
   cover is offered to the providers after it, so that a place goes to a
   provider that can serve it; what none of them serves goes to the
   uncovered rest as a gap of the first (``no tile of <id>``).
5. Shares are areas in the grid CRS; with the uncovered share they sum to 1.
6. ``split``: a landscape that crosses parts becomes one landscape per part,
   ``<name>_<provider>`` (``<name>_<provider>_<survey>`` where it crosses
   surveys of one provider), each on its provider's grid CRS; a piece under
   0.25 km2 is dropped with a warning, and a landscape never mixes surveys.
7. The grid CRS of a study area is the one given; else the ``grid_crs`` of
   the provider with the largest share (its parts summed); else the WGS 84
   UTM zone of its centre (``geo.area.utm_crs``).

Coverages are GeoJSON polygons in EPSG:4326 (or the tile footprints of the
index, ``coverage: from-index``); they only decide who serves a place.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

from ..base.errors import ConfigError
from ..geo.area import (
    AUTO_CRS,
    AUTO_CRS_RULE,
    Area,
    Grid,
    area_grid,
    check_grid_crs,
    reproject,
    utm_crs,
)
from .indexes import Tile, list_tiles, tiles_within
from .providers import FROM_INDEX, LATEST, Provider, Survey

WGS84 = "EPSG:4326"  # the CRS of every coverage, and of the lookup
MIN_PART_KM2 = 1.0  # a part under this and under MIN_PART_SHARE of the area is not served by its provider
MIN_PART_SHARE = 0.01
MIN_PIECE_KM2 = 0.25  # a landscape piece under this is dropped
MIN_GAP_KM2 = 0.0016  # one 40 m cell: a smaller gap between a part and its tiles is a sliver, not a gap
SLIVER_KM2 = 1e-6  # an uncovered piece under 1 m2 is an artefact of the overlays, left out of the shares
SEAM_M = 5.0  # seams up to twice this wide between tile footprints are closed (footprints read from headers)
NO_PROVIDER = "no provider"
NO_TILE = "no tile of "  # a gap of every survey, followed by the id of the first provider whose coverage held it
PROVIDER_CRS_RULE = "auto: the grid CRS of {provider}, the provider with the largest share"
_COVERAGES: dict[tuple[str, float], Any] = {}


@dataclass(frozen=True, eq=False)
class Part:
    """The share of an area that one provider serves with one survey: in EPSG:4326 and in the grid CRS.

    A provider has one part per survey that serves the area. ``tiles`` are
    the tiles of the survey within the part, or None when its index is not
    read offline (the part is then what its coverage holds of the area).
    """

    provider: Provider
    survey: Survey
    wgs84: Any
    geometry: Any
    km2: float
    share: float
    tiles: tuple[Tile, ...] | None = None


@dataclass(frozen=True, eq=False)
class Uncovered:
    """A share of an area that no provider serves (``cause``: no provider, a small part, or no tile)."""

    cause: str
    geometry: Any
    km2: float
    share: float


@dataclass(frozen=True, eq=False)
class Cover:
    """Who serves an area: its grid CRS and how it was chosen, its parts and its uncovered rest."""

    crs: str
    crs_rule: str
    km2: float
    parts: tuple[Part, ...]
    uncovered: tuple[Uncovered, ...]

    @property
    def uncovered_share(self) -> float:
        return sum(piece.share for piece in self.uncovered)

    def shares(self) -> dict[str, float]:
        """The share of each provider id, largest first."""
        found: dict[str, float] = {}
        for part in self.parts:
            found[part.provider.id] = found.get(part.provider.id, 0.0) + part.share
        return dict(sorted(found.items(), key=lambda item: -item[1]))


@dataclass(frozen=True, eq=False)
class Piece:
    """One landscape of a split: its name, provider and survey, and its polygon in the provider's grid CRS."""

    name: str
    provider: Provider
    survey: Survey
    crs: str
    geometry: Any
    km2: float


def _union(geometries: Iterable[Any]) -> Any:
    import shapely  # noqa: PLC0415

    return shapely.union_all([g for g in geometries if g is not None and not g.is_empty])


def _moved(geometry: Any, source: str, target: str) -> Any:
    return reproject(geometry, source, target)[0]


def coverage_geometry(provider: Provider) -> Any:
    """The coverage of a provider in EPSG:4326, read once per file version (a GeoJSON file, or its tiles)."""
    import shapely  # noqa: PLC0415
    from shapely.geometry import shape  # noqa: PLC0415

    if provider.coverage == FROM_INDEX:
        return _index_coverage(provider)
    path = provider.resolve(provider.coverage)
    key = (str(path), path.stat().st_mtime)
    if key not in _COVERAGES:
        import json  # noqa: PLC0415

        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            features = loaded["features"] if loaded.get("type") == "FeatureCollection" else [loaded]
            geometry = _union(shape(f["geometry"] if f.get("type") == "Feature" else f) for f in features)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ConfigError(f"coverage {path} of {provider.id} is not a GeoJSON polygon: {exc}") from exc
        _COVERAGES[key] = shapely.make_valid(geometry)
    return _COVERAGES[key]


def _index_coverage(provider: Provider) -> Any:
    """``coverage: from-index``: the union of the footprints of every survey's tiles, in EPSG:4326."""
    from shapely.geometry import box  # noqa: PLC0415

    stamp = max((_index_stamp(provider, survey) for survey in provider.surveys), default=0.0)
    key = (f"{provider.path}#index", stamp)
    if key not in _COVERAGES:
        boxes = []
        for survey in provider.surveys:
            tiles = list_tiles(provider, survey)
            if tiles is None:
                raise ConfigError(f"{provider.id}: coverage {FROM_INDEX} needs a tile index this version reads "
                                  f"offline; survey {survey.id} has a {survey.kind} index")
            boxes += [box(*tile.bounds) for tile in tiles]
        footprints = _union(boxes)
        if not footprints.is_empty:  # close the seams between footprints read from headers, as `_served` does
            footprints = footprints.buffer(SEAM_M, join_style="mitre").buffer(-SEAM_M, join_style="mitre")
        _COVERAGES[key] = reproject(footprints, provider.crs, WGS84)[0] if not footprints.is_empty else footprints
    return _COVERAGES[key]


def _index_stamp(provider: Provider, survey: Survey) -> float:
    name = survey.index.get("tiles") if survey.kind in ("folder", "template") else survey.index.get("url")
    path = provider.resolve(str(name)) if name is not None and "://" not in str(name) else None
    return path.stat().st_mtime if path is not None and path.is_file() else 0.0


def geodesic_km2(geometry: Any) -> float:
    """The area of a geometry in EPSG:4326 on the WGS 84 ellipsoid, in km2."""
    from pyproj import Geod  # noqa: PLC0415

    if geometry is None or geometry.is_empty:
        return 0.0
    area, _perimeter = Geod(ellps="WGS84").geometry_area_perimeter(geometry)
    return abs(float(area)) / 1e6


def _in_degrees(area: Area) -> Any:
    import shapely  # noqa: PLC0415

    moved = reproject(area.geometry, area.crs, WGS84)[0]
    return shapely.make_valid(moved)


class _Kept(NamedTuple):
    provider: Provider
    survey: Survey
    wgs84: Any
    km2: float
    tiles: tuple[Tile, ...] | None


class _Lookup(NamedTuple):
    kept: list[_Kept]
    small: list[tuple[Provider, Any]]  # parts too small to be served
    gaps: list[tuple[Provider, Any]]  # held by a coverage, served by the tiles of no provider
    rest: Any  # in no coverage


def lookup_order(providers: Iterable[Provider]) -> list[Provider]:
    """Highest priority first; at equal priority the newest survey (its last, then first year), then the id."""
    def key(provider: Provider) -> tuple[int, int, int, str]:
        newest = provider.survey(LATEST)
        return -provider.priority, -newest.years[1], -newest.years[0], provider.id

    return sorted(providers, key=key)


def _served(provider: Provider, survey: Survey, piece: Any) -> tuple[Any, tuple[Tile, ...] | None]:
    """The area of ``piece`` (EPSG:4326) that the survey's tiles cover, and those tiles; the piece when not read."""
    from shapely.geometry import box  # noqa: PLC0415

    every = list_tiles(provider, survey)
    if every is None:
        return piece, None
    inside = tiles_within(every, reproject(piece, WGS84, provider.crs)[0])
    if not inside:
        return piece.difference(piece), ()
    # the footprints of local files come from their headers, a little inside each tile: close the seams
    joined = _union(box(*tile.bounds) for tile in inside)
    joined = joined.buffer(SEAM_M, join_style="mitre").buffer(-SEAM_M, join_style="mitre")
    footprints = _moved(joined, provider.crs, WGS84)
    return piece.intersection(footprints), tuple(inside)


def survey_order(provider: Provider, survey: str = LATEST) -> list[Survey]:
    """Step 3: the surveys offered a provider's part, the newest first (its last, then first year); or the one named."""
    if survey != LATEST:
        return [provider.survey(survey)]
    return sorted(provider.surveys, key=lambda item: (item.years[1], item.years[0], item.id), reverse=True)


def _empty(geometry: Any) -> bool:
    return geometry is None or geometry.is_empty or geometry.area <= 0.0


def _lookup(wgs84: Any, providers: Sequence[Provider], survey: str) -> _Lookup:
    """Steps 2 to 4 in EPSG:4326: the parts kept (with their geodesic km2), the small parts, the gaps, the rest."""
    total = geodesic_km2(wgs84)
    rest = wgs84
    found = _Lookup([], [], [], None)
    for provider in lookup_order(providers):
        if rest.is_empty:
            break
        piece = rest.intersection(coverage_geometry(provider))
        if _empty(piece):
            continue
        for chosen in survey_order(provider, survey):  # what the newer surveys' tiles miss goes to the older
            served, tiles = _served(provider, chosen, piece)
            if geodesic_km2(piece.difference(served)) < MIN_GAP_KM2:  # a sliver between coverage and tiles
                served = piece
            piece = piece.difference(served)
            if not _empty(served):
                rest = rest.difference(served)
                km2 = geodesic_km2(served)
                if km2 < MIN_PART_KM2 and km2 < MIN_PART_SHARE * total:
                    found.small.append((provider, served))
                else:
                    found.kept.append(_Kept(provider, chosen, served, km2, tiles))
            if _empty(piece):
                break
        if not _empty(piece):
            found.gaps.append((provider, piece))  # no survey's tiles: offered to the providers that follow
    gaps = []
    for provider, gap in found.gaps:  # what no later provider served stays a gap of the first that held it
        left = gap.intersection(rest)
        if not left.is_empty and left.area > 0.0:
            gaps.append((provider, left))
            rest = rest.difference(left)
    return _Lookup(found.kept, found.small, gaps, rest)


def _given(crs: str | None) -> bool:
    return crs is not None and crs.strip().lower() != AUTO_CRS


def _grid_crs(wgs84: Any, kept: Sequence[_Kept], crs: str | None) -> tuple[str, str]:
    """Step 7: the CRS given, else the largest provider's grid CRS, else the UTM zone of the area's centre."""
    from ..geo.area import GIVEN_CRS_RULE  # noqa: PLC0415

    if crs is not None and _given(crs):
        return check_grid_crs(crs), GIVEN_CRS_RULE
    if kept:
        km2: dict[str, float] = {}
        owners: dict[str, Provider] = {}
        for item in kept:  # a provider with one part per survey: its share is their sum
            km2[item.provider.id] = km2.get(item.provider.id, 0.0) + item.km2
            owners[item.provider.id] = item.provider
        largest = max(owners.values(), key=lambda provider: (km2[provider.id], -provider.priority))
        return largest.grid_crs, PROVIDER_CRS_RULE.format(provider=largest.id)
    centre = wgs84.centroid
    return utm_crs(float(centre.x), float(centre.y)), AUTO_CRS_RULE


def _projected_km2(geometry: Any) -> float:
    return 0.0 if geometry is None or geometry.is_empty else float(geometry.area) / 1e6


def cover(area: Area, providers: Sequence[Provider], *, survey: str = LATEST, crs: str | None = None) -> Cover:
    """The parts of ``area`` each provider serves, its uncovered rest and its grid CRS (``crs`` None: auto).

    The tiles of every index read offline are listed: a part is where they
    are. A named ``survey`` must exist in every provider whose coverage holds
    part of the area (ConfigError otherwise). Shares are areas in the grid
    CRS and sum to 1 with the uncovered share.
    """
    wgs84 = _in_degrees(area)
    if wgs84.is_empty:
        raise ConfigError(f"{area.name} is empty in {WGS84}: it cannot be looked up")
    found = _lookup(wgs84, providers, survey)
    target, rule = _grid_crs(wgs84, found.kept, crs)
    parts = [(item, _moved(item.wgs84, WGS84, target)) for item in found.kept]
    rest = [(NO_PROVIDER, found.rest)] if not found.rest.is_empty and found.rest.area > 0.0 else []
    uncovered = [(cause, _moved(piece, WGS84, target)) for cause, piece in [
        *rest, *((f"small part of {provider.id}", piece) for provider, piece in found.small),
        *((f"{NO_TILE}{provider.id}", gap) for provider, gap in found.gaps)]]
    uncovered = [(cause, g) for cause, g in uncovered if _projected_km2(g) >= SLIVER_KM2]
    total = sum(_projected_km2(g) for _, g in parts) + sum(_projected_km2(g) for _, g in uncovered)
    if total <= 0.0:
        raise ConfigError(f"{area.name} has no area in {target}")
    return Cover(
        crs=target, crs_rule=rule, km2=total,
        parts=tuple(Part(item.provider, item.survey, item.wgs84, g, _projected_km2(g), _projected_km2(g) / total,
                         item.tiles) for item, g in parts),
        uncovered=tuple(Uncovered(cause, g, _projected_km2(g), _projected_km2(g) / total) for cause, g in uncovered),
    )


def grid_crs_for(area: Area, providers: Sequence[Provider], crs: str | None = None) -> tuple[str, str]:
    """The grid CRS of an area and how it was chosen (step 7), without the parts in the grid CRS."""
    if _given(crs):
        return _grid_crs(None, [], crs)
    wgs84 = _in_degrees(area)
    if wgs84.is_empty:
        raise ConfigError(f"{area.name} is empty in {WGS84}: it cannot be looked up")
    return _grid_crs(wgs84, _lookup(wgs84, providers, LATEST).kept, None)


def area_grid_for(area: Area, providers: Sequence[Provider], crs: str | None = None) -> Grid:
    """``geo.area.area_grid`` on the grid CRS of step 7, with the rule that chose it."""
    target, rule = grid_crs_for(area, providers, crs)
    return replace(area_grid(area, target), crs_rule=rule)


def bbox_area(bbox: tuple[float, float, float, float], name: str = "bbox") -> Area:
    """A box in WGS84 degrees (min_lon, min_lat, max_lon, max_lat) as a study area."""
    from shapely.geometry import box  # noqa: PLC0415

    return Area(geometry=box(*bbox), crs=WGS84, path="", layer=name, features=1, repaired=0, dropped=0)


def _part_labels(parts: Sequence[Part]) -> list[tuple[str, str]]:
    """Each part's label in a message and its name suffix: the provider id, with the survey where it has several."""
    import re  # noqa: PLC0415

    counts: dict[str, int] = {}
    for part in parts:
        counts[part.provider.id] = counts.get(part.provider.id, 0) + 1
    labels = []
    for part in parts:
        if counts[part.provider.id] == 1:
            labels.append((part.provider.id, part.provider.id))
            continue
        survey_name = re.sub(r"[^A-Za-z0-9.-]+", "-", part.survey.id).strip("-") or "survey"
        labels.append((f"{part.provider.id} survey {part.survey.id}", f"{part.provider.id}_{survey_name}"))
    return labels


def split(name: str, landscape: Area, providers: Sequence[Provider], *, survey: str = LATEST
          ) -> tuple[list[Piece], list[str]]:
    """Step 6: one landscape per part of ``landscape`` (a provider, one survey), and the warnings of the split."""
    found = cover(landscape, providers, survey=survey)
    pieces: list[Piece] = []
    warnings: list[str] = []
    labels = _part_labels(found.parts)
    for part, (label, suffix) in zip(found.parts, labels, strict=True):
        geometry = reproject(part.wgs84, WGS84, part.provider.grid_crs)[0]
        km2 = _projected_km2(geometry)
        piece_name = name if len(found.parts) == 1 else f"{name}_{suffix}"
        if km2 < MIN_PIECE_KM2:
            warnings.append(f"the piece of {name} in {label} is {km2:.2f} km2, under {MIN_PIECE_KM2} km2: dropped")
            continue
        pieces.append(Piece(piece_name, part.provider, part.survey, part.provider.grid_crs, geometry, km2))
    if len(found.parts) > 1 and pieces:
        warnings.insert(0, f"{name} crosses {' and '.join(label for label, _ in labels)}: split into "
                           f"{' and '.join(piece.name for piece in pieces)}")
    if found.uncovered_share > 0.0:
        warnings.append(f"{found.uncovered_share:.0%} of {name} has no provider or no tile: that part is left out")
    return pieces, warnings


def clear_cache() -> None:
    """Forget the coverages read so far (a test changes a file within one second)."""
    _COVERAGES.clear()


def coverage_file(provider: Provider) -> Path | None:
    """The coverage file of an entry, or None when it comes from the index."""
    return None if provider.coverage == FROM_INDEX else provider.resolve(provider.coverage)


__all__ = [
    "MIN_GAP_KM2",
    "MIN_PART_KM2",
    "MIN_PART_SHARE",
    "MIN_PIECE_KM2",
    "NO_PROVIDER",
    "NO_TILE",
    "PROVIDER_CRS_RULE",
    "WGS84",
    "Cover",
    "Part",
    "Piece",
    "Uncovered",
    "area_grid_for",
    "bbox_area",
    "clear_cache",
    "cover",
    "coverage_file",
    "coverage_geometry",
    "geodesic_km2",
    "grid_crs_for",
    "lookup_order",
    "split",
    "survey_order",
]
