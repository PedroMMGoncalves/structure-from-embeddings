"""Landscapes from a polygon layer: one per feature and provider part (SPEC_v1 4.4 tool 1.4, 5.1.3 step 6).

Each feature of the layer (or the whole layer, under one given name) is a
landscape. ``catalog.coverage.split`` cuts it where it crosses providers or
surveys: a piece is ``<name>_<provider>`` (``<name>_<provider>_<survey>``
when it crosses surveys of one provider), on its provider's grid CRS, and a
piece under 0.25 km2 is dropped with a warning. Every piece becomes a
registry line with ``source: provider``, its provider and survey, its polygon
as WKT in the grid CRS (``shape``) and its year: the one given, else the
majority year of its tiles where the index gives one, else its survey's
(``year_from`` says which; the build replaces all but a given year with the
year of the points).

A landscape that is registered already with the same provider, survey and
polygon is kept as it is, so adding the same layer again changes nothing; the
same name with another polygon, or a polygon that overlaps another
landscape, is refused (overlapping landscapes would share cells between
training and testing). Names are letters, digits, '_' and '-', and unique
ignoring case: a landscape's folder is named after it, and two names that
differ only in case are one folder on Windows.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..base.errors import ConfigError, DataError
from ..catalog.coverage import WGS84, geodesic_km2, split
from ..catalog.indexes import Tile, list_tiles, tiles_within
from ..catalog.providers import LATEST, Provider, Survey, find_provider
from ..geo.area import Area, read_features, reproject
from .landscapes import (
    DEFAULT_MIN_RETURNS,
    NAME_LENGTH,
    PROVIDER_NAME,
    Landscape,
    append_lines,
    load_registry,
    provider_line,
)

MAX_FEATURES = 200
KM2_RANGE = (0.25, 25.0)  # the size of a landscape, as tool 1.4 checks it
SIZE_SLACK = 0.01  # the geodesic area of a square drawn in a grid CRS differs from its map area by this or less
AUTO = "auto"
WKT_DECIMALS = 3  # millimetres in the grid CRS
CLOSE_M = 5.0  # gaps up to twice this wide between the tiles of a piece are closed
SIMPLIFY_M = 0.01
UNCOVERED_WARNING = 0.005  # a landscape with this share or more left out gets a warning
UNCOVERED_TAIL = " has no provider or no tile: that part is left out"


@dataclass
class Added:
    """What `add_from_layer` did: the landscapes registered now, those already there, and the warnings."""

    registry: Path
    added: list[Landscape] = field(default_factory=list)
    kept: list[Landscape] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [landscape.name for landscape in (*self.added, *self.kept)]


def _features(path: Path, layer: str | None, name: str | None, name_field: str | None
              ) -> tuple[str, list[tuple[str, Area]]]:
    """The named polygons of the layer: one per feature with ``name_field``, else the whole layer as ``name``."""
    import shapely  # noqa: PLC0415

    if (name is None) == (name_field is None):
        raise ConfigError("give a landscape NAME for the whole layer, or --name-field for one landscape per feature")
    if name is not None and not PROVIDER_NAME.match(name):
        raise ConfigError(f"the landscape NAME must be letters, digits, '_' or '-' ({NAME_LENGTH}): {name!r}")
    layer_name, crs, features = read_features(path, layer, name_field)
    if not features:
        raise ConfigError(f"{path} ({layer_name}) has no polygon left after repair")
    if name is not None:
        geometry = shapely.union_all([geometry for _, geometry in features])
        return layer_name, [(name, Area(geometry, crs, str(path), layer_name, len(features), 0, 0))]
    if len(features) > MAX_FEATURES:
        raise ConfigError(f"{layer_name} has {len(features)} features: at most {MAX_FEATURES} landscapes at once")
    named = []
    for value, geometry in features:
        text = "" if value is None else str(value).strip()
        if isinstance(value, float) and value.is_integer():
            text = str(int(value))
        named.append((text, Area(geometry, crs, str(path), layer_name, 1, 0, 0)))
    names = [text for text, _ in named]
    bad = sorted({text for text in names if not PROVIDER_NAME.match(text)})
    if bad:
        raise ConfigError(f"the names in {name_field} must be letters, digits, '_' or '-': {', '.join(bad[:5]) or '(empty)'}")
    folded = Counter(text.casefold() for text in names)
    repeated = sorted({text for text in names if folded[text.casefold()] > 1})
    if repeated:
        raise ConfigError(f"the names in {name_field} must be unique, ignoring case (each names a folder): "
                          f"{', '.join(repeated[:5])} repeat")
    return layer_name, named


def _check_size(name: str, area: Area) -> None:
    km2 = geodesic_km2(reproject(area.geometry, area.crs, WGS84)[0])
    if not KM2_RANGE[0] * (1.0 - SIZE_SLACK) <= km2 <= KM2_RANGE[1] * (1.0 + SIZE_SLACK):
        raise ConfigError(f"landscape {name} is {km2:.2f} km2: a landscape is {KM2_RANGE[0]} to {KM2_RANGE[1]:g} km2")


class _TileYears:
    """The years of the tiles of a survey read offline, by piece (each survey's list read once)."""

    def __init__(self) -> None:
        self._tiles: dict[tuple[str, str], list[Tile] | None] = {}

    def years(self, provider: Provider, survey: Survey, geometry: Any, crs: str) -> list[int]:
        key = (provider.id, survey.id)
        if key not in self._tiles:
            self._tiles[key] = list_tiles(provider, survey)
        tiles = self._tiles[key]
        if not tiles:
            return []
        inside = tiles_within(tiles, reproject(geometry, crs, provider.crs)[0])
        return [tile.year for tile in inside if tile.year is not None]


def registered_year(survey: Survey, tile_years: Sequence[int], given: int | None) -> tuple[int, str]:
    """The year a piece is registered with, and how it was found: given, index (its tiles) or survey."""
    if given is not None:
        return int(given), "given"
    if tile_years:
        return Counter(tile_years).most_common(1)[0][0], "index"
    return (survey.years[0] if survey.years[0] == survey.years[1] else survey.years[1]), "survey"


def _wgs84(landscape: Landscape) -> Any:
    from shapely import wkt  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    if landscape.shape:
        return reproject(wkt.loads(landscape.shape), landscape.crs, WGS84)[0]
    return box(*landscape.bbox)


def plan_pieces(features: Sequence[tuple[str, Area]], providers: Sequence[Provider], *, provider_id: str = AUTO,
                survey: str = LATEST, year: int | None = None, label: str | None = None,
                test_only: bool = False, min_returns: int | None = None) -> tuple[list[Landscape], list[str]]:
    """The registry entries of the pieces of each feature, and the warnings of the split."""
    import shapely  # noqa: PLC0415

    chosen = list(providers) if provider_id == AUTO else [find_provider(providers, provider_id)]
    years = _TileYears()
    entries: list[Landscape] = []
    warnings: list[str] = []
    for name, area in features:
        _check_size(name, area)
        pieces, found = split(name, area, chosen, survey=survey)
        warnings += [line for line in found if not line.endswith(UNCOVERED_TAIL)]
        if not pieces:
            warnings.append(f"no provider serves {name}: it is not added")
            continue
        covered = 0.0
        for piece in pieces:
            outline = piece_shape(piece.geometry, reproject(area.geometry, area.crs, piece.crs)[0])
            in_degrees = reproject(outline, piece.crs, WGS84)[0]
            covered += geodesic_km2(in_degrees)
            when, how = registered_year(piece.survey, years.years(piece.provider, piece.survey, outline, piece.crs),
                                        year)
            entries.append(Landscape(
                piece.name, label if label and len(pieces) == 1 else piece.name, when, in_degrees.bounds,
                crs=piece.crs, source="provider", min_returns=int(min_returns or piece.provider.min_returns
                                                                    or DEFAULT_MIN_RETURNS),
                test_only=test_only, provider=piece.provider.id, survey=piece.survey.id,
                shape=shapely.to_wkt(outline, rounding_precision=WKT_DECIMALS), year_from=how,
            ))
        whole = geodesic_km2(reproject(area.geometry, area.crs, WGS84)[0])
        if whole > 0 and 1.0 - covered / whole >= UNCOVERED_WARNING:
            warnings.append(f"{1.0 - covered / whole:.0%} of {name}{UNCOVERED_TAIL}")
    return entries, warnings


def close_gaps(part: Any, within: Any) -> Any:
    """``part`` with the gaps narrower than twice ``CLOSE_M`` closed, kept within ``within`` (one CRS)."""
    import shapely  # noqa: PLC0415

    closed = part.buffer(CLOSE_M, join_style="mitre").buffer(-CLOSE_M, join_style="mitre")
    return shapely.make_valid(closed.intersection(within))


def piece_shape(piece: Any, feature: Any) -> Any:
    """A piece's polygon: the narrow gaps between tile footprints closed, within the feature (one CRS).

    The footprints of local files come from their headers, a little inside
    each tile, so the part a provider serves has slivers between its tiles;
    a closing by ``CLOSE_M`` fills gaps up to twice that wide. A piece that
    then covers the whole feature is the feature itself, with its own
    vertices (a square stays a square); any other is simplified to a
    centimetre.
    """
    import shapely  # noqa: PLC0415

    shape = close_gaps(piece, feature)
    if shape.area >= (1.0 - 1e-6) * feature.area:
        return feature
    parts = [p for p in shapely.get_parts(shape) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.simplify(shapely.union_all(parts), SIMPLIFY_M)


def _same(a: Landscape, b: Landscape) -> bool:
    """The same provider, survey, CRS and polygon: equal as shapes, however the rings are written.

    ArcGIS Pro exports a square as a one-part MULTIPOLYGON with its rings turned the other way; a terminal's
    layer holds the POLYGON. Both are the same landscape.
    """
    if (a.provider, a.survey, a.crs) != (b.provider, b.survey, b.crs):
        return False
    if a.shape == b.shape:
        return True
    if not a.shape or not b.shape:
        return False
    import shapely  # noqa: PLC0415
    from shapely import wkt  # noqa: PLC0415

    return bool(shapely.equals(wkt.loads(a.shape), wkt.loads(b.shape)))


def register(path: str | Path, entries: Sequence[Landscape]) -> Added:
    """Append the new entries to the registry ``path`` (created when missing); refuse clashes and overlaps."""
    path = Path(path)
    existing = load_registry(path) if path.is_file() else {}
    done = Added(path)
    fresh: list[Landscape] = []
    taken = {name.casefold(): name for name in existing}
    for entry in entries:
        other = taken.get(entry.name.casefold())
        if other is not None and other != entry.name:
            raise ConfigError(f"landscape {entry.name} differs from {other} only in case: the two would share one "
                              "folder on Windows; give it another name")
        taken.setdefault(entry.name.casefold(), entry.name)
        old = existing.get(entry.name)
        if old is None:
            fresh.append(entry)
        elif _same(old, entry):
            done.kept.append(replace(old))
        else:
            raise ConfigError(f"landscape {entry.name} is registered already in {path} with another polygon, provider "
                              "or survey: give the new one another name, or remove the old line")
    shapes = {landscape.name: _wgs84(landscape) for landscape in [*existing.values(), *fresh]}
    for i, entry in enumerate(fresh):
        mine = shapes[entry.name]
        others = [*existing, *(earlier.name for earlier in fresh[:i])]
        clash = [n for n in others if mine.intersection(shapes[n]).area > 1e-9 * max(mine.area, 1e-12)]
        if clash:
            raise ConfigError(f"landscape {entry.name} overlaps {', '.join(sorted(clash)[:5])}: landscapes that share "
                              "cells would mix training and testing; move or shrink it")
    if fresh:
        append_lines(path, [provider_line(entry) for entry in fresh])
        loaded = load_registry(path)
        done.added = [loaded[entry.name] for entry in fresh]
    return done


def add_from_layer(path: str | Path, registry: str | Path, providers: Sequence[Provider], *,
                   layer: str | None = None, name: str | None = None, name_field: str | None = None,
                   provider_id: str = AUTO, survey: str = LATEST, year: int | None = None,
                   label: str | None = None, test_only: bool = False, min_returns: int | None = None) -> Added:
    """Register the landscapes of a polygon layer (module docstring)."""
    _layer, features = _features(Path(path), layer, name, name_field)
    entries, warnings = plan_pieces(features, providers, provider_id=provider_id, survey=survey, year=year,
                                    label=label, test_only=test_only, min_returns=min_returns)
    if not entries:
        raise DataError(f"no landscape of {path} is served by a provider: " + "; ".join(warnings[-3:]))
    done = register(registry, entries)
    done.warnings = warnings
    return done


__all__ = [
    "AUTO",
    "KM2_RANGE",
    "MAX_FEATURES",
    "Added",
    "add_from_layer",
    "plan_pieces",
    "register",
    "registered_year",
]
