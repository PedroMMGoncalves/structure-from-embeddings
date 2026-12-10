"""The plan of a study area: who serves its LiDAR, what it would download, what a map needs (tool 1.1).

``make_plan`` looks the area up in the provider registry (``catalog.coverage``),
which lists the tiles of every part whose index this version reads offline
(``catalog.indexes``) and leaves the area no provider's tiles cover in the
uncovered rest; it estimates the download: the sizes the index gives, else the entry's
``bytes_per_km2`` times the area. Local point clouds are read in place and
download nothing. ``write_plan`` writes a GeoPackage with three layers in the
grid CRS: ``parts`` (provider, survey, years, share, km2), ``tiles`` (name,
provider, survey, year, MB) and ``uncovered`` (cause, km2, share).
Nothing is downloaded and no request is made.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import ConfigError
from ..catalog.coverage import MIN_GAP_KM2, NO_PROVIDER, NO_TILE, Cover, cover
from ..catalog.indexes import Tile
from ..catalog.providers import Provider
from ..geo.area import Area, area_grid, cell_mask, reproject

STRUCTURE_BAND_COUNT = 4  # cover, height, shrub, type
STRUCTURE_BYTES = 4  # float32 per band and cell, before compression
OVERVIEW_FACTOR = 4.0 / 3.0  # internal overviews add a third
EMBEDDING_SOURCES = ("AlphaEarth", "TESSERA")


@dataclass(frozen=True, eq=False)
class PlannedTiles:
    """The tiles of one part: listed (with their bytes, measured or estimated), or not listed offline."""

    provider: Provider
    survey: str
    tiles: tuple[Tile, ...] | None
    bytes: float | None
    estimated: bool


@dataclass(frozen=True, eq=False)
class Plan:
    """A study area's plan: its cover, the tiles of each part, its cells and years, and the estimates."""

    area: Area
    cover: Cover
    tiles: tuple[PlannedTiles, ...]
    years: tuple[int, ...]
    cells: int
    grid_cells: int
    warnings: tuple[str, ...] = field(default=())

    def download_bytes(self) -> tuple[float, list[str], list[str]]:
        """Bytes to download, the providers whose size is estimated, and those with no size at all."""
        total, estimated, unknown = 0.0, [], []
        for planned in self.tiles:
            if planned.provider.local:
                continue
            if planned.bytes is None:
                unknown.append(planned.provider.id)
                continue
            total += planned.bytes
            if planned.estimated:
                estimated.append(planned.provider.id)
        return total, sorted(set(estimated)), sorted(set(unknown))

    def structure_bytes(self) -> float:
        """The disk of one structure map of the area's grid, uncompressed, with its overviews."""
        return self.grid_cells * STRUCTURE_BAND_COUNT * STRUCTURE_BYTES * OVERVIEW_FACTOR


def check_years(years: Sequence[int]) -> tuple[int, ...]:
    """The years asked, each an embedding year (ConfigError naming the available years); the latest by default."""
    available = list(EMBEDDING_YEARS)
    chosen = tuple(years) or (available[-1],)
    for year in chosen:
        if year not in available:
            raise ConfigError(f"Year {year} has no embeddings; available: {available[0]}-{available[-1]}")
    return tuple(sorted(set(chosen)))


def _footprints(tiles: Sequence[Tile], provider: Provider, grid_crs: str) -> list[Any]:
    from shapely.geometry import box  # noqa: PLC0415

    boxes = [box(*tile.bounds) for tile in tiles]
    if provider.crs == grid_crs:
        return boxes
    return [reproject(footprint, provider.crs, grid_crs)[0] for footprint in boxes]


def make_plan(area: Area, providers: Sequence[Provider], years: Sequence[int] = (), *, crs: str | None = None
              ) -> Plan:
    """The plan of ``area`` with ``providers``; ``crs`` None or ``auto`` follows the providers (step 7)."""
    chosen_years = check_years(years)
    found = cover(area, providers, crs=crs)  # lists the tiles of each part; the area they miss is uncovered
    planned = []
    for part in found.parts:
        tiles = part.tiles
        rate = part.provider.bytes_per_km2
        if tiles is None:
            planned.append(PlannedTiles(part.provider, part.survey.id, None,
                                        None if rate is None else rate * part.km2, True))
            continue
        known = [t.bytes for t in tiles if t.bytes is not None]
        missing = [t for t in tiles if t.bytes is None]
        size = sum(known) + (sum(_tile_km2(t) for t in missing) * rate if rate is not None else 0.0)
        no_size = bool(missing) and rate is None
        planned.append(PlannedTiles(part.provider, part.survey.id, tuple(tiles), None if no_size else size,
                                    bool(missing)))
    grid = area_grid(area, found.crs)
    cells = int(cell_mask(grid).sum())
    return Plan(area, found, tuple(planned), chosen_years, cells, grid.rows * grid.cols, tuple(_warnings(found)))


def _tile_km2(tile: Tile) -> float:
    left, bottom, right, top = tile.bounds
    return (right - left) * (top - bottom) / 1e6


def _warnings(found: Cover) -> list[str]:
    warnings = []
    nobody = sum(piece.share for piece in found.uncovered if piece.cause == NO_PROVIDER or
                 piece.cause.startswith("small part"))
    if nobody > 0.0005:
        warnings.append(f"No provider covers {nobody:.0%} of the area: add local point clouds (tool 1.3, "
                        "`sfe data providers add-local`) or train elsewhere; maps need no LiDAR inside the area.")
    for piece in found.uncovered:
        if piece.cause.startswith(NO_TILE) and piece.km2 >= MIN_GAP_KM2:
            warnings.append(f"{piece.cause[len(NO_TILE):]} lists no tile for {piece.share:.0%} of the area "
                            f"({piece.km2:,.2f} km2)")
    first = min(EMBEDDING_YEARS)
    for part in found.parts:
        if part.survey.years[1] < first:
            warnings.append(f"the survey {part.survey.id} of {part.provider.id} ({part.survey.years_text()}) is before "
                            f"the first embedding year {first}: its landscapes would be skipped")
    return warnings


def plan_frames(plan: Plan) -> dict[str, Any]:
    """The three layers of a plan as GeoDataFrames in the grid CRS: parts, tiles and uncovered."""
    import geopandas as gpd  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    crs = plan.cover.crs
    parts = gpd.GeoDataFrame({
        "provider": [p.provider.id for p in plan.cover.parts],
        "name": [p.provider.name for p in plan.cover.parts],
        "survey": [p.survey.id for p in plan.cover.parts],
        "years": [p.survey.years_text() for p in plan.cover.parts],
        "share": [round(p.share, 6) for p in plan.cover.parts],
        "km2": [round(p.km2, 4) for p in plan.cover.parts],
        "access": [str(p.provider.access["type"]) for p in plan.cover.parts],
        "verified": [p.provider.verified or "" for p in plan.cover.parts],
        "attribution": [p.provider.attribution for p in plan.cover.parts],
    }, geometry=gpd.GeoSeries([p.geometry for p in plan.cover.parts], crs=crs), crs=crs)
    rows: dict[str, list[Any]] = {"name": [], "provider": [], "survey": [], "year": [], "MB": [], "source": []}
    shapes = []
    for planned in plan.tiles:
        for tile in planned.tiles or ():
            rows["name"].append(tile.name)
            rows["provider"].append(planned.provider.id)
            rows["survey"].append(planned.survey)
            rows["year"].append(tile.year)
            rate = planned.provider.bytes_per_km2
            size = tile.bytes if tile.bytes is not None else (None if rate is None else rate * _tile_km2(tile))
            rows["MB"].append(None if size is None else round(size / 1e6, 1))
            rows["source"].append(tile.source)
            shapes.append(_footprints([tile], planned.provider, crs)[0])
    tiles = gpd.GeoDataFrame({
        "name": pd.Series(rows["name"], dtype=object), "provider": pd.Series(rows["provider"], dtype=object),
        "survey": pd.Series(rows["survey"], dtype=object), "year": pd.Series(rows["year"], dtype="Int64"),
        "MB": pd.Series(rows["MB"], dtype=float), "source": pd.Series(rows["source"], dtype=object),
    }, geometry=gpd.GeoSeries(shapes, crs=crs), crs=crs)
    uncovered = gpd.GeoDataFrame({
        "cause": [u.cause for u in plan.cover.uncovered],
        "km2": [round(u.km2, 4) for u in plan.cover.uncovered],
        "share": [round(u.share, 6) for u in plan.cover.uncovered],
    }, geometry=gpd.GeoSeries([u.geometry for u in plan.cover.uncovered], crs=crs), crs=crs)
    return {"parts": parts, "tiles": tiles, "uncovered": uncovered}


def write_plan(plan: Plan, output: str | Path) -> Path:
    """Write the plan's GeoPackage (layers parts, tiles, uncovered) through a part file."""
    from ..geo.vectors import write_layers  # noqa: PLC0415

    return write_layers(output, plan_frames(plan))


def size_text(size: float) -> str:
    """Bytes as MB below 1 GB, else as GB."""
    return f"{size / 1e6:,.1f} MB" if size < 1e9 else f"{size / 1e9:,.1f} GB"


def _survey_text(survey: Any) -> str:
    years = survey.years_text()
    return years if survey.id == years else f"survey {survey.id}, {years}"


def plan_summary(plan: Plan) -> list[str]:
    """At most five lines: the area and its grid, the providers, the LiDAR, the embeddings, a map's disk."""
    found = plan.cover
    lines = [f"{plan.area.name}: {found.km2:,.2f} km2, {plan.cells:,} cells of 40 m inside; grid {found.crs}"]
    providers = [f"{p.provider.id} {p.share:.0%} ({_survey_text(p.survey)})" for p in found.parts]
    lines.append("providers: " + (", ".join(providers) or "none") + f"; uncovered {found.uncovered_share:.0%}")
    download, estimated, unknown = plan.download_bytes()
    listed = sum(len(t.tiles or ()) for t in plan.tiles if not t.provider.local)
    remote = [t for t in plan.tiles if not t.provider.local]
    if remote:
        text = f"LiDAR to download: {listed} tiles listed"
        text += f", about {size_text(download)}" if download > 0.0 or not unknown else ""
        notes = [f"{', '.join(estimated)} from the nominal size"] if estimated else []
        notes += [f"{', '.join(unknown)} of a size still to be measured"] if unknown else []
        text += f" ({'; '.join(notes)})" if notes else ""
    else:
        text = "LiDAR to download: none"
    local = [t for t in plan.tiles if t.provider.local]
    if local:
        files = sum(len(t.tiles or ()) for t in local)
        text += f"; local: {files} files, {size_text(sum(t.bytes or 0.0 for t in local))} read in place"
    lines.append(text)
    years = ", ".join(str(year) for year in plan.years)
    lines.append(f"embeddings: {years}, from {' and '.join(EMBEDDING_SOURCES)}")
    lines.append(f"a structure map: about {size_text(plan.structure_bytes())} on disk per year, before compression")
    return lines


__all__ = [
    "EMBEDDING_SOURCES",
    "Plan",
    "PlannedTiles",
    "check_years",
    "make_plan",
    "plan_frames",
    "plan_summary",
    "size_text",
    "write_plan",
]
