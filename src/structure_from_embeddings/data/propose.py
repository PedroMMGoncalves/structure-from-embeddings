"""Landscapes proposed inside a study area (SPEC_v1 4.4 tool 1.2).

Squares of a given side, aligned on the 40 m lattice of the area's grid CRS,
are drawn at random with a seed. A square is kept when it lies wholly inside
the area and inside one survey's part of the coverage (``catalog.coverage.cover``:
where the index is read offline, only where the tiles are, the narrow gaps
between the footprints of local files closed), at least 1 km
from every square kept before it and from the landscapes to avoid (those of
the workspace, which ``data add`` would refuse or flag when a square overlaps
or nears one), and, when a forest layer is given, with at
least the minimum share of its cells in a forest type: the share of the 40 m
cells whose dominant value (``data.forest.dominant_values``, the rule of 5.5)
the mapping table gives a type other than ``none``.

Each square has its name, provider, survey, year (the majority year of its
tiles where the index gives one, else the survey's when it has one year,
else none until the points are read), forest share and an estimate of its
download (the tiles it meets, from the index or the entry's bytes per km2).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError, DataError
from ..catalog.budget import estimate_bytes
from ..catalog.coverage import Cover, Part, cover
from ..catalog.indexes import tiles_within
from ..catalog.providers import Provider
from ..geo.area import Area, area_grid, reproject
from ..geo.grid import CELL_SIZE_M
from .landscapes import Landscape, grid_extent
from .user_landscapes import close_gaps

MIN_GAP_M = 1000.0  # squares at least this far apart
SIDE_KM = (0.4, 5.0)
COUNT = (1, 100)
TRIES_PER_SQUARE = 400  # random positions tried for each square asked, in one draw
DRAWS = 8  # draws made, each with its own stream of the seed, until one holds every square asked
LAYER = "landscapes"
AWAY = " and away from the workspace's landscapes"
TOLERANCE_M = 0.01  # a square within this of a part's edge is inside it (reprojected outlines)


@dataclass(frozen=True)
class Forest:
    """A forest layer with its field and mapping table: ``types`` maps a value to its forest type or none."""

    path: Path
    layer: str
    field_name: str
    types: dict[str, str]
    minimum: float = 0.5


@dataclass
class Square:
    """A proposed landscape."""

    name: str
    geometry: Any
    part: Part
    year: int | None
    forest_share: float | None
    est_mb: float | None


@dataclass
class Proposal:
    """What `propose` found: the squares, the area's cover and the warnings."""

    squares: list[Square]
    cover: Cover
    tried: int
    fitted: int  # squares that fitted the coverage, away from the avoided landscapes (before the gap and share)
    warnings: list[str] = field(default_factory=list)
    avoided: int = 0  # landscapes the squares were kept away from


def check_side(size_km: float) -> float:
    """The side in metres: from 0.4 to 5 km and a whole number of 40 m cells (ConfigError otherwise)."""
    if not SIDE_KM[0] <= size_km <= SIDE_KM[1]:
        raise ConfigError(f"--size-km must lie between {SIDE_KM[0]} and {SIDE_KM[1]:g}, not {size_km:g}")
    side = size_km * 1000.0
    if abs(side / CELL_SIZE_M - round(side / CELL_SIZE_M)) > 1e-6:
        raise ConfigError(f"--size-km {size_km:g} is not a multiple of 0.04 km (one 40 m cell)")
    return round(side / CELL_SIZE_M) * CELL_SIZE_M


def slug(text: str) -> str:
    """A name prefix from a layer name: lower case letters, digits and '_', at most 30 characters."""
    found = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:30].strip("_")
    return found or "landscape"


def _forest_share(square: Any, forest: Forest, crs: str) -> float:
    from .forest import dominant_values  # noqa: PLC0415

    west, south, east, north = square.bounds
    cells = round((east - west) / CELL_SIZE_M)
    try:
        values = dominant_values(forest.path, layer=forest.layer, field_name=forest.field_name, left=west, top=north,
                                 n_rows=cells, n_cols=cells, cell_m=CELL_SIZE_M, crs=crs)
    except DataError:
        return 0.0  # no forest polygon meets the square
    typed = np.vectorize(lambda v: forest.types.get(str(v), "none") not in ("none", ""), otypes=[bool])(values)
    return float(typed.mean())


def _year(part: Part, geometry: Any, crs: str) -> int | None:
    if part.tiles:
        years = [t.year for t in tiles_within(list(part.tiles), reproject(geometry, crs, part.provider.crs)[0])
                 if t.year is not None]
        if years:
            return Counter(years).most_common(1)[0][0]
    first, last = part.survey.years
    return first if first == last else None


def _estimate_mb(part: Part, geometry: Any, crs: str) -> float | None:
    provider: Provider = part.provider
    if provider.local:
        return 0.0
    if part.tiles:
        sizes = [estimate_bytes(t, provider) for t in tiles_within(list(part.tiles),
                                                                 reproject(geometry, crs, provider.crs)[0])]
        return None if any(s is None for s in sizes) else round(sum(s or 0 for s in sizes) / 1e6, 1)
    if provider.bytes_per_km2 is None:
        return None
    return round(float(provider.bytes_per_km2 * _tiled_m2(provider, geometry, crs)) / 1e6 / 1e6, 1)


def _tiled_m2(provider: Provider, geometry: Any, crs: str) -> float:
    """The area of the tiles of the entry's grid (``tile.size_m``, on its lines) that ``geometry`` meets, the
    area a download takes; the geometry's own area when the entry gives no tile size.

    A square of 2 km on the 40 m lattice meets up to nine tiles of 1 km, not four: counted by its area, three
    squares were estimated at 0.7 GB, and 3.46 GB were downloaded (toolbox trial).
    """
    size = provider.tile.get("size_m")
    if not size:
        return float(geometry.area)
    width, height = (float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) else (float(size),) * 2
    left, bottom, right, top = reproject(geometry, crs, provider.crs)[0].bounds
    columns = math.ceil((right - TOLERANCE_M) / width) - math.floor((left + TOLERANCE_M) / width)
    rows = math.ceil((top - TOLERANCE_M) / height) - math.floor((bottom + TOLERANCE_M) / height)
    return float(max(columns, 1) * max(rows, 1) * width * height)


def _avoided(landscapes: Sequence[Landscape], crs: str, data_root: str | Path | None) -> Any:
    """The ground within ``MIN_GAP_M`` of the grids of ``landscapes`` (built grids where ``data_root`` holds
    them), in ``crs``, prepared; None without a landscape."""
    if not landscapes:
        return None
    import shapely  # noqa: PLC0415
    from rasterio.warp import transform_bounds  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    boxes = []
    for landscape in landscapes:
        bounds = grid_extent(landscape, data_root)
        if landscape.crs != crs:
            bounds = transform_bounds(landscape.crs, crs, *bounds)
        boxes.append(box(*bounds))
    ground = shapely.union_all(boxes).buffer(MIN_GAP_M - TOLERANCE_M)
    shapely.prepare(ground)
    return ground


def propose(area: Area, providers: Sequence[Provider], *, n: int = 12, size_km: float = 2.0, seed: int = 2027,
            forest: Forest | None = None, crs: str | None = None, prefix: str | None = None,
            avoid: Sequence[Landscape] = (), data_root: str | Path | None = None) -> Proposal:
    """Draw ``n`` squares inside the area (module docstring); DataError when no survey holds a full square.

    The squares are named ``<prefix>_01``, ... after ``prefix`` (the area's layer name when None), made a slug.
    A square within ``MIN_GAP_M`` of the grid of a landscape of ``avoid`` is not drawn: 1.2 proposed squares
    over the workspace's landscapes, which 1.4 then refused (toolbox trial).
    """
    import shapely  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    if not COUNT[0] <= n <= COUNT[1]:
        raise ConfigError(f"--n must lie between {COUNT[0]} and {COUNT[1]}, not {n}")
    side = check_side(size_km)
    found = cover(area, providers, crs=crs)
    grid = area_grid(area, found.crs)
    # the gaps between the footprints of local files are closed, as `data add --aoi` closes them
    parts = [(part, close_gaps(part.geometry, grid.geometry).buffer(TOLERANCE_M)) for part in found.parts]
    for _part, outline in parts:
        shapely.prepare(outline)
    steps_x = grid.cols - round(side / CELL_SIZE_M)
    steps_y = grid.rows - round(side / CELL_SIZE_M)
    avoided = _avoided(avoid, found.crs, data_root)
    homes: dict[tuple[float, float], Part | None] = {}
    shares: dict[tuple[float, float], float] = {}

    def draw(rng: np.random.Generator) -> tuple[list[tuple[Any, Part, float | None]], int, int]:
        chosen: list[tuple[Any, Part, float | None]] = []
        tried = fitted = 0
        for _ in range(TRIES_PER_SQUARE * n):
            if len(chosen) == n:
                break
            tried += 1
            west = grid.left + CELL_SIZE_M * int(rng.integers(0, steps_x + 1))
            north = grid.top - CELL_SIZE_M * int(rng.integers(0, steps_y + 1))
            square = box(west, north - side, west + side, north)
            if (west, north) not in homes:
                taken = avoided is not None and avoided.intersects(square)
                homes[(west, north)] = None if taken else next(
                    (part for part, outline in parts if outline.contains(square)), None)
            home = homes[(west, north)]
            if home is None:
                continue
            fitted += 1
            if any(square.distance(other) < MIN_GAP_M for other, _, _ in chosen):
                continue
            share = None
            if forest is not None:
                if (west, north) not in shares:
                    shares[(west, north)] = _forest_share(square, forest, found.crs)
                share = shares[(west, north)]
                if share < forest.minimum:
                    continue
            chosen.append((square, home, share))
        return chosen, tried, fitted

    chosen: list[tuple[Any, Part, float | None]] = []
    tried = fitted = 0
    if steps_x >= 0 and steps_y >= 0 and parts:
        for attempt in range(DRAWS):  # a greedy draw can block itself: draw again, keep the first that is full
            found_now, tried_now, fitted_now = draw(np.random.default_rng([seed, attempt]))
            tried, fitted = tried + tried_now, fitted + fitted_now
            if len(found_now) > len(chosen):
                chosen = found_now
            if len(chosen) == n or fitted_now == 0:
                break
    if fitted == 0:
        away = f" at least {MIN_GAP_M:g} m from the workspace's landscapes" if avoided is not None else ""
        raise DataError(f"No survey covers a full square of {size_km:g} km{away} in {area.name}")
    chosen.sort(key=lambda item: (-item[0].bounds[3], item[0].bounds[0]))
    prefix = slug(prefix or area.name)
    width = max(2, len(str(len(chosen))))
    squares = [Square(f"{prefix}_{number:0{width}d}", square, part, _year(part, square, found.crs), share,
                      _estimate_mb(part, square, found.crs))
               for number, (square, part, share) in enumerate(chosen, 1)]
    warnings = []
    if len(squares) < n:
        what = "the coverage and the forest share" if forest is not None else "the coverage"
        if avoided is not None:
            what += f" at least {MIN_GAP_M:g} m from the workspace's landscapes"
        lower = "the side or the share" if forest is not None else "the side or the number"
        warnings.append(f"Only {len(squares)} of {n} landscapes fit {what}: lower {lower}")
    return Proposal(squares, found, tried, fitted, warnings, len(avoid))


def read_forest(path: str | Path, layer: str | None, field_name: str, table: str | Path, allowed: Collection[str],
                minimum: float) -> Forest:
    """A forest layer and its mapping table, checked as ``map hazard --forest`` checks them."""
    from .forest import layer_fields, read_table  # noqa: PLC0415

    if not 0.0 <= minimum <= 1.0:
        raise ConfigError(f"--min-forest must lie between 0 and 1, not {minimum:g}")
    name, crs, fields = layer_fields(path, layer)
    if crs is None:
        raise ConfigError(f"{path} ({name}) has no coordinate system: define one, then run again")
    if field_name not in fields:
        raise ConfigError(f"Field {field_name} not found in {name} (its fields: {', '.join(fields)})")
    mapping = read_table(table, allowed)
    return Forest(Path(path), name, field_name, dict(mapping.types), minimum)


def proposal_frame(proposal: Proposal) -> Any:
    """The squares as a GeoDataFrame in the grid CRS of the area."""
    import geopandas as gpd  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    squares = proposal.squares
    return gpd.GeoDataFrame({
        "name": pd.Series([s.name for s in squares], dtype=object),
        "provider": pd.Series([s.part.provider.id for s in squares], dtype=object),
        "survey": pd.Series([s.part.survey.id for s in squares], dtype=object),
        "year": pd.Series([s.year for s in squares], dtype="Int64"),
        "forest_share": pd.Series([None if s.forest_share is None else round(s.forest_share, 4) for s in squares],
                                  dtype=float),
        "est_mb": pd.Series([s.est_mb for s in squares], dtype=float),
        "km2": pd.Series([round(s.geometry.area / 1e6, 4) for s in squares], dtype=float),
    }, geometry=gpd.GeoSeries([s.geometry for s in squares], crs=proposal.cover.crs), crs=proposal.cover.crs)


def write_proposal(proposal: Proposal, output: str | Path) -> Path:
    """Write the squares to the layer ``landscapes`` of a GeoPackage, through a part file."""
    from ..geo.vectors import write_layers  # noqa: PLC0415

    return write_layers(output, {LAYER: proposal_frame(proposal)})


def proposal_summary(proposal: Proposal, n: int, size_km: float) -> list[str]:
    squares = proposal.squares
    lines = [f"{len(squares)} of {n} landscapes of {size_km:g} km proposed ({proposal.tried} positions tried, "
             f"{proposal.fitted} inside one survey{AWAY if proposal.avoided else ''}); grid {proposal.cover.crs}"]
    if proposal.avoided:
        lines.append(f"kept {MIN_GAP_M:g} m from the {proposal.avoided} landscape(s) of the workspace")
    by_provider = Counter(f"{s.part.provider.id} {s.part.survey.id}" for s in squares)
    if by_provider:
        lines.append("by survey: " + ", ".join(f"{key} {count}" for key, count in by_provider.items()))
    sizes = [s.est_mb for s in squares if s.est_mb is not None]
    if sizes:
        lines.append(f"about {sum(sizes) / 1000.0:,.1f} GB of point clouds to download"
                     + ("" if len(sizes) == len(squares) else f" for {len(sizes)} of them"))
    shares = [s.forest_share for s in squares if s.forest_share is not None]
    if shares:
        lines.append(f"forest share {min(shares):.0%} to {max(shares):.0%}")
    if math.isfinite(proposal.cover.uncovered_share) and proposal.cover.uncovered_share > 0:
        lines.append(f"{proposal.cover.uncovered_share:.0%} of the area has no provider or no tile")
    return lines


__all__ = [
    "LAYER",
    "MIN_GAP_M",
    "Forest",
    "Proposal",
    "Square",
    "check_side",
    "proposal_frame",
    "proposal_summary",
    "propose",
    "read_forest",
    "slug",
    "write_proposal",
]
