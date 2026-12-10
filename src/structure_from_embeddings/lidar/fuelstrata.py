"""Per-cell fuel strata from the point cloud, for the Prometheus fuel types.

The structure layers (``layers.py``) start at 0.5 m and do not separate low
from medium shrubs. The Prometheus fuel types do: their LiDAR rules
(García-Cimarras, Manzanera and Valbuena 2023, Croatian Journal of Forest
Engineering 44(1), doi:10.5552/crojfe.2023.1689) use vegetation returns in
the strata 0-0.3, 0.3-0.6, 0.6-2, 2-4 and above 4 m, canopy cover as the
share of first returns above 4 m, and the highest return of the cell.

Per cell this module counts:

- returns in each stratum, all returns: vegetation (classes 3, 4 and 5) by
  height, and ground (class 2) always in the lowest stratum. The national
  surveys classify returns near the ground as ground (in a Portuguese survey,
  under 1% of vegetation returns lie below 0.3 m), so without them the lowest
  stratum would be empty and grass and bare understory could not be told
  apart; ground returns up to 0.9 m above a 2 m terrain model would otherwise
  fall in the low-shrub stratum;
- the same for first returns only (``first_strata``), whose shares are the
  cover of each stratum as seen from above;
- all ground returns (``ground``), so that the vegetation alone can be
  recovered;
- first returns of ground and vegetation (classes 2 to 5), and those above 4 m;
- the maximum height of a vegetation return;
- the heights of the ground returns above the terrain model, in 1 cm bins
  from -1 to +1 m (``ground_heights``; those beyond go to the end bins), so
  that a build can tell whether the terrain is that of its ground returns
  (``ground_height_median``).

The published rules do not say how ground returns are treated, and the
surveys classify ground differently, so the counts keep what is needed for
each reading (``prometheus_types``).

Heights are above the terrain model of the landscape, interpolated
bilinearly between its pixel centres (``layers.terrain_at``), as for the layers.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..geo.grid import CELL_SIZE_M
from .layers import MAX_HEIGHT_M, MIN_HEIGHT_M, overlap_flags, terrain_at

if TYPE_CHECKING:
    import pandas as pd

STRATA_EDGES_M = (0.3, 0.6, 2.0, 4.0)
STRATA_NAMES = ("0_0p3", "0p3_0p6", "0p6_2", "2_4", "4_plus")
VEGETATION = (3, 4, 5)
GROUND = 2
CANOPY_M = 4.0
# the ground-return heights of the histogram: 1 cm bins from -1 to +1 m
GROUND_HEIGHTS_M = (-1.0, 1.0)
GROUND_HEIGHT_BIN_M = 0.01
GROUND_HEIGHT_BINS = round((GROUND_HEIGHTS_M[1] - GROUND_HEIGHTS_M[0]) / GROUND_HEIGHT_BIN_M)


def empty_strata(n_cells: int) -> dict[str, np.ndarray]:
    return {
        "returns": np.zeros((n_cells, len(STRATA_NAMES)), np.int64),
        "first_strata": np.zeros((n_cells, len(STRATA_NAMES)), np.int64),
        "ground": np.zeros(n_cells, np.int64),
        "first": np.zeros(n_cells, np.int64),
        "first_canopy": np.zeros(n_cells, np.int64),
        "max_height": np.full(n_cells, -np.inf),
        "ground_heights": np.zeros(GROUND_HEIGHT_BINS, np.int64),
    }


def count_strata(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    classification: np.ndarray,
    is_first: np.ndarray,
    dtm: np.ndarray,
    *,
    left: float,
    top: float,
    pixel_m: float,
    n_rows: int,
    n_cols: int,
    cell_m: float = CELL_SIZE_M,
) -> dict[str, np.ndarray]:
    """Fuel-strata counts for one batch of points, arrays of ``n_rows * n_cols`` cells."""
    n_cells = n_rows * n_cols
    out = empty_strata(n_cells)
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    classification, is_first = np.asarray(classification), np.asarray(is_first, bool)
    pr = np.floor((top - y) / pixel_m).astype(np.int64)
    pc = np.floor((x - left) / pixel_m).astype(np.int64)
    inside = (pr >= 0) & (pr < dtm.shape[0]) & (pc >= 0) & (pc < dtm.shape[1])
    x, y, z, classification, is_first = (a[inside] for a in (x, y, z, classification, is_first))
    height = z - terrain_at(dtm, x, y, left=left, top=top, pixel_m=pixel_m)
    row = np.floor((top - y) / cell_m).astype(np.int64)
    col = np.floor((x - left) / cell_m).astype(np.int64)
    good = (np.isfinite(height) & (height >= MIN_HEIGHT_M) & (height <= MAX_HEIGHT_M)
            & (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols))
    cell = (row * n_cols + col)[good]
    height, classification, is_first = height[good], classification[good], is_first[good]
    vegetation = np.isin(classification, VEGETATION)
    ground = classification == GROUND
    counted = vegetation | ground
    stratum = np.where(ground, 0, np.searchsorted(np.asarray(STRATA_EDGES_M), height, side="right"))
    n_strata = len(STRATA_NAMES)
    out["returns"] = np.bincount(cell[counted] * n_strata + stratum[counted],
                                 minlength=n_cells * n_strata).reshape(n_cells, n_strata)
    out["ground"] = np.bincount(cell[ground], minlength=n_cells)
    counted = is_first & counted
    out["first_strata"] = np.bincount(cell[counted] * n_strata + stratum[counted],
                                      minlength=n_cells * n_strata).reshape(n_cells, n_strata)
    out["first"] = np.bincount(cell[counted], minlength=n_cells)
    out["first_canopy"] = np.bincount(cell[counted & (height > CANOPY_M)], minlength=n_cells)
    np.maximum.at(out["max_height"], cell[vegetation], height[vegetation])
    bins = np.floor((height[ground] - GROUND_HEIGHTS_M[0]) / GROUND_HEIGHT_BIN_M)
    out["ground_heights"] = np.bincount(np.clip(bins, 0, GROUND_HEIGHT_BINS - 1).astype(np.int64),
                                        minlength=GROUND_HEIGHT_BINS)
    return out


def ground_height_median(histogram: np.ndarray) -> float:
    """The median height of the ground returns above the terrain, from ``ground_heights``; NaN if none.

    Interpolated linearly in the 1 cm bin that holds the middle return.
    """
    counts = np.asarray(histogram, np.int64)
    total = int(counts.sum())
    if total == 0:
        return float("nan")
    cumulative = np.cumsum(counts)
    middle = int(np.searchsorted(cumulative, total / 2.0))
    below = int(cumulative[middle] - counts[middle])
    inside = (total / 2.0 - below) / counts[middle]
    return float(GROUND_HEIGHTS_M[0] + (middle + inside) * GROUND_HEIGHT_BIN_M)


def add_strata(total: dict[str, np.ndarray], part: dict[str, np.ndarray]) -> None:
    total["returns"] += part["returns"]
    total["first_strata"] += part["first_strata"]
    total["ground"] += part["ground"]
    total["first"] += part["first"]
    total["first_canopy"] += part["first_canopy"]
    np.maximum(total["max_height"], part["max_height"], out=total["max_height"])
    total["ground_heights"] += part["ground_heights"]


def count_laz_strata(
    path: str | Path,
    dtm: np.ndarray,
    *,
    left: float,
    top: float,
    pixel_m: float,
    n_rows: int,
    n_cols: int,
    cell_m: float = CELL_SIZE_M,
    chunk_size: int = 1_000_000,
) -> dict[str, np.ndarray]:
    """Stream one LAS/LAZ file and count its fuel strata."""
    import laspy  # noqa: PLC0415

    total = empty_strata(n_rows * n_cols)
    with laspy.open(path) as reader:
        for chunk in reader.chunk_iterator(chunk_size):
            classification = np.asarray(chunk.classification)
            keep = np.isin(classification, (GROUND, *VEGETATION)) & ~overlap_flags(chunk)
            add_strata(total, count_strata(
                np.asarray(chunk.x)[keep], np.asarray(chunk.y)[keep], np.asarray(chunk.z)[keep],
                classification[keep], np.asarray(chunk.return_number)[keep] == 1, dtm,
                left=left, top=top, pixel_m=pixel_m, n_rows=n_rows, n_cols=n_cols, cell_m=cell_m,
            ))
    return total


# ----------------------------------------------------------------------------- Prometheus fuel types
# The decision rules of García-Cimarras, Manzanera and Valbuena (2023) on the counts above.

FUEL_TYPES = {
    1: "grass",
    2: "low shrubs",
    3: "medium shrubs",
    4: "high shrubs",
    5: "forest, no understory",
    6: "forest, understory clear of crowns",
    7: "forest, vertical continuity",
}
# the fuel types in fewer classes: what a fire manager would tell apart first
FUEL_GROUPS = {
    "fuel group": ({1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4},
                   {1: "grass", 2: "shrubs", 3: "forest, no ladder", 4: "forest, ladder"}),
    "cover group": ({1: 1, 2: 2, 3: 2, 4: 2, 5: 3, 6: 3, 7: 3}, {1: "grass", 2: "shrubs", 3: "forest"}),
}
GRASS_SHARE = 0.6
CANOPY_COVER = 0.5
CONTINUITY_MAX_HEIGHT_M = 12.0
STRATA_COLUMNS = [f"returns_{s}" for s in STRATA_NAMES]
FIRST_COLUMNS = [f"first_{s}" for s in STRATA_NAMES]


READINGS = ("all", "vegetation", "first")
DEFAULT_READING = "vegetation"


def strata_counts(strata: pd.DataFrame, reading: str = "all") -> np.ndarray:
    """Counts per stratum under one reading of the rules.

    - ``all``: every return, ground returns in the lowest stratum;
    - ``vegetation``: vegetation returns only (the rules' wording); with
      surveys that class near-ground returns as ground, the lowest stratum is
      nearly empty;
    - ``first``: first returns, ground in the lowest stratum, so that each
      share is the cover of that stratum seen from above.
    """
    if reading == "all":
        return strata[STRATA_COLUMNS].to_numpy(float)
    if reading == "vegetation":
        counts = strata[STRATA_COLUMNS].to_numpy(float).copy()
        counts[:, 0] -= strata["ground"].to_numpy(float)
        return counts
    if reading == "first":
        return strata[FIRST_COLUMNS].to_numpy(float)
    raise ValueError(f"unknown reading {reading!r}; choose one of {READINGS}")


def prometheus_types(strata: pd.DataFrame, reading: str = "all") -> np.ndarray:
    """Fuel type 1-7 per row of a strata table (``build_fuel_strata`` columns)."""
    veg = strata_counts(strata, reading)
    total = veg.sum(axis=1)
    cover = strata["first_canopy"].to_numpy(float) / np.maximum(strata["first"].to_numpy(float), 1.0)
    tall = strata["max_height"].to_numpy(float) > CONTINUITY_MAX_HEIGHT_M
    # strata ranked by their returns; a tie goes to the lower stratum
    order = np.argsort(-veg, axis=1, kind="stable")
    ranked = np.take_along_axis(veg, order, axis=1)
    out = np.zeros(len(strata), np.int64)
    for i in range(len(strata)):
        if total[i] == 0 or veg[i, 0] / total[i] > GRASS_SHARE:
            out[i] = 1
            continue
        modes = [m for m, n in zip(order[i], ranked[i], strict=True) if n > 0]
        if cover[i] < CANOPY_COVER:
            below = [m for m in modes if m < 4]
            out[i] = 1 + (below[0] if below else 0)
            continue
        out[i] = _forest_type(modes, bool(tall[i]))
    return out


def _forest_type(modes: list[int], tall: bool) -> int:
    """Types 5-7 under a closed canopy (García-Cimarras et al. 2023, step 3).

    ``modes`` are the strata with returns, most populated first (0 = 0-0.3 m,
    4 = above 4 m); ``tall`` is a highest return above 12 m. A stratum with
    no returns cannot be a mode, so a canopy with nothing under it is type 5.
    """
    if not modes:
        return 5
    first = modes[0]
    if first != 4:
        return {0: 5, 1: 6}.get(first, 6 if tall else 7)
    if len(modes) < 2:
        return 5
    second = modes[1]
    if second != 3:
        return {0: 5, 1: 6}.get(second, 6 if tall else 7)
    if len(modes) < 3:
        return 5
    return {0: 5, 1: 6, 2: 7}[modes[2]]


__all__ = [
    "CANOPY_COVER",
    "CONTINUITY_MAX_HEIGHT_M",
    "DEFAULT_READING",
    "FIRST_COLUMNS",
    "FUEL_GROUPS",
    "FUEL_TYPES",
    "GRASS_SHARE",
    "GROUND_HEIGHTS_M",
    "GROUND_HEIGHT_BINS",
    "GROUND_HEIGHT_BIN_M",
    "READINGS",
    "STRATA_COLUMNS",
    "STRATA_EDGES_M",
    "STRATA_NAMES",
    "add_strata",
    "count_laz_strata",
    "count_strata",
    "empty_strata",
    "ground_height_median",
    "prometheus_types",
    "strata_counts",
]
