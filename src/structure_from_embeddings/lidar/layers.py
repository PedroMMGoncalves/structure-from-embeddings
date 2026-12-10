"""Per-cell LiDAR targets on the analysis grid.

Two products, both on square cells aligned with the terrain-model mosaic
(row 0 at the top, column 0 at the left):

- canopy height per cell, from the surface model minus the terrain model;
- counts of ground and vegetation returns per cell and height layer, for all
  returns and for first returns only.

Ground returns are kept on purpose: layer shares and cover must be fractions of
everything the pulses hit in the cell, not of the vegetation returns alone.
They count in the lowest layer whatever their height above the terrain model,
as in the fuel strata: on a slope, or above a terrain lower than the returns,
ground would otherwise be counted as 0.5-2 m vegetation (review F02).
``COUNT_RULES`` numbers the counting rule; a count cache made by another rule
is counted again.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..geo.grid import CELL_SIZE_M, cell_ids, grid_shape

LAYER_EDGES_M = (0.5, 2.0, 4.0, 8.0, 16.0)
LAYER_NAMES = ("0_0p5", "0p5_2", "2_4", "4_8", "8_16", "16_plus")
GROUND_AND_VEGETATION = (2, 3, 4, 5)
GROUND_CLASS = 2
# the rule of the per-cell LiDAR targets, stored in every count cache and numbering the block rule: 1 binned
# ground by height; 2 puts ground in the lowest layer; 3 measures heights above the bilinear terrain (terrain_at)
# instead of the pixel that holds the return; 4 leaves pixels without a first return out of the canopy-height
# statistics and records their share (#84); 5 drops the returns flagged as overlap (#86)
COUNT_RULES = 5
MIN_HEIGHT_M, MAX_HEIGHT_M = -2.0, 60.0
MIN_VALID_FRACTION = 0.8
LOST_FIRST_WARNING = 0.02  # the share of kept returns that may have lost their first, above which a build warns
SPARSE_FIRST = 0.5  # a cell whose first_return_fraction is below this has its height from few pixels
SPARSE_FIRST_WARNING = 0.05  # the share of kept cells below SPARSE_FIRST above which a build warns
SUBCELLS = 4  # every build keeps its counts on 4 x 4 sub-cells of 10 m of the 40 m cells (data.products)


def canopy_height_cells(
    name: str,
    dtm: np.ndarray,
    dsm: np.ndarray,
    *,
    left: float,
    top: float,
    pixel_m: float,
    cell_m: float = CELL_SIZE_M,
) -> pd.DataFrame:
    """Cell table with the 95th percentile of canopy height and its cover above 2 m.

    The valid fraction of a cell is the share of its pixels on the support of
    the data, where the terrain has a value (``lidar.surfaces.finish``). The
    height and the cover are taken over the pixels that also have a surface,
    a first return: a pixel whose canopy only later returns reached would read
    as bare ground (review F05, #84). ``first_return_fraction`` is the share
    of the cell's pixels with a first return. Cells with less than 80% valid
    pixels, without any first return, or with a canopy height above 60 m
    (towers and other artefacts) are left out.
    """
    if dtm.shape != dsm.shape:
        raise DataError(f"terrain {dtm.shape} and surface {dsm.shape} models differ in shape")
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m, cell_m)
    block = round(cell_m / pixel_m)

    def cells_of(raster: np.ndarray) -> np.ndarray:
        raster = raster[: n_rows * block, : n_cols * block]
        return raster.reshape(n_rows, block, n_cols, block).transpose(0, 2, 1, 3).reshape(n_rows, n_cols, -1)

    valid = np.isfinite(cells_of(dtm)).mean(axis=2)
    blocks = cells_of(np.clip(dsm - dtm, 0.0, None))
    finite = np.isfinite(blocks)
    first = finite.mean(axis=2)
    usable = (valid >= MIN_VALID_FRACTION) & (first > 0)
    p95 = np.full((n_rows, n_cols), np.nan)
    cover = np.full((n_rows, n_cols), np.nan)
    if usable.any():
        p95[usable] = np.nanpercentile(blocks[usable], 95, axis=1)
        above = np.where(finite, blocks > 2.0, np.nan)
        cover[usable] = np.nanmean(above[usable], axis=1)
    row, col = np.nonzero(usable & (p95 <= MAX_HEIGHT_M))
    return pd.DataFrame(
        {
            "cell_id": cell_ids(name, row, col, cell_m),
            "landscape": name,
            "row": row,
            "col": col,
            "x_center": left + (col + 0.5) * cell_m,
            "y_center": top - (row + 0.5) * cell_m,
            "height_p95": p95[row, col],
            "cover_chm_2m": cover[row, col],
            "valid_fraction": valid[row, col],
            "first_return_fraction": first[row, col],
        }
    )


def terrain_at(dtm: np.ndarray, x: np.ndarray, y: np.ndarray, *, left: float, top: float,
               pixel_m: float) -> np.ndarray:
    """The terrain under each point, interpolated bilinearly between the pixel centres (review G02).

    A pixel's value stands at its centre: the mean ground of the pixel is
    about the elevation there, and the pixel that holds a return would put it
    up to tan(slope) x 1.4 m too high or too low. In the half pixel between
    the outermost centres and the edge of the grid the planes of the last two
    centres are extended, so a uniform slope is exact there too. A return
    with a neighbour pixel of no value takes the value of its own pixel; one
    on a NoData pixel or outside the grid gets NaN.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n_rows, n_cols = dtm.shape
    out = np.full(x.shape, np.nan)
    pr = np.floor((top - y) / pixel_m).astype(np.int64)
    pc = np.floor((x - left) / pixel_m).astype(np.int64)
    inside = (pr >= 0) & (pr < n_rows) & (pc >= 0) & (pc < n_cols)
    u = (x[inside] - left) / pixel_m - 0.5
    v = (top - y[inside]) / pixel_m - 0.5
    c0 = np.clip(np.floor(u), 0, max(n_cols - 2, 0)).astype(np.int64)
    r0 = np.clip(np.floor(v), 0, max(n_rows - 2, 0)).astype(np.int64)
    c1, r1 = np.minimum(c0 + 1, n_cols - 1), np.minimum(r0 + 1, n_rows - 1)
    fu, fv = u - c0, v - r0
    upper = (1.0 - fu) * dtm[r0, c0].astype(float) + fu * dtm[r0, c1].astype(float)
    lower = (1.0 - fu) * dtm[r1, c0].astype(float) + fu * dtm[r1, c1].astype(float)
    value = (1.0 - fv) * upper + fv * lower
    out[inside] = np.where(np.isfinite(value), value, dtm[pr[inside], pc[inside]].astype(float))
    return out


def count_returns(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    is_first: np.ndarray,
    dtm: np.ndarray,
    *,
    left: float,
    top: float,
    pixel_m: float,
    n_rows: int,
    n_cols: int,
    cell_m: float = CELL_SIZE_M,
    is_ground: np.ndarray | None = None,
    subcells: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Count returns per cell and layer.

    Returns two ``(n_rows * n_cols, n_layers)`` integer arrays: all returns and
    first returns. Height is ``z`` minus the terrain under the point,
    interpolated bilinearly between the pixel centres (``terrain_at``).
    Points outside the terrain model, on a NoData pixel, or with a height
    outside ``[-2, 60]`` m are ignored. ``is_ground`` marks the ground returns,
    which count in the lowest layer whatever their height; without it every
    return is put in the layer of its height. ``subcells``: count on the
    sub-cells of ``count_heights`` instead.
    """
    height = np.asarray(z, float) - terrain_at(dtm, x, y, left=left, top=top, pixel_m=pixel_m)
    return count_heights(x, y, height, is_first, left=left, top=top, n_rows=n_rows, n_cols=n_cols, cell_m=cell_m,
                         is_ground=is_ground, subcells=subcells)


def cell_index(x: np.ndarray, y: np.ndarray, *, left: float, top: float, n_rows: int, n_cols: int,
               cell_m: float = CELL_SIZE_M, subcells: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The row and column of each point on the grid of sub-cells (``subcells`` per side of each cell) and
    whether it lies inside the cells. A point is placed in its cell, then in the sub-cell of that cell it
    falls in (``count_heights``)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    row = np.floor((top - y) / cell_m).astype(np.int64)
    col = np.floor((x - left) / cell_m).astype(np.int64)
    inside = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
    if subcells == 1:
        return row, col, inside
    step = cell_m / subcells
    sub_row = np.clip(np.floor((top - y) / step).astype(np.int64) - row * subcells, 0, subcells - 1)
    sub_col = np.clip(np.floor((x - left) / step).astype(np.int64) - col * subcells, 0, subcells - 1)
    return row * subcells + sub_row, col * subcells + sub_col, inside


def count_heights(
    x: np.ndarray,
    y: np.ndarray,
    height: np.ndarray,
    is_first: np.ndarray,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    cell_m: float = CELL_SIZE_M,
    is_ground: np.ndarray | None = None,
    subcells: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Count returns per cell and layer from their heights above the terrain, as ``count_returns`` does.

    A return with no height (NaN), a height outside ``[-2, 60]`` m or outside
    the cells is ignored. With ``subcells`` s, each cell is split into s x s
    sub-cells (10 m sub-cells of the 40 m cells for s = 4) and the arrays are
    those of the ``n_rows * s`` by ``n_cols * s`` grid of sub-cells: a return
    is placed in its cell as with s = 1, then in the sub-cell of that cell it
    falls in, so the sums of the sub-cells are the counts of the cells exactly.
    """
    n_layers = len(LAYER_NAMES)
    height = np.asarray(height, float)
    is_first = np.asarray(is_first, bool)
    ground = np.zeros(height.size, bool) if is_ground is None else np.asarray(is_ground, bool)
    row, col, inside = cell_index(x, y, left=left, top=top, n_rows=n_rows, n_cols=n_cols, cell_m=cell_m,
                                  subcells=subcells)
    size = n_rows * n_cols * subcells * subcells * n_layers
    good = np.isfinite(height) & (height >= MIN_HEIGHT_M) & (height <= MAX_HEIGHT_M) & inside
    layer = np.where(ground[good], 0, np.searchsorted(np.asarray(LAYER_EDGES_M), height[good], side="right"))
    index = (row[good] * n_cols * subcells + col[good]) * n_layers + layer
    all_counts = np.bincount(index, minlength=size).reshape(-1, n_layers)
    first_counts = np.bincount(index[is_first[good]], minlength=size).reshape(-1, n_layers)
    return all_counts, first_counts


def overlap_flags(points: Any) -> np.ndarray:
    """The LAS 1.4 overlap bit of a chunk of points; all False for a point format without it (before 6).

    A return flagged as overlap belongs to a second flight line over the same
    ground; such returns are dropped in every path (review G05, #86), as the
    surveys that mark the second line by a class (12) already have them dropped.
    """
    if "overlap" in points.point_format.dimension_names:
        return np.asarray(points.overlap, dtype=bool)
    return np.zeros(len(points), dtype=bool)


def dropped_first_returns(
    keep: np.ndarray, classification: np.ndarray, return_number: np.ndarray, number_of_returns: np.ndarray
) -> Counter[int]:
    """Kept returns that may have lost their pulse's first return, by the class of that first return.

    For every first return that is not kept (``keep`` false) in a pulse of
    two or more returns, its later returns may be kept without a first:
    ``number_of_returns - 1`` of them at most. The sum is an upper bound,
    since some later returns may be dropped too (review G04, #85).
    """
    keep, classification = np.asarray(keep, bool), np.asarray(classification)
    number = np.asarray(number_of_returns).astype(np.int64)
    lost = ~keep & (np.asarray(return_number) == 1) & (number >= 2)
    found: Counter[int] = Counter()
    for value in np.unique(classification[lost]):
        found[int(value)] = int((number[lost & (classification == value)] - 1).sum())
    return found


def later_returns(keep: np.ndarray, return_number: np.ndarray, number_of_returns: np.ndarray) -> tuple[int, int]:
    """The kept later returns (return number 2 or more) and the later returns the kept first returns can own
    (``number_of_returns - 1`` for each kept first return): the two counts of the lower bound of
    ``lost_first_bounds``."""
    keep = np.asarray(keep, bool)
    number, total = np.asarray(return_number), np.asarray(number_of_returns).astype(np.int64)
    first = keep & (number == 1)
    return int((keep & (number >= 2)).sum()), int(np.maximum(total[first] - 1, 0).sum())


def lost_first_bounds(kept: int, later: int, owned: int, by_class: dict[int, int]) -> tuple[float, float]:
    """The lower and upper bounds of the share of the kept returns whose pulse's first return was dropped.

    ``later`` kept returns are later returns; the kept first returns can own
    ``owned`` of them, and the dropped first returns (``by_class``, of
    ``dropped_first_returns``) at most the sum of ``by_class``. At least
    ``later - owned`` later returns have no kept first return, and at most
    the smaller of ``later`` and that sum. A second flight line dropped
    whole (class 12 in some surveys) drops the later returns of its pulses
    too: it raises the upper bound, not the lower. The lower bound is
    clamped to the upper where the files hold later returns whose first
    return is in no file.
    """
    if not kept:
        return 0.0, 0.0
    upper = min(later, sum(by_class.values())) / kept
    return min(max(0, later - owned) / kept, upper), upper


def lost_first_message(name: str, kept: int, by_class: dict[int, int], return_numbers: bool, *, later: int,
                       owned: int) -> str | None:
    """The warning of a landscape whose lower bound of kept returns that lost their first is above
    ``LOST_FIRST_WARNING`` (``lost_first_bounds``), naming the classes of the dropped first returns.

    Without return numbers in the point clouds the bounds are not computed,
    and the message says so; below the limit there is no message.
    """
    if not return_numbers:
        return (f"{name}: the point clouds give no return numbers: the share of kept returns whose first "
                "return was dropped is not computed")
    lower, upper = lost_first_bounds(kept, later, owned, by_class)
    if lower <= LOST_FIRST_WARNING:
        return None
    classes = ", ".join(str(value) for value in sorted(by_class))
    return (f"{name}: at least {lower:.1%} (at most {upper:.1%}) of the kept returns belong to pulses whose first "
            f"return was dropped; the dropped first returns are of class {classes}. Those pulses have no first "
            "return among the kept ones, which can bias first-return cover")


def lost_first_line(name: str, kept: int, by_class: dict[int, int], return_numbers: bool, *, later: int,
                    owned: int) -> str | None:
    """The log line of the two bounds of ``lost_first_bounds`` (None without return numbers)."""
    if not return_numbers:
        return None
    lower, upper = lost_first_bounds(kept, later, owned, by_class)
    return (f"{name}: {lower:.2%} to {upper:.2%} of the {kept:,} kept returns belong to pulses whose first "
            "return was dropped")


def lost_first_record(record: dict[str, Any]) -> tuple[float | None, float | None]:
    """The lower and upper bounds of a ``targets/returns.json`` or of the ``lost_first`` of a ``build.json``;
    a record of before the lower bound (``lost_first_bound`` or ``bound`` only) gives (None, upper)."""
    for lower, upper, earlier in (("lost_first_lower", "lost_first_upper", "lost_first_bound"),
                                  ("lower", "upper", "bound")):
        if upper in record:
            return record.get(lower), record.get(upper)
        if earlier in record:
            return None, record.get(earlier)
    return None, None


def sparse_first(name: str, fractions: Any) -> tuple[dict[str, Any], str | None]:
    """The record of the kept cells whose ``first_return_fraction`` is below ``SPARSE_FIRST``, and the warning
    of a landscape where they are more than ``SPARSE_FIRST_WARNING`` of the cells (else None).

    A cell is kept with a single pixel of first return, which then gives
    its ``height_p95`` and ``cover_chm_2m``: the column is the one to filter
    on.
    """
    fractions = np.asarray(fractions, dtype=float)
    cells = int((fractions < SPARSE_FIRST).sum())
    share = cells / fractions.size if fractions.size else 0.0
    record = {"below": SPARSE_FIRST, "cells": cells, "of": int(fractions.size), "share": share}
    if share <= SPARSE_FIRST_WARNING:
        return record, None
    return record, (f"{name}: {cells:,} of the {fractions.size:,} cells kept ({share:.1%}) have a first return in "
                    "fewer than half of their pixels, so their height_p95 and cover_chm_2m rest on few pixels; "
                    "filter on first_return_fraction to leave them out")


def count_laz_returns(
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
    lost_first: dict[str, Any] | None = None,
    subcells: int = 1,
    extraction: Any = None,
    pixels: Any = None,
    window: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """Stream one LAS/LAZ file and count its ground and vegetation returns (not flagged as overlap).

    With ``extraction`` (a ``lidar.extract.Extraction`` of the sub-cells
    from ``window``, the row and column of its first sub-cell) and
    ``pixels`` (``lidar.extract.PixelProducts`` of their 2 m pixels), the
    file's products are accumulated in them (``lidar.extract.extract_chunk``).

    With ``lost_first`` (a dict filled in place) the file's kept returns are
    counted (``kept``) with the later returns the dropped first returns can
    own, by their class (``by_class``, ``dropped_first_returns``), the kept
    later returns (``later``) and those the kept first returns can own
    (``owned``, ``later_returns``): the counts of ``lost_first_bounds``; and
    whether the file gives return numbers (``return_numbers``: any of its
    points, flagged as overlap or not, has one). ``subcells``: count on the
    sub-cells of ``count_heights``.
    """
    import laspy  # noqa: PLC0415

    n_layers = len(LAYER_NAMES)
    all_counts = np.zeros((n_rows * n_cols * subcells * subcells, n_layers), dtype=np.int64)
    first_counts = np.zeros_like(all_counts)
    kept, lost, numbered, later, owned = 0, Counter[int](), False, 0, 0
    with laspy.open(path) as reader:
        week_time = not reader.header.global_encoding.gps_time_type  # GPS week seconds: kept apart
        for chunk in reader.chunk_iterator(chunk_size):
            classification = np.asarray(chunk.classification)
            line = ~overlap_flags(chunk)  # the returns of one flight line: not flagged as overlap
            keep = np.isin(classification, GROUND_AND_VEGETATION) & line
            x, y = np.asarray(chunk.x)[keep], np.asarray(chunk.y)[keep]
            height = np.asarray(chunk.z)[keep] - terrain_at(dtm, x, y, left=left, top=top, pixel_m=pixel_m)
            a, f = count_heights(x, y, height, np.asarray(chunk.return_number)[keep] == 1, left=left, top=top,
                                 n_rows=n_rows, n_cols=n_cols, cell_m=cell_m,
                                 is_ground=classification[keep] == GROUND_CLASS, subcells=subcells)
            all_counts += a
            first_counts += f
            if extraction is not None:
                from .extract import extract_chunk  # noqa: PLC0415

                extract_chunk(extraction, pixels, chunk, keep=keep, height=height,
                              ground=classification == GROUND_CLASS, kept_classes=GROUND_AND_VEGETATION,
                              grid={"left": left, "top": top, "n_rows": n_rows, "n_cols": n_cols, "cell_m": cell_m,
                                    "subcells": subcells, "pixel_m": pixel_m}, window=window,
                              week_time=week_time)
            if lost_first is not None:
                number = np.asarray(chunk.number_of_returns)
                kept += int(keep.sum())
                numbered = numbered or bool((number > 0).any())  # over every point, flagged or not
                lost.update(dropped_first_returns(keep[line], classification[line],
                                                  np.asarray(chunk.return_number)[line], number[line]))
                tally = later_returns(keep, np.asarray(chunk.return_number), number)
                later, owned = later + tally[0], owned + tally[1]
    if lost_first is not None:
        lost_first.update({"kept": kept, "by_class": dict(sorted(lost.items())), "return_numbers": numbered,
                           "later": later, "owned": owned})
    return all_counts, first_counts


__all__ = [
    "COUNT_RULES",
    "GROUND_AND_VEGETATION",
    "GROUND_CLASS",
    "LOST_FIRST_WARNING",
    "LAYER_EDGES_M",
    "LAYER_NAMES",
    "SPARSE_FIRST",
    "SPARSE_FIRST_WARNING",
    "SUBCELLS",
    "canopy_height_cells",
    "cell_index",
    "count_heights",
    "count_laz_returns",
    "count_returns",
    "dropped_first_returns",
    "overlap_flags",
    "later_returns",
    "lost_first_bounds",
    "lost_first_line",
    "lost_first_message",
    "lost_first_record",
    "sparse_first",
    "terrain_at",
]
