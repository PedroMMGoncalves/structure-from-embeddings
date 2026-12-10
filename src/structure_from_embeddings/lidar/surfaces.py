"""Terrain and surface models from a point cloud.

Used for LiDAR sources that do not come with ready-made rasters. For each
2 m pixel:

- the terrain is the mean height of the ground returns in the pixel. The
  mean, not the minimum: on a 60-degree slope a 2 m pixel spans about 3.5 m
  of elevation, and the lowest return would put the ground too low and the
  canopy too tall;
- pixels without a ground return (under dense canopy, on water) are filled by
  linear interpolation from the ground pixels around the gap. On a slope this
  uses the ground on all sides, where taking the nearest pixel would often
  take the one downslope;
- the surface is the terrain plus the highest first return above the
  terrain, the terrain under each return interpolated bilinearly between the
  pixel centres (``layers.terrain_at``), so a second pass over the points
  (``accumulate_heights``). The highest absolute return would sit at the
  upslope edge of the pixel, about tan(slope) m above the pixel's mean ground
  on a bare slope (review G02). A pixel without a first return has no
  surface (NaN): a canopy seen only by later returns would otherwise read as
  bare ground (review F05, #84);
- returns flagged as overlap (LAS 1.4) are left out: a second flight line
  over the same ground (review G05, #86);
- both are NaN outside the support of the data: the pixels with a return of
  a kept class, or next to one. The terrain raster thus carries the support,
  on which the valid fraction of a cell is measured
  (``layers.canopy_height_cells``), while the cell statistics of the canopy
  height use only the pixels with a first return.

This is a plain gridding, not a filtered terrain model: it relies on the
ground classification already present in the point cloud. It is the rule of
every source, the Portuguese survey included: its published terrain and
surface models are used only for their grid (``SURFACE_RULE`` names the rule
in ``dgt_tiles/terrain_products.json``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..base.errors import DataError
from .layers import GROUND_AND_VEGETATION, GROUND_CLASS, overlap_flags, terrain_at

# the rule above, recorded where published models are replaced and in the rule record of every table
SURFACE_RULE = "mean-ground/highest-first-above-bilinear-terrain/first-returns-only/no-overlap"


def empty_surfaces(n_rows: int, n_cols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arrays to accumulate into: ground height sums, ground counts, surface maxima."""
    return (
        np.zeros((n_rows, n_cols), dtype=np.float64),
        np.zeros((n_rows, n_cols), dtype=np.int64),
        np.full((n_rows, n_cols), -np.inf, dtype=np.float64),
    )


def accumulate(
    ground_sum: np.ndarray,
    ground_count: np.ndarray,
    surface_max: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    classification: np.ndarray,
    is_first: np.ndarray,
    *,
    left: float,
    top: float,
    pixel_m: float,
    seen: np.ndarray | None = None,
) -> None:
    """Add a chunk of points to the running ground sums and surface maxima, in place.

    ``seen`` (boolean, the shape of the grid) marks the pixels that hold a
    return of a kept class, the support of the data (``finish``).
    """
    row = np.floor((top - np.asarray(y, float)) / pixel_m).astype(np.int64)
    col = np.floor((np.asarray(x, float) - left) / pixel_m).astype(np.int64)
    z = np.asarray(z, float)
    classification = np.asarray(classification)
    inside = (
        (row >= 0)
        & (row < ground_sum.shape[0])
        & (col >= 0)
        & (col < ground_sum.shape[1])
        & np.isfinite(z)
        & np.isin(classification, GROUND_AND_VEGETATION)
    )
    ground = inside & (classification == GROUND_CLASS)
    np.add.at(ground_sum, (row[ground], col[ground]), z[ground])
    np.add.at(ground_count, (row[ground], col[ground]), 1)
    first = inside & np.asarray(is_first, bool)
    np.maximum.at(surface_max, (row[first], col[first]), z[first])
    if seen is not None:
        seen[row[inside], col[inside]] = True


def fill_gaps(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill unknown pixels by linear interpolation from the known pixels around them.

    The known pixels that border a gap are triangulated, and each gap pixel
    takes the value of the plane through its triangle, so a gap on a uniform
    slope is filled exactly. Pixels outside the triangulation (gaps reaching
    the edge of the grid) take the nearest known value.
    """
    from scipy.interpolate import LinearNDInterpolator  # noqa: PLC0415

    out = np.where(known, values, np.nan).astype(np.float64)
    missing = ~known
    if not missing.any():
        return out
    border = known & ndimage.binary_dilation(missing, structure=np.ones((3, 3), bool))
    rows, cols = np.nonzero(border)
    if rows.size >= 3 and np.unique(rows).size > 1 and np.unique(cols).size > 1:
        interpolate = LinearNDInterpolator(np.column_stack([rows, cols]), out[rows, cols])
        gap_rows, gap_cols = np.nonzero(missing)
        out[gap_rows, gap_cols] = interpolate(gap_rows, gap_cols)
    still = np.isnan(out)
    if still.any():
        nearest = ndimage.distance_transform_edt(still, return_distances=False, return_indices=True)
        out = out[tuple(nearest)]
    return out


def finish(
    ground_sum: np.ndarray, ground_count: np.ndarray, surface_max: np.ndarray, seen: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Turn the accumulated sums and maxima into terrain and surface models (module docstring).

    The support is the pixels of ``seen`` (or, without it, those with a
    ground or a first return) and their eight neighbours; outside it both
    models are NaN. The surface is NaN where a pixel has no first return.
    """
    has_ground = ground_count > 0
    if not has_ground.any():
        raise DataError("the point cloud has no ground returns inside the grid")
    mean_ground = np.where(has_ground, ground_sum / np.maximum(ground_count, 1), np.nan)
    terrain = fill_gaps(mean_ground, has_ground)
    has_surface = np.isfinite(surface_max)
    returns = has_surface | has_ground if seen is None else seen | has_surface | has_ground
    support = ndimage.binary_dilation(returns, structure=np.ones((3, 3), bool))
    surface = np.where(has_surface, np.maximum(surface_max, terrain), np.nan)
    terrain = np.where(support, terrain, np.nan)
    return terrain.astype(np.float32), surface.astype(np.float32)


def accumulate_heights(
    height_max: np.ndarray,
    terrain: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    classification: np.ndarray,
    is_first: np.ndarray,
    *,
    left: float,
    top: float,
    pixel_m: float,
) -> None:
    """Add a chunk of points to the running highest first return above the bilinear terrain, in place."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    row = np.floor((top - y) / pixel_m).astype(np.int64)
    col = np.floor((x - left) / pixel_m).astype(np.int64)
    first = (
        (row >= 0)
        & (row < height_max.shape[0])
        & (col >= 0)
        & (col < height_max.shape[1])
        & np.isfinite(z)
        & np.isin(np.asarray(classification), GROUND_AND_VEGETATION)
        & np.asarray(is_first, bool)
    )
    height = z[first] - terrain_at(terrain, x[first], y[first], left=left, top=top, pixel_m=pixel_m)
    np.maximum.at(height_max, (row[first], col[first]), height)


def lift_surface(terrain: np.ndarray, surface: np.ndarray, height_max: np.ndarray) -> np.ndarray:
    """The surface of ``finish`` where a pixel has first returns: the terrain plus the highest of them above it.

    ``height_max`` holds the highest first return of each pixel above the
    bilinear terrain (``accumulate_heights``; -inf without one). The surface
    is never below the terrain, and pixels without a first return keep the
    value ``finish`` gave them: none (NaN).
    """
    lifted = np.isfinite(height_max) & np.isfinite(surface)
    return np.where(lifted, terrain + np.maximum(height_max, 0.0), surface).astype(np.float32)


def surfaces_from_laz(
    paths: Iterable[str | Path],
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    pixel_m: float = 2.0,
    chunk_size: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Terrain and surface models on a pixel grid, from LAS/LAZ files, in two passes (module docstring)."""
    import laspy  # noqa: PLC0415

    paths = list(paths)
    ground_sum, ground_count, surface_max = empty_surfaces(n_rows, n_cols)
    seen = np.zeros((n_rows, n_cols), dtype=bool)
    for path in paths:
        with laspy.open(path) as reader:
            for chunk in reader.chunk_iterator(chunk_size):
                line = ~overlap_flags(chunk)
                accumulate(
                    ground_sum,
                    ground_count,
                    surface_max,
                    np.asarray(chunk.x)[line],
                    np.asarray(chunk.y)[line],
                    np.asarray(chunk.z)[line],
                    np.asarray(chunk.classification)[line],
                    np.asarray(chunk.return_number)[line] == 1,
                    left=left,
                    top=top,
                    pixel_m=pixel_m,
                    seen=seen,
                )
    terrain, surface = finish(ground_sum, ground_count, surface_max, seen)
    height_max = np.full((n_rows, n_cols), -np.inf)
    for path in paths:
        with laspy.open(path) as reader:
            for chunk in reader.chunk_iterator(chunk_size):
                line = ~overlap_flags(chunk)
                accumulate_heights(
                    height_max,
                    terrain,
                    np.asarray(chunk.x)[line],
                    np.asarray(chunk.y)[line],
                    np.asarray(chunk.z)[line],
                    np.asarray(chunk.classification)[line],
                    np.asarray(chunk.return_number)[line] == 1,
                    left=left,
                    top=top,
                    pixel_m=pixel_m,
                )
    return terrain, lift_surface(terrain, surface, height_max)


def point_cloud_files(folder: Path) -> dict[str, Path]:
    """The LAS and LAZ files of ``folder``, by lower-case name, whatever the case of their extension.

    One entry per file name: on a case-sensitive file system ``a.laz`` and
    ``a.LAZ`` are the same tile, and the one listed last is kept. Sorted by
    the lower-case name.
    """
    found = {p.name.lower(): p for p in Path(folder).iterdir() if p.suffix.lower() in (".laz", ".las")}
    return dict(sorted(found.items()))


def point_cloud_extent(
    paths: Iterable[str | Path],
) -> tuple[tuple[float, float, float, float], str | None]:
    """Union of the header bounds of LAS/LAZ files, and their CRS when recorded.

    Returns ``(left, bottom, right, top)`` in the files' own coordinates and an
    ``EPSG:xxxx`` string, or ``None`` when the headers carry no usable CRS.
    Only headers are read, so this is fast even for large files.
    """
    import laspy  # noqa: PLC0415

    left = bottom = np.inf
    right = top = -np.inf
    codes: set[str] = set()
    count = 0
    for path in paths:
        with laspy.open(path) as reader:
            header = reader.header
            left, bottom = min(left, header.mins[0]), min(bottom, header.mins[1])
            right, top = max(right, header.maxs[0]), max(top, header.maxs[1])
            try:
                crs = header.parse_crs()
            except Exception:  # noqa: BLE001 - a malformed CRS record is the same as none
                crs = None
            if crs is not None:
                # compound systems (horizontal + vertical) carry the code on the horizontal part
                horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
                code = horizontal.to_epsg()
                if code:
                    codes.add(f"EPSG:{code}")
        count += 1
    if count == 0:
        raise DataError("no point-cloud file given")
    return (float(left), float(bottom), float(right), float(top)), (
        codes.pop() if len(codes) == 1 else None
    )


__all__ = [
    "SURFACE_RULE",
    "accumulate",
    "accumulate_heights",
    "empty_surfaces",
    "fill_gaps",
    "finish",
    "lift_surface",
    "point_cloud_extent",
    "point_cloud_files",
    "surfaces_from_laz",
]
