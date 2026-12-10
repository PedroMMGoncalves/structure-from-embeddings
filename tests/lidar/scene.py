"""A synthetic point cloud with known terrain, canopy and noise (T13); every point is made up, no licence.

The terrain is a plane. Ground returns sit at the centre of every 2 m pixel,
so the mean of a pixel's ground returns is the plane at its centre, and a gap
filled by linear interpolation is the plane again. Two canopy discs stand on
it: ``TALL`` (12 m) with no ground return beneath it (a gap in the terrain)
and ``LOW`` (6 m) with its ground returns as second returns. Noise (class 7),
high noise (class 18) and withheld points sit far above the canopy, where a
rule that kept them would put the surface.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import NamedTuple

import numpy as np

GPS_EPOCH_UNIX_S = 315964800.0
ADJUSTED_GPS_OFFSET_S = 1.0e9
PIXEL = 2.0


class Disc(NamedTuple):
    x: float
    y: float
    radius: float
    height: float
    ground_below: bool


def plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 300.0 + 0.05 * (x - 800.0) + 0.02 * (y - 5800.0)


def scene_points(west: float, south: float, east: float, north: float, discs: tuple[Disc, ...], *,
                 canopy_class: int = 5):
    """Points of the box: x, y, z, class, return number, withheld; one ground or canopy return per pixel centre."""
    xs = np.arange(west + PIXEL / 2, east, PIXEL)
    ys = np.arange(south + PIXEL / 2, north, PIXEL)
    gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
    ground_z = plane(gx, gy)
    canopy = np.zeros(gx.size, dtype=float)
    covered_no_ground = np.zeros(gx.size, dtype=bool)
    for disc in discs:
        inside = (gx - disc.x) ** 2 + (gy - disc.y) ** 2 <= disc.radius ** 2
        canopy[inside] = disc.height
        if not disc.ground_below:
            covered_no_ground |= inside
    groups: list[tuple[np.ndarray, ...]] = []

    def add(where: np.ndarray, z: np.ndarray, klass: int, returns: np.ndarray | int, withheld: bool) -> None:
        count = int(where.sum())
        groups.append((gx[where], gy[where], z, np.full(count, klass), np.broadcast_to(returns, count).copy(),
                       np.full(count, withheld)))

    tree = canopy > 0
    add(tree, ground_z[tree] + canopy[tree], canopy_class, 1, False)  # canopy tops: first returns at the disc heights
    # ground: a single (first) return in the open, a second return under the low disc, none under the tall one
    ground = ~covered_no_ground
    add(ground, ground_z[ground], 2, np.where(tree[ground], 2, 1), False)
    # noise far above: class 7, class 18 and a withheld vegetation point every 10th pixel
    pick = np.arange(gx.size) % 10 == 3
    for klass, lift, withheld in ((7, 50.0, False), (18, 45.0, False), (5, 40.0, True)):
        add(pick, ground_z[pick] + lift, klass, 1, withheld)
    x, y, z, cls, ret, held = (np.concatenate(column) for column in zip(*groups, strict=True))
    return x, y, z, cls.astype(np.uint8), ret.astype(np.uint8), held.astype(bool)


def write_tile(path: Path, west: float, south: float, size: float, discs: tuple[Disc, ...], *,
               date: dt.date = dt.date(2023, 7, 10), crs: int | None = 3763, gps: bool = True,
               canopy_class: int = 5) -> Path:
    """One square tile of the scene as a LAS or LAZ file (by its suffix), with adjusted standard GPS time."""
    import laspy
    import pyproj

    x, y, z, cls, ret, held = scene_points(west, south, west + size, south + size, discs, canopy_class=canopy_class)
    header = laspy.LasHeader(point_format=6 if gps else 1, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([west, south, 0.0])
    if crs is not None:
        header.add_crs(pyproj.CRS.from_epsg(crs))
    if gps:
        header.global_encoding.gps_time_type = laspy.header.GpsTimeType.STANDARD
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = cls
    las.return_number = ret
    las.number_of_returns = np.maximum(ret, np.where(ret == 2, 2, 1)).astype(np.uint8)
    las.withheld = held
    unix = dt.datetime(date.year, date.month, date.day, 11, tzinfo=dt.UTC).timestamp()
    las.gps_time = np.full(x.size, unix - GPS_EPOCH_UNIX_S - ADJUSTED_GPS_OFFSET_S)
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)
    return path


# a 520 m landscape (0.27 km2) across the 1000 m lines of x = 1000 and y = 6000 (EPSG:3763 coordinates), so that it
# falls in four blocks; the tall disc sits inside one block, the low one across the block lines
LEFT, TOP, SIDE = 800.0, 6200.0, 520.0
TALL = Disc(900.0, 6140.0, 20.0, 12.0, False)  # the centre of cell (1, 2)
LOW = Disc(1000.0, 6000.0, 50.0, 6.0, True)
DISCS = (TALL, LOW)


def write_scene(folder: Path, *, tile: float = 300.0, suffix: str = ".laz", margin: float = 40.0,
                date: dt.date = dt.date(2023, 7, 10), canopy_class: int = 5) -> list[Path]:
    """The landscape and a margin around it, as square tiles of ``tile`` metres; the canopy in ``canopy_class``."""
    paths = []
    west, south = LEFT - margin, TOP - SIDE - margin
    count = round((SIDE + 2 * margin) / tile)
    for i in range(count):
        for j in range(count):
            x0, y0 = west + i * tile, south + j * tile
            paths.append(write_tile(folder / f"t_{int(x0)}_{int(y0)}{suffix}", x0, y0, tile, DISCS, date=date,
                                    canopy_class=canopy_class))
    return paths
