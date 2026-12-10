"""Synthetic LAS/LAZ files for the tests of local point clouds (no licence: every point is made up)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

GPS_EPOCH_UNIX_S = 315964800.0
ADJUSTED_GPS_OFFSET_S = 1.0e9


def write_cloud(
    path: Path,
    left: float,
    bottom: float,
    *,
    size: float = 1000.0,
    crs: int | None = 3763,
    date: dt.date | None = dt.date(2023, 6, 15),
    gps: str = "adjusted",
    points: int = 400,
    seed: int = 0,
) -> Path:
    """A point cloud of ``points`` points spread over the square (left, bottom, size), with its header.

    ``gps``: ``adjusted`` (adjusted standard GPS time on ``date``), ``week``
    (GPS week seconds) or ``none`` (a point format without GPS time).
    """
    import laspy
    import pyproj

    header = laspy.LasHeader(point_format=0 if gps == "none" else 6, version="1.2" if gps == "none" else "1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.array([left, bottom, 0.0])
    if crs is not None:
        header.add_crs(pyproj.CRS.from_epsg(crs))
    if gps == "adjusted":
        header.global_encoding.gps_time_type = laspy.header.GpsTimeType.STANDARD
    las = laspy.LasData(header)
    rng = np.random.default_rng(seed)
    corners = np.array([[left, bottom], [left + size, bottom + size]])
    xy = np.vstack([corners, rng.uniform((left, bottom), (left + size, bottom + size), (points - 2, 2))])
    las.x, las.y = xy[:, 0], xy[:, 1]
    las.z = rng.uniform(100.0, 120.0, points)
    las.classification = np.full(points, 2, dtype=np.uint8)
    if gps == "adjusted":
        assert date is not None
        unix = dt.datetime(date.year, date.month, date.day, 12, tzinfo=dt.UTC).timestamp()
        las.gps_time = np.full(points, unix - GPS_EPOCH_UNIX_S - ADJUSTED_GPS_OFFSET_S)
    elif gps == "week":
        las.gps_time = rng.uniform(0.0, 604800.0, points)
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)
    return path
