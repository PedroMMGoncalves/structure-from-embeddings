"""What the header of a LAS/LAZ/COPC file says, and the date of its points' GPS time.

``read_header`` reads the header only (no points): the bounds, the number of
points, the horizontal CRS as ``EPSG:n`` and its kind, the kind of GPS time
(adjusted standard, week seconds, or none) and the format. ``sample_date``
reads one small chunk of points and gives the date of their median GPS time,
which only adjusted standard GPS time (the LAS 1.4 norm, flagged in the
header) can give. Files are opened for reading only.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import DataError
from ..base.optional import require

GPS_EPOCH_UNIX_S = 315964800.0  # 1980-01-06
ADJUSTED_GPS_OFFSET_S = 1.0e9  # adjusted standard GPS time = GPS seconds - 1e9
SAMPLE_POINTS = 50_000  # points read to date a file
GPS_ADJUSTED, GPS_WEEK, GPS_NONE = "adjusted", "week", "none"


def gps_year(gps_time: np.ndarray, adjusted: bool = True) -> int:
    """Calendar year of the median point time (LAS GPS time, adjusted standard by default)."""
    return gps_date(gps_time, adjusted).year


def gps_date(gps_time: np.ndarray, adjusted: bool = True) -> dt.date:
    """Calendar date (UTC) of the median point time (LAS GPS time, adjusted standard by default)."""
    seconds = float(np.median(gps_time)) + (ADJUSTED_GPS_OFFSET_S if adjusted else 0.0)
    return dt.datetime.fromtimestamp(GPS_EPOCH_UNIX_S + seconds, tz=dt.UTC).date()


@dataclass(frozen=True)
class CloudHeader:
    """The header of one point-cloud file.

    ``crs`` is the horizontal CRS as ``EPSG:n`` (None when the file records
    none, or one without an EPSG code); ``crs_kind`` is ``projected``,
    ``geographic``, ``other`` (projected, not in metres, or without a code)
    or ``none``.
    """

    path: Path
    bounds: tuple[float, float, float, float]
    points: int
    crs: str | None
    crs_kind: str
    gps_time: str
    format: str
    version: str
    bytes: int


def cloud_format(path: str | Path) -> str:
    """``copc.laz``, ``laz`` or ``las``, from the file name."""
    name = Path(path).name.lower()
    if name.endswith(".copc.laz"):
        return "copc.laz"
    return "laz" if name.endswith(".laz") else "las"


def _crs(header: Any) -> tuple[str | None, str]:
    try:
        found = header.parse_crs()
    except Exception:  # noqa: BLE001 - a malformed CRS record is the same as none
        found = None
    if found is None:
        return None, "none"
    horizontal = found.sub_crs_list[0] if found.is_compound else found
    code = horizontal.to_epsg()
    if horizontal.is_geographic:
        return (f"EPSG:{code}" if code else None), "geographic"
    units = {axis.unit_name for axis in horizontal.axis_info}
    if code and horizontal.is_projected and units == {"metre"}:
        return f"EPSG:{code}", "projected"
    return (f"EPSG:{code}" if code else None), "other"


def read_header(path: str | Path) -> CloudHeader:
    """The header of a LAS/LAZ/COPC file; no point is read (DataError when it is not a point cloud)."""
    laspy = require("laspy", extra="lidar", feature="reading point-cloud headers")
    path = Path(path)
    try:
        with laspy.open(path) as reader:
            header = reader.header
            crs, kind = _crs(header)
            has_time = "gps_time" in set(header.point_format.dimension_names)
            if not has_time:
                gps = GPS_NONE
            else:
                gps = GPS_ADJUSTED if header.global_encoding.gps_time_type else GPS_WEEK
            return CloudHeader(
                path=path,
                bounds=(float(header.mins[0]), float(header.mins[1]), float(header.maxs[0]), float(header.maxs[1])),
                points=int(header.point_count), crs=crs, crs_kind=kind, gps_time=gps, format=cloud_format(path),
                version=f"{header.version.major}.{header.version.minor}", bytes=path.stat().st_size,
            )
    except (OSError, ValueError, laspy.errors.LaspyException) as exc:
        raise DataError(f"{path} is not a readable LAS/LAZ file: {exc}") from exc


def sample_date(path: str | Path, points: int = SAMPLE_POINTS) -> dt.date | None:
    """The date of the median GPS time of the first ``points`` points; None unless the time is adjusted standard."""
    laspy = require("laspy", extra="lidar", feature="reading point-cloud dates")
    with laspy.open(Path(path)) as reader:
        names = set(reader.header.point_format.dimension_names)
        if "gps_time" not in names or not reader.header.global_encoding.gps_time_type:
            return None
        chunk = next(iter(reader.chunk_iterator(points)), None)
        if chunk is None or len(chunk) == 0:
            return None
        return gps_date(np.asarray(chunk.gps_time))


__all__ = [
    "ADJUSTED_GPS_OFFSET_S",
    "GPS_ADJUSTED",
    "GPS_EPOCH_UNIX_S",
    "GPS_NONE",
    "GPS_WEEK",
    "SAMPLE_POINTS",
    "CloudHeader",
    "cloud_format",
    "gps_date",
    "gps_year",
    "read_header",
    "sample_date",
]
