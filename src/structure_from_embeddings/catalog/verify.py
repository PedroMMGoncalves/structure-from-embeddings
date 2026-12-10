"""What a downloaded point cloud is checked against, and the record of a part file that a transfer resumes.

``verify_cloud`` gives why a file is not its tile: the size the server
announced and the index gives, the sha256 of the index, a header laspy reads
with points, a file that is whole (a LAS holds its last point, a LAZ its chunk
table), header bounds that meet the tile, the VLR of a COPC file. A transfer
that stops keeps ``<file>.part`` and, in ``<file>.part.json`` (``part_meta``),
what the server said of it (its ETag and length), which the resumed request
must match. The downloads themselves are ``catalog.fetch``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from ..base.manifest import sha256_file
from .indexes import Tile

BOUNDS_SLACK_M = 50.0  # header bounds within this of the tile still meet it


def _complete(path: Path, header: Any, compressed: bool, size: int) -> str | None:
    """Why the file is cut short (a LAS without its last point, a LAZ without its chunk table), or None."""
    offset = int(header.offset_to_point_data)
    if not compressed:
        need = offset + int(header.point_count) * int(header.point_format.size)
        return None if size >= need else f"it ends at {size:,} bytes, before its last point at {need:,}"
    with path.open("rb") as handle:
        handle.seek(offset)
        raw = handle.read(8)
        table = struct.unpack("<q", raw)[0] if len(raw) == 8 else -2
        if table == -1:  # the writer could not seek back: the offset is the last 8 bytes
            handle.seek(max(size - 8, 0))
            table = struct.unpack("<q", handle.read(8).rjust(8, b"\0"))[0]
    return None if offset + 8 <= table <= size - 8 else "it is cut short: its chunk table lies beyond its end"


def verify_cloud(path: Path, tile: Tile, *, length: int | None = None, fmt: str = "laz") -> str | None:
    """Why a downloaded file is not the tile (size, checksum, header, points, a cut, bounds, COPC), or None."""
    from ..base.optional import require  # noqa: PLC0415

    size = path.stat().st_size
    if length is not None and size != length:
        return f"{size:,} bytes where the server announced {length:,}"
    if tile.bytes is not None and size != tile.bytes:
        return f"{size:,} bytes where the index gives {tile.bytes:,}"
    if tile.sha256 and sha256_file(path) != tile.sha256.lower():
        return "its sha256 is not the one the index gives"
    laspy = require("laspy", extra="lidar", feature="checking downloaded point clouds")
    try:
        with laspy.open(path) as reader:
            header = reader.header
            compressed = bool(header.are_points_compressed)
            vlrs = [(str(vlr.user_id), int(vlr.record_id)) for vlr in header.vlrs]
    except (OSError, ValueError, laspy.errors.LaspyException) as exc:
        return f"it is not a readable LAS/LAZ file ({exc})"
    if int(header.point_count) <= 0:
        return "its header counts no points"
    cut = _complete(path, header, compressed, size)
    if cut:
        return cut
    left, bottom, right, top = tile.bounds
    xs, ys = (float(header.mins[0]), float(header.maxs[0])), (float(header.mins[1]), float(header.maxs[1]))
    if not (xs[0] < right + BOUNDS_SLACK_M and xs[1] > left - BOUNDS_SLACK_M
            and ys[0] < top + BOUNDS_SLACK_M and ys[1] > bottom - BOUNDS_SLACK_M):
        return f"its points ({xs[0]:.0f}-{xs[1]:.0f}, {ys[0]:.0f}-{ys[1]:.0f}) lie outside the tile"
    if (fmt == "copc.laz" or path.name.lower().endswith(".copc.laz")) and ("copc", 1) not in vlrs:
        return "it has no COPC VLR"
    return None


def part_meta(part: Path) -> Path:
    """``<name>.part.json``: what the server said of a transfer that a later one resumes."""
    return part.with_name(part.name + ".json")


def read_part_meta(part: Path) -> dict[str, Any]:
    """The record of a part file (``part_meta``); empty when it is missing or unreadable."""
    try:
        value = json.loads(part_meta(part).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_part_meta(part: Path, value: dict[str, Any]) -> None:
    """Write the record of a part file (``part_meta``)."""
    part.parent.mkdir(parents=True, exist_ok=True)
    part_meta(part).write_text(json.dumps(value), encoding="utf-8")


__all__ = [
    "BOUNDS_SLACK_M",
    "part_meta",
    "read_part_meta",
    "verify_cloud",
    "write_part_meta",
]
