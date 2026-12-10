"""GeoPackages the package writes: several layers at once, through a part file and a rename.

GDAL insists that a GeoPackage ends in ``.gpkg``, so the part of ``x.gpkg``
is ``x.part.gpkg``; it is renamed over ``x.gpkg`` once every layer is
written, and removed when writing fails, so a reader never sees half a file.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..base.optional import require


def part_gpkg(path: str | Path) -> Path:
    """The part file of a GeoPackage: ``x.gpkg`` -> ``x.part.gpkg``."""
    target = Path(path)
    return target.with_name(f"{target.stem}.part{target.suffix or '.gpkg'}")


def write_layers(path: str | Path, layers: Mapping[str, Any], *, empty_type: str = "Polygon") -> Path:
    """Write GeoDataFrames as the layers of a new GeoPackage ``path`` (replaced if it exists).

    An empty frame is still written, as a layer of ``empty_type`` with no feature.
    """
    pyogrio = require("pyogrio", extra="geo", feature="writing a GeoPackage")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = part_gpkg(target)
    part.unlink(missing_ok=True)
    try:
        for name, frame in layers.items():
            extra = {"geometry_type": empty_type} if len(frame) == 0 else {}
            pyogrio.write_dataframe(frame, part, layer=name, driver="GPKG", **extra)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


__all__ = ["part_gpkg", "write_layers"]
