"""The ETH global canopy height map of 2020 (Lang et al. 2023, 10 m) in 3-degree tiles.

Tiles are downloaded once to a cache folder and read on a target 10 m grid.
The server answers some tiles with an empty file: a tile that is empty or
cannot be read is not kept in the cache, and the cells it would cover stay
missing (NaN) instead of failing the landscape.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..base.constants import PT_TM06
from .http import download_to

HEIGHT_MAP_URL = (
    "https://libdrive.ethz.ch/index.php/s/cO8or7iOe5dT2Rt/download"
    "?path=%2F3deg_cogs&files=ETH_GlobalCanopyHeight_10m_2020_{tile}_Map.tif"
)
HEIGHT_MAP_NODATA = 255


def height_map_tile(lon: float, lat: float) -> str:
    """Name of the 3-degree ETH tile containing a point, e.g. ``N39W009``."""
    south = int(np.floor(lat / 3.0) * 3)
    west = int(np.floor(lon / 3.0) * 3)
    ns = f"{'N' if south >= 0 else 'S'}{abs(south):02d}"
    ew = f"{'E' if west >= 0 else 'W'}{abs(west):03d}"
    return ns + ew


def readable_tile(path: Path) -> bool:
    """Whether a tile is a file that is not empty and that rasterio opens."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    import rasterio  # noqa: PLC0415
    from rasterio.errors import RasterioError  # noqa: PLC0415

    try:
        with rasterio.open(path) as src:
            return bool(src.count)
    except (RasterioError, OSError):
        return False


def fetch_height_map_tile(tile: str, cache: Path, log: Callable[[str], None] | None = None) -> Path | None:
    """Download one ETH canopy-height tile to the cache (about 400 MB) and return it.

    A cached or downloaded tile that is empty or unreadable is removed, logged,
    and None is returned: the server has no usable tile.
    """
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / f"ETH_GlobalCanopyHeight_10m_2020_{tile}_Map.tif"
    if destination.is_file():
        if readable_tile(destination):
            return destination
        destination.unlink()
        if log is not None:
            log(f"height map tile {tile}: the cached file was empty or unreadable; removed, downloading again")
    download_to(HEIGHT_MAP_URL.format(tile=tile), destination, timeout=300)
    if readable_tile(destination):
        return destination
    destination.unlink(missing_ok=True)
    if log is not None:
        log(f"height map tile {tile}: the server returned an empty or unreadable file; not kept, its cells are missing")
    return None


def height_map_grid(
    bbox: tuple[float, float, float, float],
    transform: Any,
    height: int,
    width: int,
    cache: Path,
    *,
    crs: str = PT_TM06,
    log: Callable[[str], None] | None = None,
) -> np.ndarray:
    """ETH 2020 canopy height on the target 10 m grid, ``(1, H, W)`` in metres; NaN where no tile is usable."""
    import rasterio  # noqa: PLC0415
    from rasterio.vrt import WarpedVRT  # noqa: PLC0415
    from rasterio.warp import Resampling  # noqa: PLC0415

    corners = [(bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[0], bbox[3]), (bbox[2], bbox[3])]
    out = np.full((1, height, width), np.nan, dtype=np.float32)
    for tile in sorted({height_map_tile(lon, lat) for lon, lat in corners}):
        path = fetch_height_map_tile(tile, cache, log)
        if path is None:
            continue
        with (
            rasterio.open(path) as src,
            WarpedVRT(
                src, crs=crs, transform=transform, height=height, width=width,
                resampling=Resampling.nearest, nodata=HEIGHT_MAP_NODATA,
            ) as vrt,
        ):
            values = vrt.read(1).astype(np.float32)
        values[values == HEIGHT_MAP_NODATA] = np.nan
        fill = np.isnan(out[0])
        out[0][fill] = values[fill]
    return out


__all__ = [
    "HEIGHT_MAP_NODATA",
    "HEIGHT_MAP_URL",
    "fetch_height_map_tile",
    "height_map_grid",
    "height_map_tile",
    "readable_tile",
]
