"""The terrain model of the context inputs: a DEM raster given by the user, or the Copernicus DEM GLO-30.

``read_dem`` gives the elevation on a grid of square pixels in any projected
CRS, resampled bilinearly from the source: a raster file (any format GDAL
reads, any CRS) or ``copernicus``, the Copernicus DEM GLO-30 (30 m, global,
no account) read as cloud-optimised GeoTIFFs from its public bucket, only
the parts the grid needs. A grid over the sea, where the bucket has no tile,
is NaN. The Copernicus DEM is a surface model from radar: in a forest its
elevation lies partly within the canopy, which smooths the slope it gives.
A model and its maps read the same DEM (``data.context``), so both see the
same terrain.

``dem_record`` names a source as a model records it: the Copernicus id, or
the path of a file with its size and modification time (a national DEM can
be many gigabytes: it is not hashed).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError, DataError
from ..base.optional import require

COPERNICUS = "copernicus"
COPERNICUS_ID = "copernicus-dem-glo30"
COPERNICUS_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
COPERNICUS_CREDIT = "Copernicus DEM GLO-30, produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) " \
                    "Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA"


def copernicus_name(lat: int, lon: int) -> str:
    """The name of the GLO-30 tile whose south-west corner is at whole degrees ``lat``, ``lon``."""
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def copernicus_tiles(west: float, south: float, east: float, north: float) -> Iterator[str]:
    """The URLs of the GLO-30 tiles a WGS84 box touches."""
    for lat in range(math.floor(south), math.floor(north) + 1):
        for lon in range(math.floor(west), math.floor(east) + 1):
            yield COPERNICUS_URL.format(name=copernicus_name(lat, lon))


def check_dem(source: str) -> str:
    """``copernicus`` or the path of an existing raster; ConfigError otherwise."""
    text = str(source).strip()
    if text.lower() == COPERNICUS:
        return COPERNICUS
    if not Path(text).is_file():
        raise ConfigError(f"DEM not found: {text} (give a raster file, or copernicus)")
    return text


def dem_record(source: str) -> dict[str, Any]:
    """The DEM as a model records it: the Copernicus id, or a file's path, size and modification time."""
    if check_dem(source) == COPERNICUS:
        return {"source": COPERNICUS, "id": COPERNICUS_ID, "credit": COPERNICUS_CREDIT}
    path = Path(source)
    stat = path.stat()
    return {"source": str(path), "bytes": stat.st_size, "modified": int(stat.st_mtime)}


def _sources(source: str, crs: str, bounds: tuple[float, float, float, float]) -> list[str]:
    if check_dem(source) != COPERNICUS:
        return [str(source)]
    from rasterio.warp import transform_bounds  # noqa: PLC0415

    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    return [f"/vsicurl/{url}" for url in copernicus_tiles(west, south, east, north)]


def read_dem(
    source: str,
    *,
    left: float,
    top: float,
    rows: int,
    cols: int,
    pixel_m: float,
    crs: str,
    opener: Callable[[str], Any] | None = None,
) -> np.ndarray:
    """The elevation (float32, NaN where the source has none) on ``rows`` x ``cols`` pixels of ``pixel_m``.

    ``opener`` opens a source path (``rasterio.open`` by default); a
    Copernicus tile the bucket lacks (the sea) is skipped.
    """
    rasterio = require("rasterio", extra="geo", feature="the terrain inputs")
    from rasterio.errors import RasterioIOError  # noqa: PLC0415
    from rasterio.transform import Affine  # noqa: PLC0415
    from rasterio.warp import Resampling, reproject  # noqa: PLC0415

    copernicus = check_dem(source) == COPERNICUS
    transform = Affine(pixel_m, 0.0, left, 0.0, -pixel_m, top)
    bounds = (left, top - rows * pixel_m, left + cols * pixel_m, top)
    out = np.full((rows, cols), np.nan, dtype=np.float32)
    opened = 0
    for path in _sources(source, crs, bounds):
        try:
            dataset = (opener or rasterio.open)(path)
        except RasterioIOError:
            if copernicus:
                continue  # no tile: the sea
            raise
        opened += 1
        with dataset:
            part = np.full((rows, cols), np.nan, dtype=np.float32)
            nodata = dataset.nodata
            reproject(source=rasterio.band(dataset, 1), destination=part, src_nodata=nodata, dst_nodata=np.nan,
                      dst_transform=transform, dst_crs=crs, resampling=Resampling.bilinear)
        fill = np.isnan(out) & np.isfinite(part)
        out[fill] = part[fill]
    if not opened and not copernicus:
        raise DataError(f"the DEM {source} could not be read")
    return out


__all__ = ["COPERNICUS", "COPERNICUS_CREDIT", "COPERNICUS_ID", "check_dem", "copernicus_name", "copernicus_tiles",
           "dem_record", "read_dem"]
