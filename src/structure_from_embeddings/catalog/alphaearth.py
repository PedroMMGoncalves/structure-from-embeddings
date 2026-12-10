"""AlphaEarth Foundations annual embeddings from the public GCS bucket.

Adapted from Soil@Int (`soilint/core/catalogs/alphaearth.py`, Apache-2.0).
The product is a 64-band, 10 m annual embedding in the tile's native UTM zone,
stored as signed int8 with companded quantisation. The float value in [-1, 1]
is ``sign(v) * (v / 127.5) ** 2``; ``-128`` is NoData.

This module keeps rasterio/GDAL imports lazy: the dequantisation and UTM helpers
work in the core install, while listing the tiles that intersect an area
requires ``structure-from-embeddings[geo,alphaearth]``. The landscape grids are
read by ``structure_from_embeddings.data.embeddings``.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import ConfigError

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)

DEFAULT_BASE_URI = "gs://alphaearth_foundations/satellite_embedding/v1/annual"
INT8_NODATA = -128
QUANT_DIVISOR = 127.5
_WGS84 = "EPSG:4326"

GCS_ANON_ENV = {
    "GS_NO_SIGN_REQUEST": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
    "VSI_CACHE": "TRUE",
}
"""GDAL configuration for fast, anonymous access to the public bucket."""

_BOUNDS_WORKERS = 32


def dequantize_embeddings(quantized: np.ndarray) -> np.ndarray:
    """Recover the float embedding in [-1, 1] from stored signed int8.

    ``dequant(v) = sign(v) * (v / 127.5) ** 2``; ``-128`` becomes ``NaN``.
    """
    q = np.asarray(quantized, dtype=np.float64)
    nodata = q == INT8_NODATA
    scaled = q / QUANT_DIVISOR
    out = np.sign(q) * scaled * scaled
    out[nodata] = np.nan
    return out


def utm_zone_for_lonlat(lon: float, lat: float) -> str:
    """Return the UTM zone label (e.g. ``29N``) for a lon/lat in degrees."""
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ConfigError(f"lon/lat out of range: ({lon}, {lat})")
    zone = int((lon + 180.0) // 6.0) + 1
    zone = min(max(zone, 1), 60)
    return f"{zone}{'N' if lat >= 0.0 else 'S'}"


def utm_zones_for_aoi(aoi: gpd.GeoDataFrame) -> list[str]:
    """Return the UTM zone label(s) an AOI spans, from its WGS84 bounding box."""
    if aoi.crs is None:
        raise ConfigError("aoi has no CRS; set one before resolving UTM zones")
    _minx, miny, maxx, maxy = (float(v) for v in aoi.to_crs(_WGS84).total_bounds)
    # Sample the longitude span below the 6-degree zone width so intermediate
    # zones are not skipped (Iberia is 29N/30N/31N).
    lons = [float(aoi.to_crs(_WGS84).total_bounds[0]), maxx]
    if maxx > lons[0]:
        step = 3.0
        lons.extend(lons[0] + i * step for i in range(1, int((maxx - lons[0]) // step) + 1))
    return sorted({utm_zone_for_lonlat(lon, lat) for lon in lons for lat in (miny, maxy)})


def to_vsigs(uri: str) -> str:
    for scheme in ("gs://", "gcs://"):
        if uri.startswith(scheme):
            return "/vsigs/" + uri[len(scheme) :]
    return uri


def _scheme(uri: str) -> str:
    return next((scheme for scheme in ("gs://", "gcs://") if uri.startswith(scheme)), "")


def _list_zone_tiffs(zone_dir: str, fs: Any = None) -> list[str]:
    if fs is not None:
        try:
            entries = fs.ls(zone_dir, detail=False)
        except FileNotFoundError:
            return []
        prefix = _scheme(zone_dir)
        return [prefix + str(u).lstrip("/") for u in entries if str(u).endswith((".tif", ".tiff"))]
    from osgeo import gdal  # noqa: PLC0415

    names = gdal.ReadDir(to_vsigs(zone_dir))
    if not names:
        return []
    return [f"{zone_dir}/{name}" for name in names if name.endswith((".tif", ".tiff"))]


def _open_cog(uri: str, fs: Any = None) -> Any:
    import rasterio  # noqa: PLC0415

    if uri.startswith(("gs://", "gcs://")):
        # GDAL's /vsigs performs range reads; opening a gcsfs file-like object
        # would pull the whole COG through Python instead. The anonymous
        # environment must be active while the dataset is opened.
        with rasterio.Env(**GCS_ANON_ENV):
            return rasterio.open(to_vsigs(uri))
    if fs is not None:
        return rasterio.open(fs.open(uri, "rb"))
    return rasterio.open(uri)


def zone_entries(zone_dir: str, fs: Any) -> list[tuple[str, int, str]]:
    """The COGs of a zone folder in the order of its listing: URI, size and version tag.

    The tag is the object's generation (or its etag) when the listing gives
    one, else empty; with the size it tells whether a COG changed.
    """
    try:
        entries = fs.ls(zone_dir, detail=True)
    except FileNotFoundError:
        return []
    prefix = _scheme(zone_dir)
    found = []
    for entry in entries:
        name = str(entry["name"])
        if name.endswith((".tif", ".tiff")):
            tag = entry.get("generation") or entry.get("etag") or ""
            found.append((prefix + name.lstrip("/"), int(entry.get("size") or 0), str(tag)))
    return found


def bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    """Whether two (west, south, east, north) boxes share area."""
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def cog_bounds(uri: str, fs: Any = None) -> tuple[float, float, float, float]:
    """The WGS84 bounds of a COG, read from its header."""
    import rasterio  # noqa: PLC0415
    from rasterio.warp import transform_bounds  # noqa: PLC0415

    with rasterio.Env(**GCS_ANON_ENV), _open_cog(uri, fs) as src:
        west, south, east, north = transform_bounds(src.crs, _WGS84, *src.bounds)
    return west, south, east, north


def _tile_if_overlapping(
    uri: str, *, fs: Any, aoi_box: tuple[float, float, float, float]
) -> str | None:
    return uri if bbox_overlaps(cog_bounds(uri, fs), aoi_box) else None


def aoi_box(aoi: gpd.GeoDataFrame, year: int) -> tuple[float, float, float, float]:
    """The WGS84 box of an AOI, once ``year`` and the AOI's CRS are checked."""
    if year not in EMBEDDING_YEARS:
        raise ConfigError(f"year {year} is outside the AlphaEarth range 2017-2025")
    if aoi.crs is None:
        raise ConfigError("aoi has no CRS")
    bounds = aoi.to_crs(_WGS84).total_bounds
    return (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))


def find_intersecting_cogs(
    aoi: gpd.GeoDataFrame,
    year: int,
    *,
    fs: Any = None,
    base_uri: str = DEFAULT_BASE_URI,
) -> list[str]:
    """List the AlphaEarth COG URIs whose bounds intersect the AOI for ``year``."""
    import rasterio  # noqa: PLC0415

    box = aoi_box(aoi, year)
    hits: list[str] = []
    with rasterio.Env(**GCS_ANON_ENV):
        for zone in utm_zones_for_aoi(aoi):
            zone_dir = f"{base_uri}/{year}/{zone}"
            entries = _list_zone_tiffs(zone_dir, fs)
            if not entries:
                logger.info("AlphaEarth: no tiles for %s/%s", year, zone)
                continue
            worker = partial(_tile_if_overlapping, fs=fs, aoi_box=box)
            with ThreadPoolExecutor(max_workers=min(_BOUNDS_WORKERS, len(entries))) as pool:
                hits.extend(uri for uri in pool.map(worker, entries) if uri is not None)
    return hits


def tile_counts(
    aoi: gpd.GeoDataFrame,
    years: list[int],
    *,
    fs: Any = None,
    base_uri: str = DEFAULT_BASE_URI,
) -> dict[tuple[int, str], int]:
    """The COGs published per year and UTM zone of the AOI, from the zone listings; no COG is opened.

    A count of 0 says the year or zone is not published (yet); the tiles that
    meet the AOI itself are those of ``find_intersecting_cogs``.
    """
    counts: dict[tuple[int, str], int] = {}
    for year in years:
        aoi_box(aoi, year)  # ConfigError for a year outside the range
        for zone in utm_zones_for_aoi(aoi):
            counts[(year, zone)] = len(_list_zone_tiffs(f"{base_uri}/{year}/{zone}", fs))
    return counts


__all__ = [
    "DEFAULT_BASE_URI",
    "GCS_ANON_ENV",
    "aoi_box",
    "bbox_overlaps",
    "cog_bounds",
    "dequantize_embeddings",
    "find_intersecting_cogs",
    "tile_counts",
    "to_vsigs",
    "utm_zone_for_lonlat",
    "utm_zones_for_aoi",
    "zone_entries",
]
