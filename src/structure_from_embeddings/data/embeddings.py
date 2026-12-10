"""Embeddings on the analysis grid.

Each product is read once for the whole landscape, resampled (nearest
neighbour) to a 10 m grid aligned with the cells, and averaged over the pixels
of each cell. All landscapes therefore share one sampling method.

Column names: ``ae_00`` .. ``ae_63`` (AlphaEarth) and ``te_000`` .. ``te_127``
(TESSERA).

``read_year`` reads both products of one year (the extra-feature, yearly and
map-update readers) and ``retried`` is the retry of ``embedding_table``. Both
follow one policy, ``_with_retries``: an error that can recover (a 502 from the
storage server, a dropped connection) is retried after a growing wait, and a
package error (``SFEError``: a year outside the range, a missing tile) or a
missing optional package (``ImportError``) is raised at once. Each keeps its
own waits.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.constants import PT_TM06
from ..base.errors import DataError, SFEError
from ..base.optional import require
from ..geo.grid import CELL_SIZE_M, cell_means, embedding_grid
from .landscapes import Landscape

ALPHAEARTH_COLUMNS = tuple(f"ae_{i:02d}" for i in range(64))
TESSERA_COLUMNS = tuple(f"te_{i:03d}" for i in range(128))
EMBEDDING_PREFIXES = ("ae_", "te_")
# the TESSERA store read, pinned so that a new geotessera with another default variant changes no input; the
# variant is its last part, and a model folder records both (maps.model_folder.embedding_inputs)
TESSERA_STORE = "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate"

logger = logging.getLogger(__name__)


def embedding_columns(table: pd.DataFrame, prefixes: tuple[str, ...] = EMBEDDING_PREFIXES) -> list[str]:
    """Embedding columns present in a table, in table order."""
    return [c for c in table.columns if c.startswith(prefixes)]


def alphaearth_grid(
    bounds: tuple[float, float, float, float],
    year: int,
    transform: Any,
    height: int,
    width: int,
    crs: str = PT_TM06,
) -> np.ndarray:
    """AlphaEarth for ``year`` on the target 10 m grid, as ``(64, H, W)`` floats.

    Inside an entered ``catalog.alphaearth_reader.AlphaEarthReader`` the COGs
    are found from the reader's index and read through the bytes it keeps
    (the tiles of a map share them); the arrays are the same either way.
    """
    import geopandas as gpd  # noqa: PLC0415
    import rasterio  # noqa: PLC0415
    from rasterio.vrt import WarpedVRT  # noqa: PLC0415
    from rasterio.warp import Resampling  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    from ..catalog.alphaearth import (  # noqa: PLC0415
        GCS_ANON_ENV,
        INT8_NODATA,
        dequantize_embeddings,
        find_intersecting_cogs,
        to_vsigs,
    )
    from ..catalog.alphaearth_reader import active_reader  # noqa: PLC0415

    reader = active_reader()
    aoi = gpd.GeoDataFrame(geometry=[box(*bounds)], crs=crs)
    if reader is None:
        import gcsfs  # noqa: PLC0415

        uris = find_intersecting_cogs(aoi, year, fs=gcsfs.GCSFileSystem(token="anon"))
    else:
        uris = reader.cogs(aoi, year)
    if not uris:
        raise DataError(f"no AlphaEarth tile covers the landscape for {year}")
    out = np.full((len(ALPHAEARTH_COLUMNS), height, width), np.nan, dtype=np.float32)
    with rasterio.Env(**GCS_ANON_ENV):
        for uri in uris:
            with (
                rasterio.open(to_vsigs(uri)) if reader is None else reader.open(uri) as src,
                WarpedVRT(
                    src,
                    crs=crs,
                    transform=transform,
                    height=height,
                    width=width,
                    resampling=Resampling.nearest,
                    nodata=INT8_NODATA,
                ) as vrt,
            ):
                quantized = vrt.read().astype(np.int8)
            # one band at a time: dequantising a whole grid at once holds several float64 copies of it
            for band in range(quantized.shape[0]):
                values = dequantize_embeddings(quantized[band]).astype(np.float32)
                fill = np.isnan(out[band])
                out[band][fill] = values[fill]
    return out


def tessera_grid(
    bounds: tuple[float, float, float, float],
    year: int,
    transform: Any,
    height: int,
    width: int,
    crs: str = PT_TM06,
) -> np.ndarray:
    """TESSERA for ``year`` on the target 10 m grid, as ``(128, H, W)`` floats, from the store ``TESSERA_STORE``.

    A pixel no tile covers stays NaN, never 0, and their number is logged as a warning.
    """
    geotessera = require("geotessera", extra="tessera", feature="TESSERA (Python 3.12 or newer)")
    from rasterio.warp import Resampling, reproject, transform_bounds  # noqa: PLC0415

    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
    pad = 0.002
    array, src_transform, src_crs = geotessera.GeoTesseraZarr(store_url=TESSERA_STORE).read_region(
        (west - pad, south - pad, east + pad, north + pad), year
    )
    array = np.asarray(array, dtype=np.float32)
    n_bands = len(TESSERA_COLUMNS)
    if array.ndim != 3:
        raise DataError(f"TESSERA returned an array of shape {array.shape}")
    if array.shape[0] != n_bands and array.shape[-1] == n_bands:
        array = np.moveaxis(array, -1, 0)
    if array.shape[0] != n_bands:
        raise DataError(f"TESSERA returned {array.shape}, expected {n_bands} bands")
    out = np.full((n_bands, height, width), np.nan, dtype=np.float32)
    reproject(
        array,
        out,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=transform,
        dst_crs=crs,
        resampling=Resampling.nearest,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    empty = int(np.isnan(out).all(axis=0).sum())
    if empty:
        logger.warning("TESSERA %s: %d of %d pixels have no value (no tile covers them)", year, empty,
                       height * width)
    return out


def embedding_table(
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    year: int,
    cell_m: float = CELL_SIZE_M,
    crs: str = PT_TM06,
    keep: Path | None = None,
) -> pd.DataFrame:
    """Both embeddings for the given cells, one row per cell, in input order.

    Remote reads that fail (a 502 from the storage server, a dropped
    connection) are retried twice before the error is raised. ``keep``: the
    file where the two grids read are kept at their native 10 m
    (``data.embedding_product``), so that the tables of other cell sizes need
    no read.
    """
    transform, height, width, bounds, factor = embedding_grid(left, top, n_rows, n_cols, cell_m)
    ae_grid = retried(lambda: alphaearth_grid(bounds, year, transform, height, width, crs))
    te_grid = retried(lambda: tessera_grid(bounds, year, transform, height, width, crs))
    if keep is not None:
        from .embedding_product import save_embeddings  # noqa: PLC0415

        save_embeddings(keep, ae_grid, te_grid, left=left, top=top, year=year)
    ae = cell_means(ae_grid, rows, cols, factor)
    te = cell_means(te_grid, rows, cols, factor)
    return pd.DataFrame(np.hstack([ae, te]), columns=[*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS])


def _with_retries(
    read: Callable[[], Any],
    retries: int,
    wait_s: float,
    on_retry: Callable[[Exception], None] | None = None,
) -> Any:
    """``read()``, retried ``retries`` times after waits of ``wait_s``, 2 ``wait_s``, ...

    Only errors that can recover are retried: an ``SFEError`` or an
    ``ImportError`` fails the same way on every attempt, so it is raised at
    once instead of after the waits.
    """
    for attempt in range(retries + 1):
        try:
            return read()
        except (SFEError, ImportError):
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            if attempt == retries:
                raise
            if on_retry is not None:
                on_retry(exc)
            time.sleep(wait_s * (attempt + 1))
    raise AssertionError("unreachable")


def retried(read: Callable[[], Any], retries: int = 2, wait_s: float = 20.0) -> Any:
    """``read()`` under the retry policy of ``_with_retries``, with waits of 20 s and 40 s."""
    return _with_retries(read, retries, wait_s)


def read_year(
    landscape: Landscape,
    year: int,
    bounds: tuple[float, float, float, float],
    transform: object,
    height: int,
    width: int,
    retries: int,
    log: Callable[[str], None],
    wait_s: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Both embeddings of one year, retried: remote reads fail now and then.

    The retry policy is that of ``_with_retries``: a failure on every attempt
    is raised, and a year or tile that does not exist (``DataError``,
    ``ConfigError``) is raised at once, without the waits.
    """

    def read() -> tuple[np.ndarray, np.ndarray]:
        ae = alphaearth_grid(bounds, year, transform, height, width, landscape.crs)
        te = tessera_grid(bounds, year, transform, height, width, landscape.crs)
        return ae, te

    def retrying(exc: Exception) -> None:
        log(f"{landscape.name}: reading {year} failed ({exc}); retrying")

    result: tuple[np.ndarray, np.ndarray] = _with_retries(read, retries, wait_s, retrying)
    return result


__all__ = [
    "ALPHAEARTH_COLUMNS",
    "EMBEDDING_PREFIXES",
    "TESSERA_COLUMNS",
    "TESSERA_STORE",
    "alphaearth_grid",
    "embedding_columns",
    "embedding_table",
    "read_year",
    "retried",
    "tessera_grid",
]
