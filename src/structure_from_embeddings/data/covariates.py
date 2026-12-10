"""Terrain, climate and soil for every cell: ``covariates_40m.parquet``.

The covariates the attribution test relates the model's errors to:

- ``ter_*``: elevation, slope, northness and eastness from the LiDAR
  terrain (``landcover.terrain_features``);
- ``clim_*``: CHELSA v2.1 1981-2010 mean temperature, annual precipitation,
  precipitation seasonality and aridity index (about 1 km);
- ``soil_*``: SoilGrids 2.0 topsoil (0-5 cm) clay, sand, organic carbon and
  coarse fragments (250 m).

The remote rasters are read at the cell centres (nearest pixel, one window
per raster, ``sample_remote``).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from .landscapes import Landscape
from .tables import require_table, write_table

COVARIATE_TABLE = "covariates_40m.parquet"
CHELSA = "https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/bio/CHELSA_{v}_1981-2010_V.2.1.tif"
SOILGRIDS = "https://files.isric.org/soilgrids/latest/data/{v}.vrt"
# name: (url, scale, offset), so that value = raw * scale + offset in the stated unit
CLIMATE = {
    "clim_temperature_c": (CHELSA.format(v="bio1"), 0.1, -273.15),
    "clim_precipitation_mm": (CHELSA.format(v="bio12"), 0.1, 0.0),
    "clim_p_seasonality": (CHELSA.format(v="bio15"), 0.1, 0.0),
    "clim_aridity_index": (CHELSA.format(v="ai"), 1.0, 0.0),
}
SOIL = {
    "soil_clay_pct": (SOILGRIDS.format(v="clay/clay_0-5cm_mean"), 0.1, 0.0),
    "soil_sand_pct": (SOILGRIDS.format(v="sand/sand_0-5cm_mean"), 0.1, 0.0),
    "soil_soc_g_kg": (SOILGRIDS.format(v="soc/soc_0-5cm_mean"), 0.1, 0.0),
    "soil_coarse_pct": (SOILGRIDS.format(v="cfvo/cfvo_0-5cm_mean"), 0.1, 0.0),
}


def sample_remote(url: str, x: np.ndarray, y: np.ndarray, crs: str, *, scale: float = 1.0,
                  offset: float = 0.0) -> np.ndarray:
    """Values of a remote raster at points (nearest pixel), read in one window."""
    import rasterio  # noqa: PLC0415
    from pyproj import Transformer  # noqa: PLC0415
    from rasterio.windows import Window  # noqa: PLC0415

    with rasterio.open(f"/vsicurl/{url}") as src:
        tx, ty = Transformer.from_crs(crs, src.crs, always_xy=True).transform(x, y)
        rows, cols = rasterio.transform.rowcol(src.transform, tx, ty)
        rows, cols = np.asarray(rows), np.asarray(cols)
        r0, c0 = rows.min(), cols.min()
        window = Window(c0, r0, cols.max() - c0 + 1, rows.max() - r0 + 1)
        band = src.read(1, window=window, masked=True).astype(float).filled(np.nan)
    return np.asarray(band[rows - r0, cols - c0] * scale + offset)


def build_covariates(landscape: Landscape, data_root: str | Path, *,
                     log: Callable[[str], None] = print) -> Path:
    """Write ``covariates_40m.parquet``: terrain, climate and soil for every cell."""
    from ..geo.rasters import read_surfaces  # noqa: PLC0415
    from .landcover import terrain_features  # noqa: PLC0415

    table = require_table(landscape, data_root, "main")
    cells = pd.read_csv(table, usecols=["cell_id", "row", "col", "x_center", "y_center"])
    dtm, _dsm, _left, _top, pixel_m = read_surfaces(landscape.directory(data_root))
    out = pd.concat([cells[["cell_id"]].reset_index(drop=True),
                     terrain_features(dtm, cells["row"].to_numpy(), cells["col"].to_numpy(),
                                      pixel_m=pixel_m)], axis=1)
    x, y = cells["x_center"].to_numpy(), cells["y_center"].to_numpy()
    for name, (url, scale, offset) in {**CLIMATE, **SOIL}.items():
        out[name] = sample_remote(url, x, y, landscape.crs, scale=scale, offset=offset)
    destination = landscape.directory(data_root) / COVARIATE_TABLE
    write_table(out, destination)
    log(f"{landscape.name}: wrote {destination}")
    return destination


__all__ = ["CHELSA", "CLIMATE", "COVARIATE_TABLE", "SOIL", "SOILGRIDS", "build_covariates", "sample_remote"]
