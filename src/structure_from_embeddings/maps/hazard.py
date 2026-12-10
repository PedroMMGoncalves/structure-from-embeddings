"""What the structural fire hazard maps share: the caveat, the band, no data, the thresholds and the structure.

``read_structure_bands`` reads the ``cover`` and ``height`` bands of a
GeoTIFF written by ``sfe map predict`` or ``sfe map update``, and
``check_cuts`` refuses thresholds the hazard rules of Fernandes (2009)
(``methods.hazard``) cannot take. The map of ``sfe map hazard --forest``,
with the forest types of any polygon layer, is ``maps.forest_hazard``; the
map of ``sfe map hazard --cos``, with those of the COS 2025 map, is
``maps.cos_hazard``.

The groups describe a structural potential under one simulated scenario, from
predicted structure; they are not an observation of fire behaviour and have
not been checked at the mapped location.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError, DataError
from ..methods.hazard import check_thresholds

HAZARD_WARNING = (
    "Structural potential under one simulated scenario (Fernandes 2009), not an observation of fire behaviour. "
    "From predicted structure; not validated at this location."
)
HAZARD_DESCRIPTION = "structural fire hazard group (Fernandes 2009)"
HAZARD_NODATA = 255
STRUCTURE_BANDS = ("cover", "height")


def check_cuts(cover_cut: float, height_cut: float) -> None:
    """Refuse a cover threshold outside (0, 1) or a height threshold that is not positive (ConfigError)."""
    check_thresholds(cover_cut, height_cut)


def read_structure_bands(path: Path, *, pixel_m: float, pixel_name: str, no_crs: str) -> dict[str, Any]:
    """The grid, the CRS and the cover and height bands of a structure map; missing values are NaN.

    The bands are found by their descriptions. ConfigError for a map without
    them, a rotated grid, cells that are not a whole multiple of ``pixel_m``
    (``pixel_name`` in the message) or no CRS (``no_crs`` ends that message);
    DataError for a file that is missing or not a raster.
    """
    import rasterio  # noqa: PLC0415
    from rasterio.errors import RasterioIOError  # noqa: PLC0415

    if not path.is_file():
        raise DataError(f"structure map not found: {path}")
    try:
        with rasterio.open(path) as source:
            names = list(source.descriptions)
            if not all(band in names for band in STRUCTURE_BANDS):
                found = ", ".join(str(name) for name in names)
                raise ConfigError(f"{path} has no band named cover and height (its bands: {found}); give a "
                                  "map written by sfe map predict or sfe map update")
            transform = source.transform
            if not (transform.b == 0 and transform.d == 0 and transform.a > 0 and transform.e == -transform.a):
                raise ConfigError(f"{path} is not on a north-up grid without rotation ({tuple(transform)[:6]})")
            factor = round(transform.a / pixel_m)
            if factor < 1 or abs(factor * pixel_m - transform.a) > 1e-6:
                raise ConfigError(f"{path} has cells of {transform.a} m, not a whole multiple of the "
                                  f"{pixel_m:g} m {pixel_name}")
            crs = source.crs.to_string() if source.crs is not None else ""
            if not crs:
                raise ConfigError(f"{path} has no CRS{no_crs}")
            values = {}
            for band in STRUCTURE_BANDS:
                grid = source.read(names.index(band) + 1).astype(float)
                if source.nodata is not None:
                    grid[grid == source.nodata] = np.nan
                grid[~np.isfinite(grid)] = np.nan
                values[band] = grid
            return {"transform": transform, "crs": crs, "shape": (source.height, source.width), **values}
    except RasterioIOError as exc:
        raise DataError(f"{path} is not a readable raster: {exc}") from exc



__all__ = [
    "HAZARD_DESCRIPTION",
    "HAZARD_NODATA",
    "HAZARD_WARNING",
    "STRUCTURE_BANDS",
    "check_cuts",
    "read_structure_bands",
]
