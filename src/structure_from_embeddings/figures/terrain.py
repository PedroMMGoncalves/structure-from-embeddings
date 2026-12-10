"""Relief under the cell maps: a hillshade of the landscape's terrain model on the 40 m cell grid.

``hillshade`` reads ``<landscape>/mdt_2m.tif``, averages it to 4 m, gives
each pixel without a value that of the nearest pixel with one, and shades it
with a light from the north-west (azimuth 315 degrees, altitude 40 degrees,
vertical exaggeration 1.5); the shade is cropped to the whole cells of the
grid. Where a landscape folder has no terrain model, ``flat_terrain``
gives an even shade on the grid of the cells. ``compose`` lays class colours
over the shade: a class ``k >= 0`` in its colour, tinted by the relief, and
three fills (``TERRAIN_ONLY``, ``NO_DATA``, ``UNCHANGED``) for the rest.

The map sheet (``figures.map_sheet``) draws the terrain model under its
cells at its own resolution instead, with ``relief``: a multidirectional
hillshade (lights from 225, 270, 315 and 360 degrees at 45 degrees, each
weighted by the aspect), averaged to at most ``RELIEF_PIXELS`` a side.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..base.optional import require
from ..base.palette import TERRAIN_DARK, TERRAIN_LIGHT, WASH
from ..geo.grid import CELL_SIZE_M
from .style import pyplot

TERRAIN_FILE = "mdt_2m.tif"
# the shade of flat terrain: the 0.55 mix of TERRAIN_DARK and TERRAIN_LIGHT, i.e. TERRAIN_SWATCH
FLAT_SHADE = 0.55
# fills of compose for cells without a class colour
TERRAIN_ONLY = -1
NO_DATA = -2
UNCHANGED = -3
# the multidirectional relief of the map sheet: lights and their altitude, and the largest side drawn in pixels
MULTI_AZIMUTHS = (225.0, 270.0, 315.0, 360.0)
MULTI_ALTITUDE = 45.0
RELIEF_PIXELS = 3000


@dataclass(frozen=True)
class Terrain:
    """A shade from 0 (dark) to 1 (light), ``up`` pixels per cell side, and its extent in metres."""

    shade: np.ndarray
    extent: tuple[float, float, float, float]  # left, right, bottom, top
    n_rows: int
    n_cols: int
    up: int

    @property
    def shape(self) -> tuple[int, int]:
        """The cell grid (rows, columns)."""
        return self.n_rows, self.n_cols


def hillshade(dem_path: str | Path, factor: int = 2) -> Terrain:
    """The relief of a terrain model at ``factor`` times its pixel, cropped to the whole cells."""
    rasterio = require("rasterio", extra="geo", feature="the relief under the maps")
    from rasterio.enums import Resampling  # noqa: PLC0415

    pyplot()
    from matplotlib.colors import LightSource  # noqa: PLC0415

    with rasterio.open(dem_path) as src:
        pixel = src.res[0]
        n_rows, n_cols = int(src.height * pixel // CELL_SIZE_M), int(src.width * pixel // CELL_SIZE_M)
        dem = src.read(1, out_shape=(src.height // factor, src.width // factor),
                       resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
        left, top = src.bounds.left, src.bounds.top
    dem = nearest_filled(dem)
    step = pixel * factor
    shade = LightSource(azdeg=315, altdeg=40).hillshade(dem, vert_exag=1.5, dx=step, dy=step)
    up = int(CELL_SIZE_M // step)
    extent = (left, left + n_cols * CELL_SIZE_M, top - n_rows * CELL_SIZE_M, top)
    return Terrain(shade[: n_rows * up, : n_cols * up], extent, n_rows, n_cols, up)


def multidirectional_shade(z: np.ndarray, pixel: float) -> np.ndarray:
    """A hillshade from 0 to 1 lit from 225, 270, 315 and 360 degrees at an altitude of 45 degrees, each light
    weighted by the aspect (the more a slope faces across a light, the more that light counts)."""
    dy, dx = np.gradient(z, pixel)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(dy, -dx)
    out, weight = np.zeros_like(z), np.zeros_like(z)
    altitude = np.radians(MULTI_ALTITUDE)
    for azimuth in MULTI_AZIMUTHS:
        a = np.radians(360.0 - azimuth + 90.0)
        shade = np.cos(altitude) * np.cos(slope) + np.sin(altitude) * np.sin(slope) * np.cos(a - aspect)
        w = np.sin(aspect - a) ** 2
        out += w * np.clip(shade, 0, 1)
        weight += w
    result: np.ndarray = out / np.maximum(weight, 1e-6)
    return result


def relief(dem_path: str | Path,
           max_pixels: int = RELIEF_PIXELS) -> tuple[np.ndarray, tuple[float, float, float, float], float]:
    """The multidirectional hillshade of a terrain model, averaged to at most ``max_pixels`` a side, its extent
    (left, right, bottom, top) in the model's CRS and the model's own pixel size. The slopes next to pixels
    without a value are taken from the nearest value; those pixels themselves are NaN in the shade."""
    rasterio = require("rasterio", extra="geo", feature="the relief under the maps")
    from rasterio.enums import Resampling  # noqa: PLC0415

    with rasterio.open(dem_path) as src:
        factor = max(1, int(np.ceil(max(src.height, src.width) / max_pixels)))
        z = src.read(1, out_shape=(src.height // factor, src.width // factor), resampling=Resampling.average,
                     masked=True).astype(float).filled(np.nan)
        bounds, native = src.bounds, float(src.res[0])
    shade = multidirectional_shade(nearest_filled(z), native * factor)
    shade[~np.isfinite(z)] = np.nan
    return shade, (bounds.left, bounds.right, bounds.bottom, bounds.top), native


def nearest_filled(dem: np.ndarray) -> np.ndarray:
    """``dem`` with each pixel without a value (off the data: a reservoir, the edge of the survey) given the
    value of the nearest pixel that has one, so the relief casts no cliff along those edges; all zero when no
    pixel has a value."""
    from scipy import ndimage  # noqa: PLC0415

    missing = ~np.isfinite(dem)
    if not missing.any():
        return dem
    if missing.all():
        return np.zeros_like(dem)
    nearest = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    filled: np.ndarray = dem[tuple(nearest)]
    return filled


def flat_terrain(n_rows: int, n_cols: int) -> Terrain:
    """An even shade on a grid of ``n_rows`` by ``n_cols`` cells, with its extent from the grid origin."""
    extent = (0.0, n_cols * CELL_SIZE_M, 0.0, n_rows * CELL_SIZE_M)
    return Terrain(np.full((n_rows, n_cols), FLAT_SHADE), extent, n_rows, n_cols, 1)


def landscape_terrain(directory: str | Path, rows: np.ndarray, cols: np.ndarray) -> Terrain:
    """The hillshade of ``directory/mdt_2m.tif`` when it exists, else flat terrain around the cells."""
    path = Path(directory) / TERRAIN_FILE
    if not path.is_file():
        return flat_terrain(int(rows.max()) + 1, int(cols.max()) + 1)
    terrain = hillshade(path)
    if rows.max() >= terrain.n_rows or cols.max() >= terrain.n_cols:
        raise DataError(f"cells lie outside the grid of {path} ({terrain.n_rows} x {terrain.n_cols} cells)")
    return terrain


def cell_rows_cols(cell_ids: pd.Series | Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of each ``<landscape>:r<row>:c<col>`` cell id."""
    found = pd.Series(cell_ids, dtype=object).astype(str).str.extract(r":r(\d+):c(\d+)$")
    if found.isna().to_numpy().any():
        raise DataError("cell ids must end in :r<row>:c<col>")
    return found[0].astype(int).to_numpy(), found[1].astype(int).to_numpy()


def on_grid(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, shape: tuple[int, int], fill: int) -> np.ndarray:
    """``values`` placed at their cells of a ``shape`` grid; the other cells hold ``fill``."""
    out = np.full(shape, fill, int)
    out[rows, cols] = values
    return out


def compose(terrain: Terrain, classes: np.ndarray, colours: Sequence[str]) -> np.ndarray:
    """Relief-shaded RGB: class ``k >= 0`` in ``colours[k]``; terrain only, white (no data) or a light wash."""
    pyplot()
    from matplotlib.colors import to_rgb  # noqa: PLC0415

    big = np.repeat(np.repeat(classes, terrain.up, axis=0), terrain.up, axis=1)
    shade = terrain.shade[..., None]
    dark, light, wash = (np.array(to_rgb(colour)) for colour in (TERRAIN_DARK, TERRAIN_LIGHT, WASH))
    rgb = dark + (light - dark) * shade
    tint = 0.80 + 0.20 * shade
    for k, colour in enumerate(colours):
        mask = big == k
        rgb[mask] = (np.array(to_rgb(colour)) * tint)[mask]
    rgb[big == UNCHANGED] = (wash * (0.93 + 0.07 * shade))[big == UNCHANGED]
    rgb[big == NO_DATA] = 1.0
    out: np.ndarray = np.clip(rgb, 0, 1)
    return out


__all__ = [
    "FLAT_SHADE",
    "MULTI_ALTITUDE",
    "MULTI_AZIMUTHS",
    "NO_DATA",
    "RELIEF_PIXELS",
    "TERRAIN_FILE",
    "TERRAIN_ONLY",
    "UNCHANGED",
    "Terrain",
    "cell_rows_cols",
    "compose",
    "flat_terrain",
    "hillshade",
    "landscape_terrain",
    "multidirectional_shade",
    "on_grid",
    "relief",
]
