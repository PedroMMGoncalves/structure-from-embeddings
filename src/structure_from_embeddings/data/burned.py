"""Burned areas of mainland Portugal (ICNF) on the analysis grid: ``burned_40m.csv``.

The ICNF publishes the national burned-area map as one layer per year from
2009 and three layers for 1975-1989, 1990-1999 and 2000-2008, in EPSG:3763
(the CRS of the Portuguese landscapes). The layers are read as they were
downloaded, zipped shapefiles ``ardida_<period>.zip`` in one folder
(``<data root>/raw/icnf_areas_ardidas`` unless another is given);
``burned_fractions`` gives, per 40 m cell, the share burned in each layer,
from the polygons rasterised on a 10 m grid aligned with the cells, and
``build_burned`` writes ``burned_40m.csv`` (``cell_id`` and one column
``burned_<period>`` per layer) into the landscape folder or a folder apart.

The table is a predictor, not a target: the fire history of the hazard
heads reads it (``data.context.fire_features``), taking only the years
before the survey; the context inputs of a model compute the same shares
from the layers (``data.context.fire_block``). It describes past fires as
mapped by the ICNF and says nothing of fire behaviour.

Restored during 0.3.0 from the code of the fire-susceptibility test
(removed before the release); the computation is unchanged, so
the tables of the reserve and of the targeted landscapes are reproduced.
The download of the layers was not restored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..base.optional import require
from ..geo.grid import CELL_SIZE_M, grid_shape
from .tables import TABLES, write_table

RAW_DIR = Path("raw") / "icnf_areas_ardidas"
BURNED_TABLE = TABLES["burned"].file  # burned_40m.csv
BURNED_PIXEL_M = 10.0
BURNED_CRS = "EPSG:3763"
FLOAT_FORMAT = "%.4g"  # the shares as the tables of the reserve were written


def default_burned_layers(data_root: str | Path) -> Path:
    """The folder of the ICNF layers under a data root: ``<data_root>/raw/icnf_areas_ardidas``."""
    return Path(data_root) / RAW_DIR


def raw_layers(folder: str | Path) -> dict[str, Path]:
    """The layers of a folder by period (``1975_1989``, ..., ``2025``), oldest first; DataError when none."""
    folder = Path(folder)
    layers = {p.stem.removeprefix("ardida_"): p for p in folder.glob("ardida_*.zip")}
    if not layers:
        raise DataError(f"no burned-area layer (ardida_<period>.zip) in {folder}")
    return dict(sorted(layers.items(), key=lambda kv: (int(kv[0][:4]), kv[0])))


def read_layer(path: str | Path, bbox: tuple[float, float, float, float] | None = None) -> Any:
    """The polygons of one layer (a GeoDataFrame), optionally within a box."""
    pyogrio = require("pyogrio", extra="geo", feature="the burned-area layers")

    return pyogrio.read_dataframe(f"/vsizip/{Path(path).as_posix()}", bbox=bbox)


def load_layers(folder: str | Path) -> dict[str, Any]:
    """Every layer of a folder read once (about 100 MB in all), for many landscapes."""
    return {period: read_layer(path) for period, path in raw_layers(folder).items()}


def burned_fractions(
    layers: dict[str, Any],
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    cell_m: float = CELL_SIZE_M,
) -> pd.DataFrame:
    """Share of each cell burned in each layer: one column ``burned_<period>`` per layer.

    ``layers`` maps a period to its polygons (``load_layers``), in the
    grid's CRS; each polygon is rasterised on 10 m pixels (a pixel burned
    when its centre lies inside) and the share is the mean over the 16
    pixels of a cell.
    """
    require("rasterio", extra="geo", feature="the burned-area layers")
    from rasterio.features import rasterize  # noqa: PLC0415
    from rasterio.transform import Affine  # noqa: PLC0415

    right, bottom = left + n_cols * cell_m, top - n_rows * cell_m
    factor = round(cell_m / BURNED_PIXEL_M)
    transform = Affine(BURNED_PIXEL_M, 0.0, left, 0.0, -BURNED_PIXEL_M, top)
    out = {}
    for period, frame in layers.items():
        polygons = frame.cx[left:right, bottom:top]
        shapes = [(g, 1) for g in polygons.geometry if g is not None and not g.is_empty]
        if shapes:
            grid = rasterize(shapes, out_shape=(n_rows * factor, n_cols * factor), transform=transform,
                             fill=0, dtype="uint8")
            share = grid.reshape(n_rows, factor, n_cols, factor).mean(axis=(1, 3))
        else:
            share = np.zeros((n_rows, n_cols))
        out[f"burned_{period}"] = share[rows, cols]
    return pd.DataFrame(out)


def surface_crs(directory: Path) -> str:
    """The CRS of a built landscape's terrain model, as ``EPSG:<code>``; empty without one."""
    rasterio = require("rasterio", extra="geo", feature="the burned-area layers")

    if not (directory / "mdt_2m.tif").is_file():
        return ""
    with rasterio.open(directory / "mdt_2m.tif") as source:
        return str(source.crs)


def build_burned(landscape_dir: Path, layers: dict[str, Any], destination: Path | None = None) -> Path:
    """Write ``burned_40m.csv`` (``cell_id`` and one share per layer) of a built landscape.

    The table goes into the landscape folder, or into ``destination`` when
    given (a folder kept apart from the built landscapes). A landscape whose
    grid is not in EPSG:3763 is refused: the layers cover mainland Portugal.
    """
    from ..geo.rasters import read_surfaces  # noqa: PLC0415

    landscape_dir = Path(landscape_dir)
    table = landscape_dir / "table_40m.csv"
    if not table.is_file():
        raise DataError(f"{landscape_dir.name}: not built ({table} missing)")
    if (crs := surface_crs(landscape_dir)) != BURNED_CRS:
        raise DataError(f"{landscape_dir.name}: grid in {crs or 'no CRS'}, the burned areas are in {BURNED_CRS}")
    cells = pd.read_csv(table, usecols=["cell_id", "row", "col"])
    dtm, _dsm, left, top, pixel_m = read_surfaces(landscape_dir)
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m)
    shares = burned_fractions(layers, cells["row"].to_numpy(), cells["col"].to_numpy(),
                              left=left, top=top, n_rows=n_rows, n_cols=n_cols)
    out = pd.concat([cells[["cell_id"]], shares], axis=1)
    folder = landscape_dir if destination is None else Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    return write_table(out, folder / BURNED_TABLE, float_format=FLOAT_FORMAT)


__all__ = [
    "BURNED_CRS",
    "BURNED_PIXEL_M",
    "BURNED_TABLE",
    "FLOAT_FORMAT",
    "RAW_DIR",
    "build_burned",
    "burned_fractions",
    "default_burned_layers",
    "load_layers",
    "raw_layers",
    "read_layer",
    "surface_crs",
]
