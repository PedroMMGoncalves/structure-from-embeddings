"""The fuel-strata table of a built landscape: ``fuel_strata_40m.csv``.

``build_fuel_strata`` counts the fuel strata of every cell from the
landscape's point clouds (``lidar.fuelstrata``) and stores the counts with
the Prometheus fuel type of each reading of the rules (``fuel_type_<reading>``)
and the documented one (``fuel_type``). The fuel-type test reads it.

The strata are counted only over a terrain model that the landscape's own
ground returns lie on: when their median height above or below it exceeds
``MAX_GROUND_OFFSET_M``, or the point clouds hold no ground return, the build
stops (review G08). A terrain below the ground returns, such as the
lowest-ground models published for five Portuguese landscapes, would lift
grass into the shrub strata, and one above them sink vegetation into the
lowest stratum; a shift by a single value would not repair either, because
the offset grows with slope. ``sfe evaluate fuels`` reads the tables as they
are: a table counted before this check is not checked again.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..lidar.fuelstrata import (
    DEFAULT_READING,
    FIRST_COLUMNS,
    READINGS,
    STRATA_COLUMNS,
    ground_height_median,
    prometheus_types,
)
from .landscapes import Landscape
from .tables import write_table

FUEL_TABLE = "fuel_strata_40m.csv"
MAX_GROUND_OFFSET_M = 0.1  # the median ground return may lie this far above the terrain model, at most


def build_fuel_strata(
    landscape: Landscape,
    data_root: str | Path,
    laz_dir: str | Path,
    *,
    log: Callable[[str], None] = print,
) -> Path:
    """Count the fuel strata of a built landscape from its point clouds and write the table."""
    from ..geo.grid import cell_ids, grid_shape  # noqa: PLC0415
    from ..geo.rasters import read_surfaces  # noqa: PLC0415
    from ..lidar.fuelstrata import add_strata, count_laz_strata, empty_strata  # noqa: PLC0415

    directory = landscape.directory(data_root)
    files = sorted(p for p in Path(laz_dir).iterdir() if p.suffix.lower() in (".laz", ".las"))
    if not files:
        raise DataError(f"{landscape.name}: no LAS/LAZ file in {laz_dir}")
    dtm, _dsm, left, top, pixel_m = read_surfaces(directory)
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m)
    total = empty_strata(n_rows * n_cols)
    started = time.time()
    for i, path in enumerate(files, 1):
        add_strata(total, count_laz_strata(path, dtm, left=left, top=top, pixel_m=pixel_m,
                                           n_rows=n_rows, n_cols=n_cols))
        if i % 10 == 0 or i == len(files):
            log(f"{landscape.name}: {i} of {len(files)} point-cloud files ({time.time() - started:.0f} s)")
    offset = ground_height_median(total["ground_heights"])
    if not np.isfinite(offset):
        raise DataError(f"{landscape.name}: no ground return (class 2) in the point clouds of {laz_dir}: the fuel "
                        "strata need them, to check the terrain model and to fill the lowest stratum")
    if abs(offset) > MAX_GROUND_OFFSET_M:
        if offset > 0:
            side, effect = "above", "put grass in the shrub strata"
        else:
            side, effect = "below", "sink low vegetation into the lowest stratum"
        raise DataError(
            f"{landscape.name}: the median ground return lies {abs(offset):.2f} m {side} the terrain model, more "
            f"than {MAX_GROUND_OFFSET_M:g} m: the terrain is not that of the ground returns (a published model?), "
            f"and the fuel strata would {effect}. Build the landscape again with `sfe data build` (terrain "
            "gridded from its points), then count its fuel strata"
        )
    cells = np.flatnonzero(total["first"] > 0)
    table = pd.DataFrame({"row": cells // n_cols, "col": cells % n_cols})
    table.insert(0, "cell_id", cell_ids(landscape.name, table["row"], table["col"]))
    for j, column in enumerate(STRATA_COLUMNS):
        table[column] = total["returns"][cells, j]
    for j, column in enumerate(FIRST_COLUMNS):
        table[column] = total["first_strata"][cells, j]
    table["ground"] = total["ground"][cells]
    table["first"] = total["first"][cells]
    table["first_canopy"] = total["first_canopy"][cells]
    table["max_height"] = np.where(np.isfinite(total["max_height"][cells]), total["max_height"][cells], 0.0)
    for reading in READINGS:
        table[f"fuel_type_{reading}"] = prometheus_types(table, reading)
    table["fuel_type"] = table[f"fuel_type_{DEFAULT_READING}"]
    path = directory / FUEL_TABLE
    write_table(table, path)
    shares = table["fuel_type"].value_counts(normalize=True).sort_index()
    log(f"{landscape.name}: wrote {path.name}, fuel types " + ", ".join(f"{k}: {v:.0%}" for k, v in shares.items()))
    return path


__all__ = ["FUEL_TABLE", "MAX_GROUND_OFFSET_M", "build_fuel_strata"]
