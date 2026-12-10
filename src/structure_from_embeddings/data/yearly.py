"""The yearly embedding trajectory of a landscape: ``yearly_40m.parquet``.

``build_yearly_embeddings`` reads the embeddings of every year in a range on
the landscape's 40 m grid and stores ``<data_root>/<name>/yearly_40m.parquet``
(``cell_id`` and one column ``y<year>_<band>`` per year and embedding band,
``year_columns``). The map-age and trajectory tests that read it are in
``trajectory``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import DataError
from ..geo.grid import CELL_SIZE_M, cell_stats, embedding_grid
from ..geo.rasters import read_grid
from .embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS, read_year
from .landscapes import Landscape
from .tables import require_table, write_table

YEARLY_TABLE = "yearly_40m.parquet"
YEARLY_BANDS = (*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS)


def year_columns(year: int) -> list[str]:
    return [f"y{year}_{c}" for c in YEARLY_BANDS]


def build_yearly_embeddings(
    landscape: Landscape,
    data_root: str | Path,
    years: Sequence[int],
    *,
    retries: int = 2,
    log: Callable[[str], None] = print,
) -> Path:
    """Write ``yearly_40m.parquet``: the cell mean of both embeddings for each year.

    A year that cannot be read after the retries stops the landscape: a
    trajectory with a hole would make the years incomparable.
    """
    table = require_table(landscape, data_root, "main")
    destination = landscape.directory(data_root) / YEARLY_TABLE
    cells = pd.read_csv(table, usecols=lambda c: c in ("cell_id", "row", "col") or c in YEARLY_BANDS)
    left, top, n_rows, n_cols = read_grid(landscape.directory(data_root))
    transform, height, width, bounds, factor = embedding_grid(left, top, n_rows, n_cols, CELL_SIZE_M)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    parts = [cells[["cell_id"]].reset_index(drop=True)]
    for year in years:
        if year not in EMBEDDING_YEARS:
            raise DataError(f"no embeddings for {year}")
        if year == landscape.year and all(c in cells.columns for c in YEARLY_BANDS):
            # the flight year is in the table already, averaged the same way
            parts.append(pd.DataFrame(cells[list(YEARLY_BANDS)].to_numpy(np.float32), columns=year_columns(year)))
            continue
        started = time.time()
        ae, te = read_year(landscape, year, bounds, transform, height, width, retries, log)
        mean_ae, _ = cell_stats(ae, rows, cols, factor)
        mean_te, _ = cell_stats(te, rows, cols, factor)
        values = np.hstack([mean_ae, mean_te]).astype(np.float32)
        parts.append(pd.DataFrame(values, columns=year_columns(year)))
        log(f"{landscape.name}: embeddings {year} read ({time.time() - started:.0f} s)")
    write_table(pd.concat(parts, axis=1), destination)
    log(f"{landscape.name}: wrote {destination}")
    return destination


__all__ = ["YEARLY_BANDS", "YEARLY_TABLE", "build_yearly_embeddings", "year_columns"]
