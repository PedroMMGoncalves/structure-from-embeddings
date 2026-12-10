"""Extra predictors derived from the embeddings.

Three candidates for more skill than the plain cell mean of the embeddings:

- ``context`` (``nb_*``): the mean embedding of the eight neighbouring cells,
  computed from the landscape table, no new data needed;
- ``texture`` (``sd_*``): the standard deviation of the 16 embedding pixels
  inside each 40 m cell, which the mean throws away;
- ``multiyear`` (``my_*``): the mean of the cell embedding over the flight
  year and the years either side, which may damp noise from clouds and
  missing observations.

Texture and multi-year values need the embeddings read again and are stored
in ``<data_root>/<name>/extra_40m.csv``, keyed by ``cell_id``. Context is
computed when the data are loaded.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import DataError
from ..geo.grid import CELL_SIZE_M, cell_stats, embedding_grid
from ..geo.rasters import read_grid
from .embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS, embedding_columns, read_year
from .landscapes import Landscape
from .tables import TABLES, require_table, write_table

EXTRA_TABLE = "extra_40m.csv"


def neighbourhood_means(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Mean of each column over the eight neighbours of every cell, per landscape.

    Missing neighbours (edge of the landscape, cells dropped for too few
    returns) are left out of the mean; a cell with no neighbour at all gets
    its own value. Columns are named ``nb_<column>``.
    """
    out = np.full((len(data), len(columns)), np.nan)
    positions = np.arange(len(data))
    for _, part in data.groupby("landscape", sort=False):
        index = positions[data.index.get_indexer(part.index)]
        rows, cols = part["row"].to_numpy(), part["col"].to_numpy()
        r0, c0 = rows.min(), cols.min()
        shape = (rows.max() - r0 + 3, cols.max() - c0 + 3)  # one cell of padding
        values = part[list(columns)].to_numpy(dtype=float)
        total = np.zeros((*shape, len(columns)))
        count = np.zeros(shape)
        rr, cc = rows - r0 + 1, cols - c0 + 1
        total[rr, cc] = values
        count[rr, cc] = 1.0
        sums = np.zeros((len(part), len(columns)))
        counts = np.zeros(len(part))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                sums += total[rr + dr, cc + dc]
                counts += count[rr + dr, cc + dc]
        with np.errstate(invalid="ignore", divide="ignore"):
            means = sums / counts[:, None]
        out[index] = np.where(counts[:, None] > 0, means, values)
    return pd.DataFrame(out, columns=[f"nb_{c}" for c in columns], index=data.index)


def build_extra_features(
    landscape: Landscape,
    data_root: str | Path,
    *,
    years_either_side: int = 1,
    retries: int = 2,
    log: Callable[[str], None] = print,
) -> Path:
    """Write ``extra_40m.csv``: within-cell spread and the multi-year mean.

    The multi-year mean uses every year from ``year - years_either_side`` to
    ``year + years_either_side`` for which both embeddings can be read, each
    read tried ``retries`` more times before the year is given up; the years
    used are logged and stored in the ``years`` column.
    """
    table = require_table(landscape, data_root, "main")
    cells = pd.read_csv(table, usecols=["cell_id", "row", "col"])
    left, top, n_rows, n_cols = read_grid(landscape.directory(data_root))
    transform, height, width, bounds, factor = embedding_grid(left, top, n_rows, n_cols, CELL_SIZE_M)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    columns = [*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS]
    texture: np.ndarray | None = None
    yearly: list[np.ndarray] = []
    used: list[int] = []
    for year in range(landscape.year - years_either_side, landscape.year + years_either_side + 1):
        if year not in EMBEDDING_YEARS:
            continue
        try:
            ae, te = read_year(landscape, year, bounds, transform, height, width, retries, log)
        except Exception as exc:  # noqa: BLE001 - a missing year is skipped, not fatal
            log(f"{landscape.name}: embeddings for {year} not available ({exc}); skipped")
            if year == landscape.year:
                raise DataError(f"{landscape.name}: no embeddings for the flight year") from exc
            continue
        mean_ae, sd_ae = cell_stats(ae, rows, cols, factor)
        mean_te, sd_te = cell_stats(te, rows, cols, factor)
        yearly.append(np.hstack([mean_ae, mean_te]))
        used.append(year)
        if year == landscape.year:
            texture = np.hstack([sd_ae, sd_te])
        log(f"{landscape.name}: embeddings {year} read")
    if texture is None:
        raise DataError(f"{landscape.name}: no embeddings for the flight year")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        multiyear = np.nanmean(np.stack(yearly), axis=0)
    out = pd.concat(
        [
            cells[["cell_id"]].reset_index(drop=True),
            pd.DataFrame(texture, columns=[f"sd_{c}" for c in columns]),
            pd.DataFrame(multiyear, columns=[f"my_{c}" for c in columns]),
        ],
        axis=1,
    )
    out["years"] = "-".join(str(y) for y in used)
    destination = landscape.directory(data_root) / EXTRA_TABLE
    write_table(out, destination)
    log(f"{landscape.name}: wrote {destination} (years {', '.join(map(str, used))})")
    return destination


def add_extra_features(data: pd.DataFrame, landscape_dirs: dict[str, Path]) -> pd.DataFrame:
    """Join texture and multi-year columns, and add the neighbourhood means."""
    frames = []
    for name, directory in landscape_dirs.items():
        path = Path(directory) / EXTRA_TABLE
        if not path.is_file():
            raise DataError(f"{name}: {path} not found; run `sfe {TABLES['features'].command}` first")
        frames.append(pd.read_csv(path).drop(columns=["years"], errors="ignore"))
    extended = data.merge(pd.concat(frames, ignore_index=True), on="cell_id", how="left")
    base = embedding_columns(data)
    return pd.concat([extended, neighbourhood_means(extended, base)], axis=1)


__all__ = [
    "EXTRA_TABLE",
    "add_extra_features",
    "build_extra_features",
    "neighbourhood_means",
]
