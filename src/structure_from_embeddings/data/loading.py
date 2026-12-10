"""The multi-landscape table: every landscape's cells with targets and structure types."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ..base.errors import ConfigError, DataError
from .landscapes import Landscape
from .subsample import TRAINING_SAMPLE_SEED, cap_rows
from .tables import other_cell_sizes, read_main_table, root_cell_size
from .targets import N_TYPES, derive_targets, fit_typology, scaled_min_returns


def load_landscapes(
    landscapes: list[Landscape],
    data_root: str | Path,
    n_types: int = N_TYPES,
    reference: Sequence[str] | None = None,
    pool_max_cells: int | None = None,
    float32: bool = False,
) -> pd.DataFrame:
    """Read the tables of several landscapes, derive targets and structure types.

    The structure types are defined by the ``reference`` landscapes (all of
    them by default) and then assigned to every cell. Passing the training
    landscapes as the reference keeps the types, and so every score on those
    landscapes, unchanged when test-only landscapes are added.

    ``pool_max_cells`` keeps at most that many random cells of each pool
    landscape as it is read: pool landscapes only train, on at most that many
    cells, and hundreds of full tables do not fit in memory.

    ``float32`` stores the decimal columns in single precision, which halves
    the memory of a large load; the structure types are still fitted in
    double precision, so they are those of a float64 load.

    An empty ``landscapes`` is a DataError: nothing was selected. The tables
    are those of the cell size of ``data_root`` (``data.tables``): a table of
    another cell size, and so a load that would mix cell sizes, is a
    ConfigError naming the landscapes. The minimum of returns of a cell is
    scaled to its area (``scaled_min_returns``).
    """
    if not landscapes:
        raise DataError("no landscape selected: none of the registry's landscapes has the tables this needs")
    cell_m = root_cell_size(data_root)
    built = [landscape for landscape in landscapes if landscape.table_path(data_root).is_file()]
    other = other_cell_sizes(built, data_root)
    if other:
        named = ", ".join(f"{name} ({size:g} m)" for name, size in other.items())
        raise ConfigError(f"tables of another cell size than the {cell_m:g} m of {data_root}: {named}; a table is "
                          "read only at the cell size it was built with")
    parts = []
    for landscape in landscapes:
        part = derive_targets(read_main_table(landscape, data_root), scaled_min_returns(landscape.min_returns, cell_m))
        if landscape.pool and pool_max_cells:
            part = cap_rows(part, pool_max_cells, seed=TRAINING_SAMPLE_SEED, shuffle_under_cap=False).reset_index(drop=True)
        if float32:
            decimals = part.select_dtypes("float64").columns
            part[decimals] = part[decimals].astype("float32")
        part["landscape"] = landscape.name
        parts.append(part)
    data = pd.concat(parts, ignore_index=True)
    defining = data if reference is None else data[data["landscape"].isin(list(reference))]
    if defining.empty:
        raise DataError("no reference landscape to define the structure types")
    data["stype"] = fit_typology(defining, n_types).assign(data)
    return data


__all__ = ["load_landscapes"]
