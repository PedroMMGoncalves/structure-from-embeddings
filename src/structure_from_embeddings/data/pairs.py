"""Landscapes flown twice: the cells scored in both flights, side by side.

A landscape ``X<suffix>`` (the old flight) with a landscape ``X`` (the new
flight) of the same box is a pair. ``load_pairs`` reads every built pair,
derives the targets of both flights and joins them cell by cell
(``paired_table``: ``old_*`` and ``new_*`` columns of ``STRUCTURE_COLUMNS``
and the embeddings); ``flight_intervals`` gives the years between the two
flights of each pair. The update and trajectory tests and the map-update
model read these tables.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ..base.errors import DataError
from .embeddings import embedding_columns
from .landscapes import Landscape
from .targets import CONTINUOUS_TARGETS, VEGETATION_LAYERS, derive_targets

STRUCTURE_COLUMNS = (*CONTINUOUS_TARGETS, *(f"dens_{k}" for k in VEGETATION_LAYERS))


def paired_table(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """One row per cell scored in both flights: ``old_*`` and ``new_*`` columns.

    Cells are matched on their centre coordinates (to the metre), not on
    grid row and column: two builds of one box share a grid only when both
    grid it from the box, and a build from published terrain mosaics does not.
    """
    features = embedding_columns(new)
    keep = ["row", "col", *STRUCTURE_COLUMNS, *features]
    old, new = old.copy(), new.copy()
    for frame in (old, new):
        if {"x_center", "y_center"} <= set(frame.columns):
            frame["_x"], frame["_y"] = frame["x_center"].round(0), frame["y_center"].round(0)
        else:  # tables without coordinates: fall back to the grid position
            frame["_x"], frame["_y"] = frame["col"], frame["row"]
    new_keep = [*keep, "_x", "_y"]
    if "cell_id" in new.columns:  # to join data stored per cell of the new flight
        new["new_cell_id"] = new["cell_id"]
        new_keep.append("new_cell_id")
    merged = old[[*keep, "_x", "_y"]].merge(
        new[new_keep].drop(columns=["row", "col"]), on=["_x", "_y"],
        suffixes=("_old", "_new"),
    ).drop(columns=["_x", "_y"])
    if merged.empty:
        raise DataError("the two flights share no scored cell; are the boxes the same?")
    renamed = {f"{c}_old": f"old_{c}" for c in [*STRUCTURE_COLUMNS, *features]}
    renamed |= {f"{c}_new": f"new_{c}" for c in [*STRUCTURE_COLUMNS, *features]}
    return merged.rename(columns=renamed)


def load_pairs(
    registry: dict[str, Landscape], data_root: str | Path, suffix: str
) -> list[pd.DataFrame]:
    """Paired tables for every landscape ``X<suffix>`` (old) with a landscape ``X`` (new), on 40 m cells."""
    from .tables import refuse_other_cell_size  # noqa: PLC0415

    refuse_other_cell_size(data_root, "the pairs of flights")
    tables = []
    for name, old in registry.items():
        if not name.endswith(suffix) or name[: -len(suffix)] not in registry:
            continue
        new = registry[name[: -len(suffix)]]
        paths = [ls.table_path(data_root) for ls in (old, new)]
        if not all(p.is_file() for p in paths):
            continue
        old_t = derive_targets(pd.read_csv(paths[0]), old.min_returns)
        new_t = derive_targets(pd.read_csv(paths[1]), new.min_returns)
        table = paired_table(old_t, new_t)
        table["landscape"] = new.name
        tables.append(table)
    if not tables:
        raise DataError(f"no built pair of landscapes named X and X{suffix}")
    return tables


def flight_intervals(registry: dict[str, Landscape], tables: Sequence[pd.DataFrame], suffix: str) -> list[int]:
    """Years between the old and the new flight of each paired table, in table order."""
    return [registry[str(t["landscape"].iloc[0])].year - registry[f"{t['landscape'].iloc[0]}{suffix}"].year
            for t in tables]


__all__ = ["STRUCTURE_COLUMNS", "flight_intervals", "load_pairs", "paired_table"]
