"""Sentinel-2 and the ETH 2020 canopy height as predictors of the hazard heads (the baselines of the embeddings).

- ``build_baseline_tables``: ``baselines_40m.csv`` of each reserve landscape
  of the bases (those of ``b_`` first, then the rest of ``c_``), written
  beside its main table by ``data.baselines.build_baselines``. Lane ``i`` of
  ``n`` takes every n-th landscape, so that several processes share the
  work; a table that exists is kept; a file ``STOP_BASELINES`` in the work
  folder stops a lane; one landscape that fails does not stop the others.
- ``join_baselines``: ``<prefix>baselines.npy``, 80 columns in the row order
  of ``<prefix>meta.parquet``: the 39 Sentinel-2 columns, the 2 ETH height
  columns (``base.BASELINE_SLICES``) and the mean of the Sentinel-2 columns
  of the 8 neighbours; NaN where a landscape or a cell has no baselines.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ...data.landscapes import Landscape
from .base import BASELINE_WIDTH, save_array
from .prepare import neighbourhood
from .roots import HeadRoots, base_file
from .variants import Catalogue

STOP_FILE = "STOP_BASELINES"
S2_WIDTH = 39


def baseline_columns() -> list[str]:
    """The 41 columns of a baselines table that the join keeps, in order: Sentinel-2, then the ETH height."""
    from ...catalog.sentinel2 import sentinel2_columns
    from ...data.baselines import HEIGHT_MAP_COLUMNS

    return [*sentinel2_columns(), *HEIGHT_MAP_COLUMNS]


def build_order(work: Path) -> list[str]:
    """The reserve landscapes of ``b_``, then those of ``c_`` not in ``b_``, in the order of the bases."""
    first = pd.read_parquet(base_file(work, "b_meta.parquet"), columns=["landscape", "panel"])
    full = pd.read_parquet(base_file(work, "c_meta.parquet"), columns=["landscape", "panel"])
    return list(dict.fromkeys([*first.loc[~first["panel"], "landscape"], *full.loc[~full["panel"], "landscape"]]))


def build_baseline_tables(work: Path, roots: HeadRoots, catalogue: Catalogue, *, lane: int = 0, lanes: int = 1,
                          height_map_cache: Path | None = None, log: Callable[[str], None] = print) -> list[str]:
    """Build the baselines table of every landscape of this lane that lacks one; the names that failed."""
    from ...data.baselines import BASELINE_TABLE, build_baselines
    from ...data.landscapes import load_registry

    known = {}
    for registry in catalogue.reserve_registries:
        known.update(load_registry(registry))
    failed = []
    for i, name in enumerate(build_order(work)):
        if i % lanes != lane:
            continue
        if (work / STOP_FILE).exists():
            log(f"{STOP_FILE} found: lane {lane} stops")
            break
        ls = known[name]
        root = roots.table_root(ls)
        if (ls.directory(root) / BASELINE_TABLE).is_file():
            continue
        t0 = time.time()
        try:
            build_baselines(ls, root, height_map_cache=height_map_cache, log=log)
        except Exception as exc:  # noqa: BLE001 - one landscape that fails must not stop the lane
            failed.append(name)
            log(f"{i} {name} FAILED {type(exc).__name__}: {exc}")
            continue
        log(f"{i} {name} ok {time.time() - t0:.0f} s")
    return failed


def join_baselines(work: Path, roots: HeadRoots, catalogue: Catalogue, prefix: str = "b_",
                   log: Callable[[str], None] = print) -> Path:
    """``<prefix>baselines.npy``: the baselines of each cell of the base, NaN where missing."""
    from ...data.baselines import BASELINE_TABLE
    from ...data.landscapes import load_registry

    meta = pd.read_parquet(base_file(work, f"{prefix}meta.parquet"), columns=["cell_id", "landscape", "row", "col"])
    known = {}
    for registry in (*catalogue.reserve_registries, catalogue.panel_registry):
        known.update(load_registry(registry))
    columns = baseline_columns()
    store = np.full((len(meta), BASELINE_WIDTH), np.nan, dtype=np.float32)
    missing = []
    for name, part in meta.groupby("landscape", sort=False):
        ls = known[str(name)]

        def has_table(r: Path, ls: Landscape = ls) -> bool:
            return (ls.directory(r) / BASELINE_TABLE).is_file()

        root = roots.first(has_table, reference_first=True)
        if root is None:
            missing.append(str(name))
            continue
        table = pd.read_csv(ls.directory(root) / BASELINE_TABLE).drop_duplicates("cell_id").set_index("cell_id")
        idx = part.index.to_numpy()
        store[idx, : len(columns)] = table.reindex(part["cell_id"]).reindex(columns=columns).to_numpy(np.float32)
        store[idx, len(columns):] = neighbourhood(store[idx, :S2_WIDTH], part["row"].to_numpy(), part["col"].to_numpy())
    path = save_array(work / f"{prefix}baselines.npy", store)
    log(f"{prefix}baselines.npy: {len(meta)} rows; landscapes without baselines: {len(missing)} "
        f"{' '.join(missing[:20])}; rows with Sentinel-2 {np.isfinite(store[:, 0]).mean():.3f}, "
        f"with ETH {np.isfinite(store[:, S2_WIDTH]).mean():.3f}")
    return path


__all__ = ["S2_WIDTH", "STOP_FILE", "baseline_columns", "build_baseline_tables", "build_order", "join_baselines"]
