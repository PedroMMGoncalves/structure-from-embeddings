"""The files of phase 2: the yearly trajectories of a base and the base of 10 m cells.

- ``traj``: the embeddings of 2017 to 2025 of each cell of a base, as three
  summaries per dimension: the yearly trend, the spread between years and
  the change since the earliest year (``<prefix>traj.npy``). The years other
  than the flight year are 40 m means of the yearly 10 m grids
  (``<yearly root>/<name>/embeddings_10m_<year>.npz``); the flight year is the
  one year for which the yearly run wrote neither a grid nor a
  ``missing_<year>.txt``, and takes the embeddings of the base. A landscape
  without exactly one such year or with fewer than 3 grids gets NaN.
- ``trajpast``: the same summaries from the years up to and including the
  flight year only (``<prefix>trajpast.npy``): a year after the survey never
  enters. ``traj`` let the years after the flight in (2025 for a 2024
  flight), which a map of the flight year cannot have; it is kept for the
  earlier results only.
- ``fine``: every 10 m cell of the panel landscapes and ``FINE_RESERVE`` cells
  at random of each reserve landscape of the base b_ (``f_meta.parquet``,
  ``f_emb.npy``; the store may be longer than the cells kept: only its first
  ``len(f_meta)`` rows count).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ...base.errors import DataError
from .base import SEED, write_frame
from .prepare import embedding_columns
from .roots import HeadRoots, base_file
from .variants import Catalogue

YEARS = range(2017, 2026)
FINE_RESERVE = 25_000  # 10 m cells drawn from each reserve landscape
FINE_WIDTH = 192  # embedding columns of a 10 m table: 64 AlphaEarth and 128 TESSERA


def trajectory_block(cube: np.ndarray, years: list[int], present: np.ndarray) -> np.ndarray:
    """Trend, spread and change since the earliest year of ``cube`` (years, cells, dimensions), side by side.

    ``present`` holds the embeddings of the base (the flight year); a cell
    dimension with fewer than 3 years of values is NaN.
    """
    t = np.array(years, dtype=np.float32)[:, None, None]
    ok = np.isfinite(cube)
    n = np.maximum(ok.sum(axis=0), 1)
    tm = np.where(ok, t, 0.0).sum(axis=0) / n
    vm = np.where(ok, cube, 0.0).sum(axis=0) / n
    dt, dv = np.where(ok, t - tm, 0.0), np.where(ok, cube - vm, 0.0)
    slope = (dt * dv).sum(axis=0) / np.maximum((dt * dt).sum(axis=0), 1e-6)
    spread = np.sqrt((dv * dv).sum(axis=0) / n)
    first = np.argmax(ok, axis=0)  # the earliest year with a value
    early = np.take_along_axis(cube, first[None], axis=0)[0]
    few = ok.sum(axis=0) < 3
    return np.hstack([np.where(few, np.nan, slope), np.where(few, np.nan, spread),
                      np.where(few, np.nan, present - early)])


def trajectory_years(have: list[int], flight: int, past_only: bool) -> list[int]:
    """The years a trajectory reads: those with a grid and the flight year, sorted; ``past_only``: none after the
    flight year."""
    years = sorted([*have, flight])
    return [y for y in years if y <= flight] if past_only else years


def prepare_traj(work: Path, roots: HeadRoots, prefix: str = "b_", log: Callable[[str], None] = print, *,
                 past_only: bool = False, store_folder: Path | None = None) -> Path:
    """``<prefix>traj.npy`` (``past_only``: ``<prefix>trajpast.npy``, the years up to the survey only): three
    summaries of the yearly embeddings for every cell of the base, written to ``store_folder`` (default the work
    folder)."""
    from ...data.embedding_product import kept_embedding_table

    roots.require_yearly()
    meta = pd.read_parquet(base_file(work, f"{prefix}meta.parquet"), columns=["landscape", "row", "col"])
    emb = np.load(base_file(work, f"{prefix}emb.npy"), mmap_mode="r")
    d = emb.shape[1]
    name_out = f"{prefix}trajpast" if past_only else f"{prefix}traj"
    where = Path(store_folder) if store_folder is not None else work
    store = np.lib.format.open_memmap(where / f"{name_out}.tmp.npy", mode="w+", dtype=np.float32,
                                      shape=(len(meta), 3 * d))
    names = meta["landscape"].to_numpy()
    starts = np.flatnonzero(np.r_[True, names[1:] != names[:-1]])
    ends = np.r_[starts[1:], len(names)]
    t0, short = time.time(), []
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        name = names[a]
        rows, cols = meta["row"].to_numpy()[a:b], meta["col"].to_numpy()[a:b]
        folder = roots.yearly_folder(str(name))
        have = [y for y in YEARS if (folder / f"embeddings_10m_{y}.npz").exists()]
        gone = [y for y in YEARS if (folder / f"missing_{y}.txt").exists()]
        flight = [y for y in YEARS if y not in have and y not in gone]
        if len(flight) != 1 or len(have) < 3:  # the flight year is the one year the yearly run did not write
            short.append(name)
            store[a:b] = np.nan
            continue
        years = trajectory_years(have, flight[0], past_only)
        cube = np.empty((len(years), b - a, d), dtype=np.float32)
        for j, y in enumerate(years):
            if y == flight[0]:
                cube[j] = emb[a:b]
            else:
                cube[j] = kept_embedding_table(folder / f"embeddings_10m_{y}.npz", rows, cols,
                                               40.0).to_numpy(np.float32)
        store[a:b] = trajectory_block(cube, years, emb[a:b])
        if i % 10 == 0:
            log(f"{i + 1} of {len(starts)} landscapes, {name}: {len(years)} years, {(time.time() - t0) / 60:.1f} min")
    store.flush()
    del store
    final = where / f"{name_out}.npy"
    (where / f"{name_out}.tmp.npy").replace(final)
    log(f"trajectories of {prefix} prepared ({name_out}); without enough years: {len(short)} ({' '.join(short)})")
    return final


def prepare_fine(work: Path, roots: HeadRoots, catalogue: Catalogue, log: Callable[[str], None] = print) -> None:
    """``f_meta.parquet`` and ``f_emb.npy``: the 10 m cells of the panel and a draw of each reserve landscape."""
    from ...data.landscapes import load_registry
    from ...data.tables import read_main_table
    from ...data.targets import derive_targets, scaled_min_returns

    full = pd.read_parquet(base_file(work, "b_meta.parquet"), columns=["landscape", "panel", "row", "col"])
    size = full.groupby("landscape", sort=False).agg(rows=("row", "max"), cols=("col", "max"))
    sizes = {k: 16 * (int(r) + 1) * (int(c) + 1) for k, r, c in zip(size.index, size["rows"], size["cols"], strict=True)}
    base = full[["landscape", "panel"]].drop_duplicates("landscape")
    del full
    known = {}
    for registry in (catalogue.panel_registry, *catalogue.reserve_registries):
        known.update(load_registry(registry))
    rng = np.random.default_rng(SEED)
    plan = [(name, bool(panel)) for name, panel in zip(base["landscape"], base["panel"], strict=True)]
    total_guess = sum(sizes[name] if panel else FINE_RESERVE for name, panel in plan)
    store = np.lib.format.open_memmap(work / "f_emb.tmp.npy", mode="w+", dtype=np.float32,
                                      shape=(total_guess, FINE_WIDTH))
    metas, at, t0 = [], 0, time.time()
    for i, (name, panel) in enumerate(plan):
        ls = known[name]
        root = roots.fine_root(ls)
        t = derive_targets(read_main_table(ls, root / "cells_10m"), scaled_min_returns(ls.min_returns, 10.0))
        t = t.loc[np.isfinite(t["cover"].to_numpy(float)) & np.isfinite(t["height"].to_numpy(float))]
        if not panel and len(t) > FINE_RESERVE:
            t = t.iloc[np.sort(rng.choice(len(t), FINE_RESERVE, replace=False))]
        emb = embedding_columns(t)
        if len(emb) != FINE_WIDTH:
            raise DataError(f"{name}: {len(emb)} embedding columns at 10 m, not {FINE_WIDTH}")
        store[at: at + len(t)] = t[emb].to_numpy(np.float32)
        at += len(t)
        metas.append(pd.DataFrame({"landscape": name, "row": t["row"].to_numpy(), "col": t["col"].to_numpy(),
                                   "cover": t["cover"].to_numpy(float), "height": t["height"].to_numpy(float),
                                   "panel": panel}))
        del t
        if i % 10 == 0:
            log(f"{i + 1} of {len(plan)} landscapes, {at} cells, {(time.time() - t0) / 60:.1f} min")
    store.flush()
    del store
    meta = pd.concat(metas, ignore_index=True)
    if not at == len(meta) <= total_guess:
        raise DataError(f"the 10 m base holds {at} cells, its meta {len(meta)}, the store {total_guess}")
    write_frame(meta, work / "f_meta.parquet", index=False)
    (work / "f_emb.tmp.npy").replace(work / "f_emb.npy")  # longer than the cells kept: only the first len(meta) count
    low = (meta["cover"] >= 0.5) & (meta["height"] < 8.0)
    log(f"10 m base: {len(meta)} cells ({int(meta['panel'].sum())} panel); closed and low {low.mean():.4f}")


__all__ = ["FINE_RESERVE", "FINE_WIDTH", "YEARS", "prepare_fine", "prepare_traj", "trajectory_block", "trajectory_years"]
