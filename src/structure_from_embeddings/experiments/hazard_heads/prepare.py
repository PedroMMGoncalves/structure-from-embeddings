"""The files of the base: the panel, the reserve pool and the bases b_ (150 reserve landscapes) and c_ (all).

Steps, each writing into the work folder:

- ``panel``: every cell of the panel landscapes (``meta.parquet``, the
  embeddings ``emb.npy`` and their 3 x 3 neighbourhood means ``ctx.npy``),
  with the forest type of COS 2025 and the fire history;
- ``pool``: the reserve landscapes built with points (``reserve_meta.parquet``,
  ``reserve_emb.npy``), leaving out those whose box lies within 500 m of a
  panel box;
- ``base``: panel + the first ``reserve`` landscapes of the pool in the fixed
  order, with terrain, forest type, fire history and neighbourhood means
  (``<prefix>meta.parquet``, ``<prefix>emb.npy``, ``<prefix>ctx.npy``).

The fire history of every cell, panel and reserve, follows one rule
(``fire_features``): only the years before the survey year, a cell burned
when at least half of it burned.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...data.landscapes import Landscape
from ...methods.hazard import FOREST_TYPES
from .base import RESERVE, TERRAIN, first_reserve, save_array, write_frame
from .roots import HeadRoots
from .variants import Catalogue

NEAR_DEG = 0.007  # more than 500 m, in degrees of latitude or longitude at the latitudes of Portugal
FIRE_PERIODS = {"burned_1975_1989": 1982, "burned_1990_1999": 1995, "burned_2000_2008": 2004}
BURNED_SHARE = 0.5  # a cell burned in a year when at least this share of it burned
PANEL_KEEP = ["cell_id", "landscape", "row", "col", "cover", "height", "type",
              "fire_years_since", "fire_count", "fire_share_10y", "fire_share_20y"]


def fire_features(burned: pd.DataFrame, survey: int) -> pd.DataFrame:
    """Years since the last fire, number of fires and the largest burned share of the last 10 and 20 years.

    Only the years before the survey enter (the survey year itself is left
    out: whether its fire came before or after the flight is not known); a
    cell burned in a year when at least ``BURNED_SHARE`` of it burned. No fire:
    60 years since the last one. Until 2026-12-04 the reserve cells of the
    scratch battery took fires of every year, later ones included, at any share.
    """
    years = dict(FIRE_PERIODS)
    years.update({c: int(c.split("_")[1]) for c in burned.columns if c.startswith("burned_") and c not in FIRE_PERIODS})
    cols = [c for c, y in years.items() if c in burned.columns and y < survey]
    share = burned[cols].to_numpy(dtype=float)
    when = np.array([years[c] for c in cols], dtype=float)
    hit = share >= BURNED_SHARE
    last = np.where(hit, when[None, :], -np.inf).max(axis=1, initial=-np.inf)
    return pd.DataFrame({"cell_id": burned["cell_id"].to_numpy(),
                         "fire_years_since": np.where(np.isfinite(last), survey - last, 60.0),
                         "fire_count": hit.sum(axis=1).astype(float),
                         "fire_share_10y": share[:, when >= survey - 10].max(axis=1, initial=0.0),
                         "fire_share_20y": share[:, when >= survey - 20].max(axis=1, initial=0.0)})


def neighbourhood(e: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Mean of the 8 neighbours of each cell (3 x 3 without the cell), over those present; NaN when none is."""
    rows, cols = int(r.max()) + 1, int(c.max()) + 1
    grid = np.zeros((rows + 2, cols + 2, e.shape[1]), np.float32)
    count = np.zeros((rows + 2, cols + 2), np.float32)
    grid[r + 1, c + 1], count[r + 1, c + 1] = e, 1.0
    total, n = np.zeros_like(grid), np.zeros_like(count)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                total += np.roll(grid, (dr, dc), axis=(0, 1))
                n += np.roll(count, (dr, dc), axis=(0, 1))
    ctx = (total / np.maximum(n, 1.0)[..., None])[r + 1, c + 1]
    ctx[n[r + 1, c + 1] == 0] = np.nan
    result: np.ndarray = ctx.astype(np.float32)
    return result


def near(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Whether two boxes (min lon, min lat, max lon, max lat) lie within ``NEAR_DEG`` of each other."""
    return not (a[2] + NEAR_DEG < b[0] or b[2] + NEAR_DEG < a[0] or a[3] + NEAR_DEG < b[1] or b[3] + NEAR_DEG < a[1])


def embedding_columns(table: pd.DataFrame) -> list[str]:
    """The embedding columns of a table, in its order."""
    return [c for c in table.columns if c.startswith(("ae_", "te_"))]


def prepare_panel(work: Path, roots: HeadRoots, catalogue: Catalogue, log: Callable[[str], None] = print) -> None:
    """``meta.parquet``, ``emb.npy`` and ``ctx.npy``: every cell of the panel landscapes, sorted by name."""
    from ...data.landscapes import load_registry
    from ...data.tables import read_main_table
    from ...data.targets import derive_targets

    work.mkdir(parents=True, exist_ok=True)
    landscapes = load_registry(catalogue.panel_registry)
    metas, embs, ctxs = [], [], []
    for name in sorted(landscapes):
        ls = landscapes[name]
        t = derive_targets(read_main_table(ls, roots.table_root(ls)), ls.min_returns)
        e = t[embedding_columns(t)].to_numpy(np.float32)
        ctx = neighbourhood(e, t["row"].to_numpy(), t["col"].to_numpy())
        meta = t[["cell_id", "row", "col", "cover", "height"]]
        ref = pd.read_parquet(roots.side(name, "reference_40m.parquet"))[["cell_id", "cos_n4"]]
        meta = meta.merge(ref, on="cell_id", how="left")
        meta["type"] = meta["cos_n4"].map(FOREST_TYPES)
        burned = pd.read_csv(roots.side(name, "burned_40m.csv"))
        meta = meta.merge(fire_features(burned, int(ls.year)), on="cell_id", how="left")
        meta["landscape"] = name
        if len(meta) != len(t):
            raise DataError(f"{name}: a cell_id repeats in reference_40m.parquet or burned_40m.csv")
        metas.append(meta[PANEL_KEEP])
        embs.append(e)
        ctxs.append(ctx)
        log(f"{name}: {len(meta)} cells, forest {meta['type'].notna().mean():.2f}")
    save_array(work / "emb.npy", np.vstack(embs))
    save_array(work / "ctx.npy", np.vstack(ctxs))
    write_frame(pd.concat(metas, ignore_index=True), work / "meta.parquet", index=False)
    log("panel prepared")


def prepare_pool(work: Path, roots: HeadRoots, catalogue: Catalogue, log: Callable[[str], None] = print) -> None:
    """``reserve_meta.parquet`` and ``reserve_emb.npy``: the reserve landscapes built with points, away from the panel."""
    from ...data.landscapes import load_registry
    from ...data.tables import read_main_table
    from ...data.targets import derive_targets

    panel = [ls.bbox for ls in load_registry(catalogue.panel_registry).values()]
    blocks, rows, skipped, columns = [], [], [], None
    for registry in catalogue.reserve_registries:
        for name, ls in load_registry(registry).items():

            def built(r: Path, ls: Landscape = ls) -> bool:
                return ls.table_path(r).exists() and (r / ls.name / "targets" / "points_10m.npz").exists()

            root = roots.first(built)
            if root is None:
                continue
            if any(near(ls.bbox, box) for box in panel):
                skipped.append(name)
                continue
            t = derive_targets(read_main_table(ls, root), ls.min_returns)
            emb = embedding_columns(t)
            columns = columns or emb
            if emb != columns:
                raise DataError(f"{name}: other embedding columns than the first reserve landscape")
            keep = np.isfinite(t["cover"].to_numpy(float)) & np.isfinite(t["height"].to_numpy(float))
            blocks.append(t.loc[keep, emb].to_numpy(np.float32))
            rows.append(pd.DataFrame({"landscape": name, "cover": t.loc[keep, "cover"].to_numpy(float),
                                      "height": t.loc[keep, "height"].to_numpy(float)}))
            if len(blocks) % 25 == 0:
                log(f"{len(blocks)} reserve landscapes")
    if not blocks or columns is None:
        raise DataError("no reserve landscape is built under the data roots")
    meta = pd.concat(rows, ignore_index=True)
    store = np.lib.format.open_memmap(work / "reserve_emb.npy", mode="w+", dtype=np.float32,
                                      shape=(len(meta), len(columns)))
    at = 0
    for block in blocks:
        store[at:at + len(block)] = block
        at += len(block)
    store.flush()
    write_frame(meta, work / "reserve_meta.parquet")
    log(f"reserve: {meta['landscape'].nunique()} landscapes, {len(meta)} cells; left out for being within 500 m "
        f"of the panel: {len(skipped)} ({' '.join(skipped)})")


def prepare_base(work: Path, roots: HeadRoots, catalogue: Catalogue, reserve: int = RESERVE, prefix: str = "b_",
                 log: Callable[[str], None] = print) -> None:
    """The base ``prefix``: panel + the first ``reserve`` landscapes of the fixed order (0: every landscape of the
    pool, the late ones of ``catalogue.reserve_late`` included), written in pieces."""
    from ...data.landscapes import load_registry
    from ...data.tables import read_main_table
    from ...data.targets import derive_targets

    for need in ("meta.parquet", "emb.npy", "ctx.npy", "reserve_meta.parquet"):
        if not (work / need).is_file():
            raise DataError(f"{work / need} is missing: prepare the panel and the pool first")
    panel = pd.read_parquet(work / "meta.parquet", columns=PANEL_KEEP)
    ter = pd.concat([pd.read_parquet(roots.side(name, "reference_40m.parquet"), columns=["cell_id", *TERRAIN])
                     for name in sorted(panel["landscape"].unique())], ignore_index=True)
    n0 = len(panel)
    panel = panel.merge(ter.drop_duplicates("cell_id"), on="cell_id", how="left")
    if len(panel) != n0:
        raise DataError("the terrain of the panel repeats cells")
    panel["panel"] = True
    known = pd.read_parquet(work / "reserve_meta.parquet", columns=["landscape"])["landscape"]
    # a nested base takes the first landscapes of the fixed order (never a late one); the full base every one
    late = set(catalogue.reserve_late)
    chosen = set(first_reserve([n for n in known.unique() if n not in late], reserve)) if reserve else set(known)
    total = n0 + int(known.isin(chosen).sum())
    metas = [panel]
    stores = {}
    for key in ("emb", "ctx"):  # written piece by piece: the whole would not fit in memory twice
        first = np.load(work / f"{key}.npy", mmap_mode="r")
        stores[key] = np.lib.format.open_memmap(work / f"{prefix}{key}.npy", mode="w+", dtype=np.float32,
                                                shape=(total, first.shape[1]))
        stores[key][:n0] = first
    at = n0
    for registry in catalogue.reserve_registries:
        for name, ls in load_registry(registry).items():
            if name not in chosen:
                continue
            t = derive_targets(read_main_table(ls, roots.table_root(ls)), ls.min_returns)
            e = t[embedding_columns(t)].to_numpy(np.float32)
            ctx = neighbourhood(e, t["row"].to_numpy(), t["col"].to_numpy())
            ok = np.isfinite(t["cover"].to_numpy(float)) & np.isfinite(t["height"].to_numpy(float))
            meta = t.loc[:, ["cell_id", "row", "col", "cover", "height"]].copy()
            ref = pd.read_parquet(roots.side(name, "reference_40m.parquet"), columns=["cell_id", "cos_n4", *TERRAIN])
            meta = meta.merge(ref.drop_duplicates("cell_id"), on="cell_id", how="left")
            meta["type"] = meta["cos_n4"].map(FOREST_TYPES)
            burned = pd.read_csv(roots.side(name, "burned_40m.csv"))
            meta = meta.merge(fire_features(burned, int(ls.year)), on="cell_id", how="left")
            if len(meta) != len(t):
                raise DataError(f"{name}: a cell_id repeats in burned_40m.csv")
            meta["landscape"], meta["panel"] = name, False
            metas.append(meta.loc[ok].drop(columns=["cos_n4"]))
            stores["emb"][at: at + int(ok.sum())] = e[ok]
            stores["ctx"][at: at + int(ok.sum())] = ctx[ok]
            at += int(ok.sum())
            if len(metas) % 25 == 0:
                log(f"{len(metas) - 1} reserve landscapes")
    meta = pd.concat(metas, ignore_index=True)
    if not at == total == len(meta):
        raise DataError(f"the base {prefix} holds {at} cells of {total} expected ({len(meta)} in its meta)")
    for store in stores.values():
        store.flush()
    write_frame(meta, work / f"{prefix}meta.parquet", index=False)  # last: the meta marks the base as complete
    res = meta.loc[~meta["panel"]]
    log(f"base {prefix}: {len(meta)} cells ({n0} panel, {len(res)} reserve of {res['landscape'].nunique()} "
        f"landscapes); reserve with forest type {res['type'].notna().mean():.3f}, terrain "
        f"{res['ter_slope'].notna().mean():.3f}, fire {res['fire_count'].notna().mean():.3f}; panel terrain "
        f"{panel['ter_slope'].notna().mean():.3f}")


__all__ = [
    "BURNED_SHARE",
    "NEAR_DEG",
    "PANEL_KEEP",
    "embedding_columns",
    "fire_features",
    "near",
    "neighbourhood",
    "prepare_base",
    "prepare_panel",
    "prepare_pool",
]
