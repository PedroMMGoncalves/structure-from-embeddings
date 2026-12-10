"""The targeted landscapes of #104 as training cells: their base ``tg_`` and the base ``bt_`` (``b_`` + ``tg_``).

The registry is ``configs/landscapes_pool_targeted.yaml`` (rule in
docs/DATA.md, "Targeted pool"). Steps:

- ``prepare_targeted_reference`` and ``prepare_targeted_burned``:
  ``reference_40m.parquet`` (COS 2025 class and terrain,
  ``data.landcover.build_reference``) and ``burned_40m.csv`` (ICNF burned
  shares, ``data.burned.build_burned``) of every built targeted landscape
  that lacks them, written into the reference root, where the reserve keeps
  them;
- ``prepare_targeted``: the base ``tg_`` (``tg_meta.parquet``, ``tg_emb.npy``,
  ``tg_ctx.npy``), the reserve loop of ``prepare.prepare_base`` over the
  targeted landscapes whose main table, reference table and burned table
  exist: same targets, neighbourhood, forest types and fire history,
  ``panel`` false;
- ``tg_traj`` and ``tg_trajpast`` come from ``prepare_extra.prepare_traj``;
- ``tg_seq`` (and its mask and flight index) come from
  ``temporal.prepare_seq``;
- ``concat_bases``: ``bt_``, the rows of ``b_`` (the panel first) followed by
  those of ``tg_``, block by block; ``ct_``, the same from ``c_`` and
  ``tg_`` (the base of the retained head: panel, random reserve and
  targeted landscapes);
- ``targeted_shares``: closed and low and group 4 shares of the targeted
  landscapes against the random reserve (``targeted_shares.csv``).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...data.landscapes import Landscape
from ...methods.hazard import FOREST_TYPES
from .base import RISKY, TERRAIN, write_frame
from .prepare import embedding_columns, fire_features, neighbourhood
from .roots import HeadRoots, base_file

TARGETED_REGISTRY = Path("configs") / "landscapes_pool_targeted.yaml"
COLUMNS = ["cell_id", "landscape", "row", "col", "cover", "height", "type", "fire_years_since", "fire_count",
           "fire_share_10y", "fire_share_20y", *TERRAIN, "panel"]
CHUNK = 400_000
WIDTH = 192  # embedding columns: 64 AlphaEarth and 128 TESSERA
BLOCKS = ("emb", "ctx", "traj", "trajpast", "seq", "seqmask", "seqflight")  # concatenated when both bases have them


def built_targeted(roots: HeadRoots, registry: Path = TARGETED_REGISTRY, *,
                   need_tables: bool = True, log: Callable[[str], None] = print) -> dict[str, tuple[Landscape, Path]]:
    """The targeted landscapes whose main table is under a data root (name -> landscape, data root); with
    ``need_tables`` also their reference and burned tables in the reference root."""
    from ...data.landscapes import load_registry

    found, lacking = {}, []
    for name, ls in sorted(load_registry(registry).items()):

        def built(r: Path, ls: Landscape = ls) -> bool:
            return ls.table_path(r).exists()

        root = roots.first(built)
        if root is None:
            continue
        tables = [roots.side(name, table) for table in ("reference_40m.parquet", "burned_40m.csv")]
        if need_tables and not all(t.is_file() for t in tables):
            lacking.append(name)
            continue
        found[name] = (ls, root)
    if lacking:
        log(f"built but without reference or burned table, left out: {' '.join(lacking)}")
    return found


def prepare_targeted_reference(roots: HeadRoots, cos: Path, registry: Path = TARGETED_REGISTRY,
                               log: Callable[[str], None] = print) -> list[str]:
    """The reference tables of the built targeted landscapes that lack one, into the reference root; the names
    that failed (the others still run)."""
    from ...data.landcover import build_reference

    failed = []
    for name, (ls, root) in built_targeted(roots, registry, need_tables=False, log=log).items():
        if (roots.side(name, "reference_40m.parquet")).is_file():
            continue
        try:
            path = build_reference(ls.directory(root), cos, destination=roots.reference / name)
        except Exception as exc:  # noqa: BLE001 - reported, the others still run
            failed.append(name)
            log(f"{name}: failed ({type(exc).__name__}: {exc})")
            continue
        log(f"{name}: wrote {path}")
    return failed


def prepare_targeted_burned(roots: HeadRoots, layers_folder: Path, registry: Path = TARGETED_REGISTRY,
                            log: Callable[[str], None] = print) -> list[str]:
    """The burned tables of the built targeted landscapes that lack one, into the reference root; the names that
    failed (the others still run). The ICNF layers are read once."""
    from ...data.burned import BURNED_TABLE, build_burned, load_layers

    todo = {name: found for name, found in built_targeted(roots, registry, need_tables=False, log=log).items()
            if not roots.side(name, BURNED_TABLE).is_file()}
    if not todo:
        log("every built targeted landscape has its burned table")
        return []
    layers = load_layers(layers_folder)
    failed = []
    for name, (ls, root) in todo.items():
        try:
            path = build_burned(ls.directory(root), layers, destination=roots.reference / name)
        except Exception as exc:  # noqa: BLE001 - reported, the others still run
            failed.append(name)
            log(f"{name}: failed ({type(exc).__name__}: {exc})")
            continue
        log(f"{name}: wrote {path}")
    return failed


def prepare_targeted(work: Path, roots: HeadRoots, registry: Path = TARGETED_REGISTRY, prefix: str = "tg_",
                     store_folder: Path | None = None, log: Callable[[str], None] = print) -> Path:
    """The base ``tg_`` of the targeted landscapes (the reserve loop of the base b_)."""
    from ...data.tables import read_main_table
    from ...data.targets import derive_targets

    dest = Path(store_folder) if store_folder is not None else work
    chosen = built_targeted(roots, registry, log=log)
    if not chosen:
        raise DataError("no targeted landscape is built with its reference and burned tables")
    upper = sum(len(pd.read_csv(ls.table_path(root), usecols=["cell_id"])) for ls, root in chosen.values())
    log(f"{len(chosen)} targeted landscapes, at most {upper} cells")
    tmp = {key: np.lib.format.open_memmap(dest / f"{prefix}{key}.tmp.npy", mode="w+", dtype=np.float32,
                                          shape=(upper, WIDTH)) for key in ("emb", "ctx")}
    metas, at = [], 0
    for i, (name, (ls, root)) in enumerate(chosen.items(), 1):
        t = derive_targets(read_main_table(ls, root), ls.min_returns)
        e = t[embedding_columns(t)].to_numpy(np.float32)
        if e.shape[1] != WIDTH:
            raise DataError(f"{name}: {e.shape[1]} embedding columns, not {WIDTH}")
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
        n = int(ok.sum())
        metas.append(meta.loc[ok].drop(columns=["cos_n4"]))
        tmp["emb"][at: at + n] = e[ok]
        tmp["ctx"][at: at + n] = ctx[ok]
        at += n
        if i % 10 == 0:
            log(f"{i} of {len(chosen)} targeted landscapes, {at} cells")
    meta = pd.concat(metas, ignore_index=True)[COLUMNS]
    if at != len(meta):
        raise DataError(f"the base {prefix} holds {at} rows and {len(meta)} meta rows")
    for key, store in tmp.items():  # the exact number of rows, copied piece by piece
        store.flush()
        final = np.lib.format.open_memmap(dest / f"{prefix}{key}.npy", mode="w+", dtype=np.float32, shape=(at, WIDTH))
        for a in range(0, at, CHUNK):
            final[a: a + CHUNK] = store[a: min(a + CHUNK, at)]
        final.flush()
        del final
    del tmp, store
    for key in ("emb", "ctx"):
        (dest / f"{prefix}{key}.tmp.npy").unlink(missing_ok=True)
    path = write_frame(meta, dest / f"{prefix}meta.parquet", index=False)
    log(f"{prefix} base: {len(meta)} cells of {meta['landscape'].nunique()} landscapes; forest type "
        f"{meta['type'].notna().mean():.3f}, terrain {meta['ter_slope'].notna().mean():.3f}, "
        f"fire {meta['fire_count'].notna().mean():.3f}")
    return path


def concat_bases(work: Path, first: str = "b_", second: str = "tg_", prefix: str = "bt_",
                 store_folder: Path | None = None, log: Callable[[str], None] = print) -> Path:
    """The base ``prefix``: the rows of ``first`` (panel rows first) followed by those of ``second``; a block that
    one of the two lacks is not written. Each block keeps its type and its shape beyond the rows (the yearly
    sequences: float16 (cells, 9, 192), their mask bool, their flight index int8)."""
    dest = Path(store_folder) if store_folder is not None else work
    mb = pd.read_parquet(base_file(work, f"{first}meta.parquet"))
    mt = pd.read_parquet(base_file(work, f"{second}meta.parquet"))
    if list(mb.columns) != list(mt.columns):
        raise DataError(f"{first}meta and {second}meta have other columns: {list(mb.columns)} and {list(mt.columns)}")
    shared = set(mb["landscape"]) & set(mt["landscape"])
    if shared:
        raise DataError(f"{first} and {second} share landscapes: {sorted(shared)[:5]}")
    nb, nt = len(mb), len(mt)
    panel = np.r_[mb["panel"].to_numpy(), mt["panel"].to_numpy()]
    if not panel[: int(panel.sum())].all():
        raise DataError("the panel rows must come first")
    for key in BLOCKS:
        src_b, src_t = base_file(work, f"{first}{key}.npy"), base_file(work, f"{second}{key}.npy")
        if not (src_b.exists() and src_t.exists()):
            log(f"{prefix}{key}: {src_b.name if not src_b.exists() else src_t.name} missing, not written")
            continue
        xb, xt = np.load(src_b, mmap_mode="r"), np.load(src_t, mmap_mode="r")
        if xb.shape[0] != nb or xt.shape != (nt, *xb.shape[1:]):
            raise DataError(f"{prefix}{key}: shapes {xb.shape} and {xt.shape} do not match the metas ({nb}, {nt})")
        if xb.dtype != xt.dtype:
            raise DataError(f"{prefix}{key}: types {xb.dtype} and {xt.dtype} differ")
        tmp = dest / f"{prefix}{key}.tmp.npy"
        store = np.lib.format.open_memmap(tmp, mode="w+", dtype=xb.dtype, shape=(nb + nt, *xb.shape[1:]))
        for a in range(0, nb, CHUNK):
            store[a: min(a + CHUNK, nb)] = xb[a: a + CHUNK]
        for a in range(0, nt, CHUNK):
            store[nb + a: nb + min(a + CHUNK, nt)] = xt[a: a + CHUNK]
        store.flush()
        del store, xb, xt
        tmp.replace(dest / f"{prefix}{key}.npy")
        log(f"{prefix}{key}: {nb} + {nt} rows")
    path = write_frame(pd.concat([mb, mt], ignore_index=True), dest / f"{prefix}meta.parquet", index=False)
    log(f"{prefix}meta: {nb + nt} rows ({int(panel.sum())} panel)")
    return path


def shares_row(m: pd.DataFrame) -> dict[str, float]:
    """Closed and low (cover >= 0.5, height < 8 m) and group 4 (closed and low in a risky type) shares of cells."""
    low = (m["cover"] >= 0.5) & (m["height"] < 8.0)
    four = low & m["type"].isin(RISKY)
    forest = m["type"].notna()
    landscapes = max(m["landscape"].nunique(), 1)
    return {"landscapes": float(m["landscape"].nunique()), "cells": float(len(m)),
            "closed and low": float(low.mean()), "group 4": float(four.mean()), "forest": float(forest.mean()),
            "closed and low among forest": float(low[forest].mean()), "group 4 among forest": float(four[forest].mean()),
            "closed and low per landscape": float(low.sum() / landscapes),
            "group 4 per landscape": float(four.sum() / landscapes)}


def targeted_shares(work: Path, targeted: str = "tg_", log: Callable[[str], None] = print) -> pd.DataFrame:
    """The shares of the random reserve (the reserve cells of ``c_``) and of the targeted landscapes."""
    cols = ["landscape", "cover", "height", "type", "panel"]
    c = pd.read_parquet(base_file(work, "c_meta.parquet"), columns=cols)
    table = pd.DataFrame({"random reserve (c_, not panel)": shares_row(c.loc[~c["panel"]]),
                          f"targeted ({targeted})": shares_row(pd.read_parquet(base_file(work, f"{targeted}meta.parquet"),
                                                                               columns=cols))}).T
    log(table.to_string(float_format="{:.4f}".format))
    return table


__all__ = [
    "COLUMNS",
    "TARGETED_REGISTRY",
    "built_targeted",
    "concat_bases",
    "prepare_targeted",
    "prepare_targeted_burned",
    "prepare_targeted_reference",
    "shares_row",
    "targeted_shares",
]
