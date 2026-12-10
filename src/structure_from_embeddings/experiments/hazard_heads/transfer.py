"""The transfer test of the network heads: trained in Portugal, scored in Spain, Navarra and the Canary Islands.

Forest types (COS) and fire history exist only in Portugal, so the transfer
runs use the embeddings, their neighbourhood and the yearly trajectory, and
are scored on structure (cover, height, the four shapes at 0.5 cover and
8 m, closed and low found and precision) over every cell with a LiDAR
target, by region; not on hazard groups.

- ``prepare_transfer``: the transfer base ``t_`` (``t_meta.parquet`` with a
  column ``region``, ``t_emb.npy``, ``t_ctx.npy``; then ``t_traj.npy``) from
  the registries of ``transfer_regions`` of the variants file.
- ``prepare_nav``: the diagnostic base ``bn_`` of issue #106, the base ``b_``
  plus the Navarra cells of ``t_`` (no forest type, fire history or terrain:
  they only ever train, and the panel folds are unchanged). A run trained on
  ``bn_`` must never report a transfer to Navarra (``network.check_transfer``).
- ``transfer_table``: ``transfer.csv``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...data.landscapes import Landscape
from .base import save_array, write_frame
from .prepare import embedding_columns, neighbourhood
from .prepare_extra import prepare_traj
from .roots import HeadRoots, base_file
from .variants import Catalogue, hat_name

NAV_REGION = "Navarra"  # the region of the transfer base added to b_ in the diagnostic base bn_
PIECE = 500_000


def prepare_transfer(work: Path, roots: HeadRoots, catalogue: Catalogue, log: Callable[[str], None] = print) -> None:
    """The transfer base ``t_``: every cell with a target and finite embeddings, then its yearly trajectories."""
    from ...data.landscapes import load_registry
    from ...data.tables import read_main_table
    from ...data.targets import derive_targets

    metas, embs, ctxs = [], [], []
    for registry, region in catalogue.transfer_regions.items():
        for name, ls in load_registry(registry).items():

            def built(r: Path, ls: Landscape = ls) -> bool:
                return ls.table_path(r).exists()

            root = roots.first(built, reference_first=True)
            if root is None:
                log(f"{name}: not built, skipped")
                continue
            t = derive_targets(read_main_table(ls, root), ls.min_returns)
            e = t[embedding_columns(t)].to_numpy(np.float32)
            ctx = neighbourhood(e, t["row"].to_numpy(), t["col"].to_numpy())
            ok = (np.isfinite(t["cover"].to_numpy(float)) & np.isfinite(t["height"].to_numpy(float))
                  & np.isfinite(e).all(axis=1))
            meta = t.loc[ok, ["cell_id", "row", "col", "cover", "height"]].copy()
            meta["landscape"], meta["region"], meta["panel"], meta["type"] = name, region, False, None
            metas.append(meta)
            embs.append(e[ok])
            ctxs.append(ctx[ok])
            log(f"{region}: {name} {int(ok.sum())} cells")
    if not metas:
        raise DataError("no landscape of the transfer regions is built under the roots")
    meta = pd.concat(metas, ignore_index=True)
    save_array(work / "t_emb.npy", np.concatenate(embs))
    save_array(work / "t_ctx.npy", np.concatenate(ctxs))
    write_frame(meta, work / "t_meta.parquet", index=False)
    log(f"transfer base: {len(meta)} cells, {meta['landscape'].nunique()} landscapes")
    prepare_traj(work, roots, "t_", log)


def prepare_nav(work: Path, region: str = NAV_REGION, log: Callable[[str], None] = print) -> None:
    """The diagnostic base ``bn_``: the base ``b_`` and the cells of ``region`` from the transfer base."""
    b = pd.read_parquet(base_file(work, "b_meta.parquet"))
    t = pd.read_parquet(base_file(work, "t_meta.parquet"))
    nav = np.flatnonzero((t["region"] == region).to_numpy())
    if not len(nav):
        raise DataError(f"the transfer base holds no cell of {region}")
    extra = t.iloc[nav][["cell_id", "landscape", "row", "col", "cover", "height"]].copy()
    extra["panel"] = False
    for col in b.columns:
        if col not in extra.columns:
            extra[col] = None if col == "type" else np.nan
    meta = pd.concat([b, extra[b.columns]], ignore_index=True)
    for key in ("emb", "ctx", "traj"):
        first = np.load(base_file(work, f"b_{key}.npy"), mmap_mode="r")
        second = np.load(base_file(work, f"t_{key}.npy"), mmap_mode="r")
        store = np.lib.format.open_memmap(work / f"bn_{key}.npy", mode="w+", dtype=np.float32,
                                          shape=(len(meta), first.shape[1]))
        for a in range(0, len(first), PIECE):
            z = min(a + PIECE, len(first))
            store[a: z] = first[a: z]
        store[len(first):] = second[nav]
        store.flush()
        del store
    write_frame(meta, work / "bn_meta.parquet", index=False)  # last: its file marks the step done
    log(f"bn_: {len(b)} cells of b_ + {len(extra)} {region} cells of {extra['landscape'].nunique()} landscapes")


def structure_measures(cover: np.ndarray, height: np.ndarray, cover_hat: np.ndarray, height_hat: np.ndarray) -> dict[str, float]:
    """Cover and height errors, agreement of the four shapes and closed and low found and precision."""
    from ...methods.hazard import structure

    truth, guess = structure(cover, height), structure(cover_hat, height_hat)
    low_t, low_g = (cover >= 0.5) & (height < 8.0), (cover_hat >= 0.5) & (height_hat < 8.0)
    return {"cover RMSE": float(np.sqrt(np.mean((cover_hat - cover) ** 2))),
            "height RMSE": float(np.sqrt(np.mean((height_hat - height) ** 2))),
            "height bias": float(np.mean(height_hat - height)),
            "shape agreement": float((truth == guess).mean()),
            "closed-low share": float(low_t.mean()),
            "closed-low found": float(low_g[low_t].mean()) if low_t.any() else np.nan,
            "closed-low precision": float(low_t[low_g].mean()) if low_g.any() else np.nan}


def transfer_table(work: Path, catalogue: Catalogue, log: Callable[[str], None] = print) -> tuple[pd.DataFrame, list[Path]]:
    """The structure measures of every transfer run whose predictions exist, by region and over all regions.

    A run marked diagnostic is labelled so: it trained on landscapes of the
    transfer base, and its row is not a transfer result.
    """
    meta_path = base_file(work, "t_meta.parquet")
    if not meta_path.is_file():
        raise DataError(f"{meta_path} is missing: prepare the transfer base first (--steps transfer)")
    meta = pd.read_parquet(meta_path, columns=["landscape", "region", "cover", "height"])
    rows, read = {}, [meta_path]
    for name, spec in catalogue.transfer.items():
        path = work / hat_name(name, spec)
        if not path.is_file():
            log(f"{name}: skipped, {path.name} missing")
            continue
        read.append(path)
        label = f"{name} (diagnostic: trained on transfer landscapes)" if spec.get("diagnostic") else name
        hat = pd.read_parquet(path)
        m = meta.iloc[hat.index.to_numpy()]
        c, h = hat["cover_hat"].to_numpy(), hat["height_hat"].to_numpy()
        for region in [*m["region"].unique(), "all"]:
            sel = (m["region"] == region).to_numpy() if region != "all" else np.ones(len(m), bool)
            rows[(label, region)] = {"landscapes": m.loc[sel, "landscape"].nunique(), "cells": int(sel.sum()),
                                     **structure_measures(m["cover"].to_numpy(float)[sel], m["height"].to_numpy(float)[sel],
                                                          c[sel], h[sel])}
    return pd.DataFrame(rows).T, read


__all__ = ["NAV_REGION", "prepare_nav", "prepare_transfer", "structure_measures", "transfer_table"]
