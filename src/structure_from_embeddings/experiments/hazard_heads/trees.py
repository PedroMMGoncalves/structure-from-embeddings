"""The tree heads: gradient-boosted trees (HistGradientBoosting) fitted fold by fold.

- ``fit_trees``: a variant on a base (cover and height regressions, the
  closed-and-low classifier or the four structures); a tenth of the training
  cells, drawn with seed 2027 + fold, is set aside for the early stop.
- ``fit_reference``: the reference, trees on the embeddings of the panel and
  the first N reserve landscapes of the pool (``reserve_hat_<N>.parquet``).
- ``fit_fine``: trees on 10 m cells; the 16 predictions inside a 40 m cell
  are put together (cover and height: their mean, or the mean of the 4
  tallest for ``<name>_top``; the share predicted closed and low is the
  score), for cells with at least 8 of their 16 10 m cells.

Every fit writes ``hat_<name>.parquet`` (one row per panel cell, NaN outside
the forest cells it scored) and ``hat_<name>.json`` (trees, minutes, spec).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...base.files import write_text_atomic
from ...methods.hazard import group_of, structure
from .base import FOLDS, SEED, SHAPES, STEP, HeadBase, first_reserve, panel_folds, write_frame
from .roots import base_file

FINE_PANEL_TRAIN = 4_000_000  # panel 10 m cells kept for a fold's training, at most


def tree_settings(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of HistGradientBoosting: 200 trees, learning rate 0.1, seed 2027, then the variant's ``model``."""
    return {"max_iter": 200, "learning_rate": 0.1, "random_state": SEED, **spec.get("model", {})}


def fit_trees(work: Path, name: str, spec: Mapping[str, Any], log: Callable[[str], None] = print) -> Path:
    """Fit a tree variant fold by fold; write ``hat_<name>.parquet`` and ``.json``."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    base = HeadBase(work, spec.get("base", "b_"))
    parts = base.columns(spec.get("x", ("emb",)))
    weight = base.weights(spec.get("weight", 8))
    settings = tree_settings(spec)
    hat = pd.DataFrame(index=np.arange(base.n_panel))
    trees, t0 = {}, time.time()
    for k in range(FOLDS):
        rows = np.flatnonzero((base.fold != k) & base.finite)
        if spec.get("rows") == "closed":
            rows = rows[base.cover[rows] >= 0.5]
        pick = np.zeros(len(rows), dtype=bool)
        pick[np.random.default_rng(SEED + k).choice(len(rows), len(rows) // 10, replace=False)] = True
        train, aside = rows[~pick], rows[pick]  # a tenth set aside for the early stop
        x_train, x_aside = base.matrix(parts, train), base.matrix(parts, aside)
        held = np.flatnonzero(base.forest & (base.fold == k))
        x_held = base.matrix(parts, held)
        model: Any
        for key in spec["fits"]:
            if key in ("cover", "height"):
                y = base.cover if key == "cover" else base.height
                y = np.log1p(np.maximum(y, 0.0)) if (key == "height" and spec.get("log")) else y
                if key == "height" and spec.get("quantile"):
                    model = HistGradientBoostingRegressor(loss="quantile", quantile=spec["quantile"], **settings)
                else:
                    model = HistGradientBoostingRegressor(**settings)
                model.fit(x_train, y[train], sample_weight=weight[train], X_val=x_aside, y_val=y[aside],
                          sample_weight_val=weight[aside])
                guess = model.predict(x_held)
                hat.loc[held, f"{key}_hat"] = np.expm1(guess) if (key == "height" and spec.get("log")) else guess
            elif key == "low":
                y = base.closed_low.astype(int)
                model = HistGradientBoostingClassifier(**settings)
                model.fit(x_train, y[train], X_val=x_aside, y_val=y[aside])
                hat.loc[held, "p_closed_low"] = model.predict_proba(x_held)[:, 1]
            elif key == "four":
                y = base.klass
                model = HistGradientBoostingClassifier(**settings)
                model.fit(x_train, y[train], X_val=x_aside, y_val=y[aside])
                proba = model.predict_proba(x_held)
                for j, shape in enumerate(SHAPES):
                    hat.loc[held, f"p_{shape}"] = proba[:, list(model.classes_).index(j)]
            trees[f"{k} {key}"] = int(model.n_iter_)
            log(f"{name} fold {k} {key}: {model.n_iter_} trees, {(time.time() - t0) / 60:.1f} min")
        del x_train, x_aside, x_held
    path = work / f"hat_{name}.parquet"
    write_text_atomic(work / f"hat_{name}.json", json.dumps({
        "trees": trees, "minutes": round((time.time() - t0) / 60, 1), "predictors": spec.get("x", ("emb",)),
        "spec": dict(spec)}, indent=1))
    write_frame(hat, path)  # last: its file marks the variant done
    log(f"{name} done")
    return path


def fit_reference(work: Path, name: str, spec: Mapping[str, Any], log: Callable[[str], None] = print, *,
                  late: Iterable[str] = ()) -> Path:
    """The reference: trees on the embeddings of the panel (``meta.parquet``, ``emb.npy``) and the first
    ``spec["reserve"]`` landscapes of the fixed order (the ``late`` landscapes are never in it); writes
    ``reserve_hat_<N>.parquet`` and ``results_reserve_<N>.json``."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    meta = pd.read_parquet(work / "meta.parquet", columns=["landscape", "cover", "height", "type"])
    x = np.load(work / "emb.npy", mmap_mode="r")
    rmeta = pd.read_parquet(work / "reserve_meta.parquet")
    rx = np.load(work / "reserve_emb.npy", mmap_mode="r")
    late = frozenset(late)
    chosen = first_reserve([n for n in rmeta["landscape"].unique() if n not in late], int(spec["reserve"]))
    rrows = np.flatnonzero(rmeta["landscape"].isin(chosen).to_numpy()
                           & np.isfinite(rmeta["cover"].to_numpy(float)) & np.isfinite(rmeta["height"].to_numpy(float)))
    ec, eh = rmeta["cover"].to_numpy(float)[rrows], rmeta["height"].to_numpy(float)[rrows]
    fold = meta["landscape"].map(panel_folds(meta["landscape"].unique())).to_numpy()
    cover, height = meta["cover"].to_numpy(float), meta["height"].to_numpy(float)
    forest = meta["type"].notna().to_numpy()
    types = meta["type"].fillna("diverse").to_numpy(dtype=object)
    w = np.where((cover >= 0.5) & (height < 8), 8.0, 1.0)
    ew = np.where((ec >= 0.5) & (eh < 8), 8.0, 1.0)
    log(f"{len(chosen)} reserve landscapes, {len(rrows)} cells, closed and low {(ew > 1).mean():.4f}")
    hat = {"cover": np.full(len(meta), np.nan), "height": np.full(len(meta), np.nan)}
    t0 = time.time()
    known = np.isfinite(cover) & np.isfinite(height)  # a cell without a target trains nothing
    for k in range(FOLDS):
        rows = np.flatnonzero((fold != k) & known)
        # a tenth of the training cells set aside for the early stop, filled directly in two arrays
        n = len(rows) + len(rrows)
        aside = np.zeros(n, dtype=bool)
        aside[np.random.default_rng(SEED + k).choice(n, n // 10, replace=False)] = True
        parts = {}
        for label, mask in (("train", ~aside), ("aside", aside)):
            panel_rows, reserve_rows = rows[mask[: len(rows)]], rrows[mask[len(rows):]]
            block = np.empty((len(panel_rows) + len(reserve_rows), x.shape[1]), dtype=np.float64)  # the model's type
            block[: len(panel_rows)] = x[panel_rows]
            step = 500_000
            for a in range(0, len(reserve_rows), step):
                block[len(panel_rows) + a: len(panel_rows) + a + step] = rx[reserve_rows[a: a + step]]
            parts[label] = block
        weight = np.concatenate([w[rows], ew])
        held = forest & (fold == k)
        for key, y, ey in (("cover", cover, ec), ("height", height, eh)):
            target = np.concatenate([y[rows], ey])
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=SEED)
            model.fit(parts["train"], target[~aside], sample_weight=weight[~aside],
                      X_val=parts["aside"], y_val=target[aside], sample_weight_val=weight[aside])
            hat[key][held] = model.predict(np.asarray(x[held], dtype=np.float64))
            log(f"fold {k} {key}: {model.n_iter_} trees, {(time.time() - t0) / 60:.1f} min")
        del parts
    lidar = group_of(types, structure(cover, height))
    guess = group_of(types, structure(np.nan_to_num(hat["cover"]), np.nan_to_num(hat["height"], nan=99.0)))
    ok = forest & (lidar > 0)
    four = ok & (lidar == 4)
    row = {"reserve landscapes": len(chosen), "training cells": int(len(x) * (FOLDS - 1) / FOLDS + len(rrows)),
           "g4 found": float((guess[four] == 4).mean()),
           "g4 precision": float((lidar[ok & (guess == 4)] == 4).mean()),
           "height bias in group 4, m": float((hat["height"] - height)[four].mean()),
           "agreement": float((guess[ok] == lidar[ok]).mean()), "under-predicted": float((guess[ok] < lidar[ok]).mean()),
           "over-predicted": float((guess[ok] > lidar[ok]).mean()),
           "g3 found": float((guess[ok & (lidar == 3)] == 3).mean()),
           "high (3+4) found": float((guess[ok & (lidar >= 3)] >= 3).mean()),
           "high (3+4) precision": float((lidar[ok & (guess >= 3)] >= 3).mean()),
           "minutes": round((time.time() - t0) / 60, 1)}
    path = work / f"reserve_hat_{len(chosen)}.parquet"
    write_text_atomic(work / f"results_reserve_{len(chosen)}.json", json.dumps(row, indent=1))
    write_frame(pd.DataFrame({"cover_hat": hat["cover"], "height_hat": hat["height"]}), path)
    log(json.dumps(row, indent=1))
    return path


def fit_fine(work: Path, name: str, spec: Mapping[str, Any], log: Callable[[str], None] = print) -> Path:
    """Trees on the 10 m cells, put together per 40 m cell; writes ``hat_<name>.parquet``, ``hat_<name>_top.parquet``
    and ``fine_<name>_10m.parquet``."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    base = HeadBase(work)
    meta = pd.read_parquet(base_file(work, "f_meta.parquet"))
    emb = np.load(base_file(work, "f_emb.npy"), mmap_mode="r")
    n = len(meta)
    cover, height = meta["cover"].to_numpy(float), meta["height"].to_numpy(float)
    panel = meta["panel"].to_numpy()
    fold_of = dict(zip(base.meta["landscape"].to_numpy()[: base.n_panel], base.fold[: base.n_panel], strict=True))
    fold = meta["landscape"].map(fold_of).fillna(-1).to_numpy().astype(int)
    weight = np.where((cover >= 0.5) & (height < 8.0), 8.0, 1.0)
    coarse = base.meta.iloc[: base.n_panel][["landscape", "row", "col"]].assign(cell=np.arange(base.n_panel))
    parent = meta.loc[panel, ["landscape"]].assign(row=meta.loc[panel, "row"] // 4, col=meta.loc[panel, "col"] // 4)
    cell = np.full(n, -1)
    cell[np.flatnonzero(panel)] = parent.merge(coarse, on=["landscape", "row", "col"], how="left")["cell"] \
        .fillna(-1).to_numpy().astype(int)

    def matrix(rows: np.ndarray) -> np.ndarray:
        rows = np.sort(rows)
        block = np.empty((len(rows), emb.shape[1]), dtype=np.float64)
        for a in range(0, len(rows), STEP):
            block[a: a + STEP] = emb[rows[a: a + STEP]]
        return block

    fine_hat = {"cover": np.full(n, np.nan), "height": np.full(n, np.nan)}
    t0 = time.time()
    for k in range(FOLDS):
        rng = np.random.default_rng(SEED + k)
        rows = np.flatnonzero(panel & (fold != k))
        if len(rows) > FINE_PANEL_TRAIN:
            rows = rng.choice(rows, FINE_PANEL_TRAIN, replace=False)
        rows = np.sort(np.r_[rows, np.flatnonzero(~panel)])
        pick = np.zeros(len(rows), dtype=bool)
        pick[rng.choice(len(rows), len(rows) // 10, replace=False)] = True
        train, aside = rows[~pick], rows[pick]
        x_train, x_aside = matrix(train), matrix(aside)
        held = np.flatnonzero(panel & (fold == k) & (cell >= 0))
        for key, y in (("height", height), ("cover", cover)):
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=SEED)
            model.fit(x_train, y[train], sample_weight=weight[train], X_val=x_aside, y_val=y[aside],
                      sample_weight_val=weight[aside])
            for a in range(0, len(held), STEP):
                part = held[a: a + STEP]
                fine_hat[key][part] = model.predict(matrix(part))
            log(f"{name} fold {k} {key}: {model.n_iter_} trees, {len(train)} cells, {(time.time() - t0) / 60:.1f} min")
        del x_train, x_aside
    done = np.isfinite(fine_hat["height"]) & np.isfinite(fine_hat["cover"])
    frame = pd.DataFrame({"cell": cell[done], "cover": fine_hat["cover"][done], "height": fine_hat["height"][done]})
    frame["low"] = ((frame["cover"] >= 0.5) & (frame["height"] < 8.0)).astype(float)
    frame["rank"] = frame.groupby("cell")["height"].rank(ascending=False, method="first")
    by = frame.groupby("cell")
    agg = pd.DataFrame({"cover_hat": by["cover"].mean(), "height_hat": by["height"].mean(), "p_closed_low": by["low"].mean(),
                        "count": by.size(), "top": frame.loc[frame["rank"] <= 4].groupby("cell")["height"].mean()})
    agg = agg.loc[agg["count"] >= 8].reindex(np.arange(base.n_panel))  # at least half of the 16 cells of 10 m
    agg.loc[~base.forest[: base.n_panel]] = np.nan
    path = work / f"hat_{name}.parquet"
    write_frame(agg[["cover_hat", "top", "p_closed_low"]].rename(columns={"top": "height_hat"}),
                work / f"hat_{name}_top.parquet")
    write_frame(pd.DataFrame({"cell": cell, "cover_hat": fine_hat["cover"], "height_hat": fine_hat["height"]}).loc[done],
                work / f"fine_{name}_10m.parquet")
    write_text_atomic(work / f"hat_{name}.json", json.dumps({"minutes": round((time.time() - t0) / 60, 1)}))
    write_frame(agg[["cover_hat", "height_hat", "p_closed_low"]], path)  # last: its file marks the variant done
    log(f"{name} done")
    return path


__all__ = ["FINE_PANEL_TRAIN", "fit_fine", "fit_reference", "fit_trees", "tree_settings"]
