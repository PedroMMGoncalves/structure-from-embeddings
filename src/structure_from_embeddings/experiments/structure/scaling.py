"""Scaling: error on a fixed panel as more randomly drawn pool landscapes train the model."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...data.subsample import cap_per_landscape
from ...data.targets import TYPE_TARGET, type_groups
from ...methods import models, results
from ...methods.stats import score_predictions
from ...methods.validation import BUFFER_M, drop_near
from .classes import group_names


def _scaling_args(
    kind: str,
    slim: pd.DataFrame,
    chosen: Sequence[str],
    cap: int | None,
    test: pd.DataFrame,
    features: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    train = slim[slim["landscape"].isin(list(chosen))]
    return {
        "kind": kind,
        "train": cap_per_landscape(train, cap, seed=seed),
        "test": test,
        "features": features,
    }


def scaling(
    data: pd.DataFrame,
    features: Sequence[str],
    *,
    pool: Sequence[str],
    panel: Sequence[str],
    steps: Sequence[int] = (6, 12, 25, 50, 100, 200),
    repeats: int = 3,
    kind: str = "trees",
    max_train_cells: int | None = 6000,
    seed: int = 1977,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    n_jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Error on a fixed panel of landscapes as more randomly drawn landscapes train the model.

    For each number of training landscapes in ``steps`` up to the pool size,
    and the pool size itself,
    ``repeats`` random sets are drawn from ``pool`` (one when the set is the
    whole pool) and one model per set predicts every ``panel`` landscape. The
    panel never trains and the pool never tests, so every step is scored on
    the same ground; pool cells within ``buffer_m`` of a panel cell on the
    ground (``crs_of``) never train. Scores per panel landscape: RMSE of the continuous
    targets, structure type exact and within one, and the share right with
    the three cover groups of ``type_groups``.

    A cell's cover group is the cover group of its structure type (the
    group of the type's mean cover on the panel), for the LiDAR value and
    the guess alike: a perfect type classifier scores 100% on the groups.
    The map is returned in ``attrs["cover_group_of_type"]`` of the result
    and logged.
    """
    pool = [p for p in dict.fromkeys(pool) if p in set(data["landscape"])]
    panel = [p for p in dict.fromkeys(panel) if p in set(data["landscape"])]
    if not pool or not panel:
        raise DataError("the scaling test needs pool and panel landscapes")
    if set(pool) & set(panel):
        raise DataError("a landscape cannot be in both the pool and the panel")
    groups = type_groups(data[data["landscape"].isin(panel)])
    recorded = group_names(range(len(groups)), groups)
    if log:
        log(f"scaling: cover group of each structure type, from the panel's type means: {recorded}")
    test = models.fit_columns(data[data["landscape"].isin(panel)], features).reset_index(drop=True)
    pool_cells = drop_near(data[data["landscape"].isin(pool)], data[data["landscape"].isin(panel)], buffer_m, crs_of)
    slim = models.fit_columns(pool_cells, features)
    rng = np.random.default_rng(seed)
    calls: list[Callable[[], dict[str, Any]]] = []
    where: list[tuple[int, int]] = []
    # the whole pool is always one step, so a partly built pool is scored too
    for k in sorted({s for s in steps if s <= len(pool)} | {len(pool)}):
        draws = 1 if k == len(pool) else repeats
        for r in range(draws):
            chosen = list(rng.choice(pool, size=k, replace=False))
            calls.append(
                partial(_scaling_args, kind, slim, chosen, max_train_cells, test, features,
                        seed + r)
            )
            where.append((k, r))
    if log:
        log(f"scaling: {len(calls)} fits on pools of {sorted({k for k, _ in where})} landscapes")
    rows: list[dict[str, Any]] = []
    names = test["landscape"].to_numpy()
    for (k, r), predicted in zip(where, models.run_fits(calls, n_jobs), strict=True):
        for name in panel:
            mask = names == name
            part = test[mask]
            base = {"experiment": "scaling", "test": name, "predictors": f"draw {r + 1}",
                    "model": kind, "k": k}
            for target, scores in score_predictions(
                part, {t: v[mask] for t, v in predicted.items()}
            ).items():
                kept = {m: v for m, v in scores.items() if m in ("rmse", "r2", "exact", "within_one")}
                rows += results.rows(base, target, kept)
            truth = groups[np.clip(part[TYPE_TARGET].to_numpy(), 0, len(groups) - 1)]
            guess = groups[np.clip(predicted[TYPE_TARGET][mask].astype(int), 0, len(groups) - 1)]
            rows += results.rows(base, "cover groups", {"exact": float(np.mean(truth == guess))})
        if log:
            log(f"scaling: {k} landscapes, draw {r + 1} done")
    frame = results.frame(rows)
    frame.attrs["cover_group_of_type"] = recorded
    return frame


__all__ = ["scaling"]
