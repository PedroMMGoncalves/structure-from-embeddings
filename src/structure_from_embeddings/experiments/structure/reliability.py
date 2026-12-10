"""Reliability: does disagreement between models flag where the map is wrong?"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...data.subsample import cap_rows
from ...methods import models, results
from ...methods.validation import BUFFER_M, draw_landscapes, drop_near, held_out


def _member_args(
    kind: str,
    parts: Mapping[str, pd.DataFrame],
    chosen: Sequence[str],
    test: pd.DataFrame,
    cap: int | None,
    features: Sequence[str],
    targets: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    pieces = []
    for i, name in enumerate(chosen):
        part = models.fit_columns(parts[name], features)
        part = cap_rows(part, cap, seed=seed + i)
        pieces.append(part)
    return {
        "kind": kind,
        "train": pd.concat(pieces),
        "test": models.fit_columns(test, features),
        "features": features,
        "targets": targets,
        "with_types": False,
    }


def reliability(
    data: pd.DataFrame,
    features: Sequence[str],
    *,
    test_only: Sequence[str] = (),
    kind: str = "trees",
    members: int = 5,
    targets: Sequence[str] = ("cover", "height"),
    max_train_cells: int | None = 6000,
    top_share: float = 0.2,
    seed: int = 1977,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    n_jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Does disagreement between models flag where the map is wrong?

    For each test landscape an ensemble of ``members`` models is trained,
    each on a bootstrap sample of the training landscapes (drawn with
    replacement). The spread of their predictions is the disagreement of a
    cell; the error is the gap between the ensemble mean and the LiDAR value.
    Landscapes that may train are tested leave-one-out; ``test_only``
    landscapes are tested by models trained on all the others, in both cases
    without the training cells within ``buffer_m`` of the test landscape
    (on the ground; ``crs_of``).

    Reported per landscape and target:

    - ``disagreement``: mean spread, comparable across landscapes;
    - ``error``: mean absolute error of the ensemble mean;
    - ``spearman``: rank correlation of spread and error over the cells;
    - ``error_ratio``: mean error in the most disputed ``top_share`` of cells
      over that in the least disputed ``top_share``;
    - ``capture``: share of the ``top_share`` largest errors that fall in the
      ``top_share`` most disputed cells (``top_share`` if it were random).
    """
    names = list(dict.fromkeys(data["landscape"]))
    trainable = [n for n in names if n not in set(test_only)]
    if len(trainable) < 2:
        raise DataError("the reliability test needs at least two training landscapes")
    parts = {name: data[data["landscape"] == name].reset_index(drop=True) for name in names}
    rng = np.random.default_rng(seed)
    calls: list[Callable[[], dict[str, Any]]] = []
    where: list[str] = []
    for name, pool, _role, _k in held_out(names, test_only):
        apart = {n: drop_near(parts[n], parts[name], buffer_m, crs_of) for n in pool}
        for member in range(members):
            chosen = draw_landscapes(pool, rng)
            calls.append(
                partial(
                    _member_args, kind, apart, chosen, parts[name], max_train_cells, features,
                    tuple(targets), seed + 1000 * member,
                )
            )
            where.append(name)
    if log:
        log(f"reliability: {len(calls)} ensemble fits")
    collected: dict[str, list[dict[str, np.ndarray]]] = {}
    for name, predicted in zip(where, models.run_fits(calls, n_jobs), strict=True):
        collected.setdefault(name, []).append(predicted)
    rows: list[dict[str, Any]] = []
    for name, _train, role, k in held_out(names, test_only):
        test = parts[name]
        base = {"experiment": "reliability", "test": name, "predictors": role, "model": kind, "k": k}
        for target in targets:
            stack = np.stack([member[target] for member in collected[name]])
            spread = stack.std(axis=0)
            error = np.abs(stack.mean(axis=0) - test[target].to_numpy())
            n_top = max(1, int(round(top_share * len(error))))
            by_spread = np.argsort(spread)
            disputed, settled = by_spread[-n_top:], by_spread[:n_top]
            largest = np.argsort(error)[-n_top:]
            scores = {
                "disagreement": float(spread.mean()),
                "error": float(error.mean()),
                "spearman": float(pd.Series(spread).corr(pd.Series(error), method="spearman")),
                "error_ratio": float(error[disputed].mean() / max(error[settled].mean(), 1e-9)),
                "capture": float(np.isin(largest, disputed).mean()),
            }
            rows += results.rows(base, target, scores)
    return results.frame(rows)


__all__ = ["reliability"]
