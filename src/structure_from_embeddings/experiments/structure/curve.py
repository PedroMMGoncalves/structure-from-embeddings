"""The learning curve: the unseen-landscape score against the number of training landscapes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ...data.targets import CONTINUOUS_TARGETS, TYPE_TARGET
from ...methods import models, results
from ...methods.models import RidgeStatistics, one_against_rest
from ...methods.stats import score_predictions
from ...methods.validation import BUFFER_M, drop_near


def _curve_args(
    kind: str,
    parts: Mapping[str, pd.DataFrame],
    subset: Sequence[str],
    name: str,
    cap: int | None,
    features: Sequence[str],
) -> dict[str, Any]:
    train = pd.concat([models.fit_columns(parts[s], features) for s in subset])
    return {
        "kind": kind,
        "train": cap_per_landscape(train, cap, seed=TRAINING_SAMPLE_SEED),
        "test": models.fit_columns(parts[name], features),
        "features": features,
        "classifier_iterations": 100,
    }


def _statistics(part: pd.DataFrame, features: Sequence[str], classes: Sequence[int]) -> RidgeStatistics:
    """The sums of the linear probe for one landscape's cells."""
    targets = np.column_stack(
        [part[list(CONTINUOUS_TARGETS)].to_numpy(), one_against_rest(part[TYPE_TARGET].to_numpy(), classes)]
    )
    return RidgeStatistics.from_arrays(part[list(features)].to_numpy(), targets)


def _probe_predictions(
    statistics: RidgeStatistics, x_test: np.ndarray, classes: Sequence[int]
) -> dict[str, np.ndarray]:
    """Predictions of the linear probe fitted from summed statistics.

    The columns are the continuous targets followed by one +1/-1 column per
    structure type. A type with fewer than two training cells is not offered
    as an answer, as in ``fit_predict``.
    """
    scores = statistics.solve().predict(x_test)
    n_continuous = len(CONTINUOUS_TARGETS)
    predicted = {target: scores[:, i] for i, target in enumerate(CONTINUOUS_TARGETS)}
    counts = np.rint((statistics.sum_y[n_continuous:] + statistics.n) / 2.0)
    learnable = counts >= 2
    labels = np.asarray(list(classes))
    if learnable.sum() < 2:
        predicted[TYPE_TARGET] = np.full(len(x_test), labels[int(np.argmax(counts))])
    else:
        type_scores = np.where(learnable[None, :], scores[:, n_continuous:], -np.inf)
        predicted[TYPE_TARGET] = labels[np.argmax(type_scores, axis=1)]
    return predicted


def learning_curve(
    data: pd.DataFrame,
    features: Sequence[str],
    kinds: Sequence[str] = ("ridge",),
    *,
    subsets: int = 6,
    slow_model_subsets: int = 2,
    slow_model_steps: Sequence[int] = (1, 2, 4, 8),
    max_train_cells: int | None = 6000,
    seed: int = 1977,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    n_jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Unseen-landscape score against the number of training landscapes.

    For each test landscape and each k, up to ``subsets`` random sets of k
    training landscapes are drawn. Ridge is fitted on every set, from sums
    computed once per landscape, which makes each fit a matter of
    milliseconds. The other models are fitted on ``slow_model_subsets`` sets,
    at the k in ``slow_model_steps`` and at the maximum, on
    ``max_train_cells`` cells per training landscape. As in
    ``unseen_landscape``, training cells within ``buffer_m`` of the test
    landscape (on the ground; ``crs_of``) are left out: the sums of a training
    landscape near it are computed again without them.
    """
    names = list(dict.fromkeys(data["landscape"]))
    if len(names) < 3:
        raise DataError("the learning curve needs at least three landscapes")
    parts = {name: data[data["landscape"] == name].reset_index(drop=True) for name in names}
    classes = sorted(int(c) for c in np.unique(data[TYPE_TARGET]))
    statistics: dict[str, RidgeStatistics] = {}
    if "ridge" in kinds:
        statistics = {name: _statistics(part, features, classes) for name, part in parts.items()}
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    calls: list[Callable[[], dict[str, Any]]] = []
    where: list[tuple[str, str, int]] = []
    for name in names:
        others = [n for n in names if n != name]
        x_test = parts[name][list(features)].to_numpy()
        # the training landscapes without their cells near this one (the same frames when none is near)
        train_parts = {o: drop_near(parts[o], parts[name], buffer_m, crs_of) for o in others}
        sums = {o: statistics[o] if train_parts[o] is parts[o] else _statistics(train_parts[o], features, classes)
                for o in others if statistics}
        for k in range(1, len(others) + 1):
            chosen: list[tuple[str, ...]] = []
            attempts = 0
            limit = 1 if k == len(others) else subsets
            while len(chosen) < limit and attempts < 200:
                attempts += 1
                candidate = tuple(sorted(rng.choice(others, size=k, replace=False)))
                if candidate not in chosen:
                    chosen.append(candidate)
            for i, subset in enumerate(chosen):
                for kind in kinds:
                    base = {
                        "experiment": "curve", "test": name, "predictors": "embeddings",
                        "model": kind, "k": k,
                    }
                    if kind == "ridge":
                        total = sums[subset[0]]
                        for other in subset[1:]:
                            total = total + sums[other]
                        predicted = _probe_predictions(total, x_test, classes)
                        for target, scores in score_predictions(parts[name], predicted).items():
                            rows += results.rows(base, target, scores)
                        continue
                    if i >= slow_model_subsets or k not in (*slow_model_steps, len(others)):
                        continue
                    calls.append(
                        partial(_curve_args, kind, {**train_parts, name: parts[name]}, subset, name,
                                max_train_cells, features)
                    )
                    where.append((name, kind, k))
        if log:
            log(f"curve: {name} linear probe done")
    if log and calls:
        log(f"curve: {len(calls)} fits of the slower models")
    for (name, kind, k), predicted in zip(where, models.run_fits(calls, n_jobs), strict=True):
        base = {
            "experiment": "curve", "test": name, "predictors": "embeddings", "model": kind, "k": k,
        }
        for target, scores in score_predictions(parts[name], predicted).items():
            rows += results.rows(base, target, scores)
    frame = results.frame(rows)
    keys = ["experiment", "test", "predictors", "model", "k", "target", "metric"]
    return frame.groupby(keys, as_index=False, sort=False)[["value", "low", "high"]].mean()


__all__ = ["learning_curve"]
