"""Structure type accuracy with six types and with three cover groups, by confidence.

A cell's cover group here is the cover group of its structure type
(``data.targets.type_groups``: the group of the type's mean cover), not the
group of the cell's own cover; ``group_names`` gives the map as recorded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import ConfigError, DataError
from ...data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ...data.targets import GROUP_NAMES, TYPE_TARGET, type_groups
from ...methods import models, results
from ...methods.validation import BUFFER_M, far_from, held_out


def _probability_args(
    kind: str,
    slim: pd.DataFrame,
    keep: np.ndarray,
    cap: int | None,
    test: pd.DataFrame,
    features: Sequence[str],
    classes: Sequence[int],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "train": cap_per_landscape(slim[keep], cap, seed=TRAINING_SAMPLE_SEED),
        "test": models.fit_columns(test, features),
        "features": features,
        "classes": classes,
    }


def _confident_scores(
    truth: np.ndarray,
    proba: np.ndarray,
    labels: np.ndarray,
    coverages: Sequence[float],
    target_accuracy: float,
) -> dict[str, float]:
    """Accuracy overall and on the most confident cells, and the share mapped at a target accuracy."""
    guess = labels[np.argmax(proba, axis=1)]
    confidence = proba.max(axis=1)
    right = (guess == truth)[np.argsort(-confidence, kind="stable")]
    running = np.cumsum(right) / np.arange(1, len(right) + 1)
    scores = {"exact": float(right.mean())}
    for share in coverages:
        n = max(1, int(round(share * len(right))))
        scores[f"accuracy_top{int(round(share * 100))}"] = float(running[n - 1])
    # largest share of cells, taken from the most confident down, still at the
    # target accuracy; the first 1% is skipped so a handful of cells cannot decide
    start = max(1, int(np.ceil(0.01 * len(right))))
    ok = np.flatnonzero(running[start - 1 :] >= target_accuracy)
    scores[f"share_at_{int(round(target_accuracy * 100))}"] = (
        float((ok[-1] + start) / len(right)) if ok.size else 0.0
    )
    return scores


def group_names(types: Iterable[int], groups: Iterable[int] | np.ndarray) -> dict[str, str]:
    """The type-to-group map as recorded: ``{"0": "open", ...}`` for each type and the group it counts in."""
    return {str(int(t)): GROUP_NAMES[int(g)] if int(g) < len(GROUP_NAMES) else str(int(g))
            for t, g in zip(types, groups, strict=True)}


def coarse_classes(
    data: pd.DataFrame,
    features: Sequence[str],
    *,
    test_only: Sequence[str] = (),
    kind: str = "trees",
    coverages: Sequence[float] = (0.8, 0.6, 0.5),
    target_accuracy: float = 0.9,
    max_train_cells: int | None = 6000,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    n_jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Structure type accuracy with six types and with three cover groups, by confidence.

    One classifier per test landscape predicts the probability of each of the
    six types. The three groups (open, sparse, closed; ``type_groups``) take
    the summed probability of their types, so both scores come from the same
    fit. For each, reported per landscape:

    - ``exact``: share of cells in the right class;
    - ``accuracy_topNN``: the same over the NN% of cells the model is most
      confident about (highest class probability);
    - ``share_at_90``: the largest share of cells, most confident first, that
      is still right at ``target_accuracy``.

    Landscapes that may train are tested leave-one-out; ``test_only``
    landscapes by a model trained on all the others, in both cases without
    the training cells within ``buffer_m`` of the test landscape (on the
    ground; ``crs_of``).

    A cell's cover group is the cover group of its structure type, for the
    LiDAR value and the guess alike: a perfect type classifier scores 100%
    on the groups. The type-to-group map is built once, from the types' mean
    cover on every landscape that may train (the held-out one included), not
    per fold; it is returned in ``attrs["cover_group_of_type"]`` of the
    result (``group_names``) and logged.
    """
    if kind == "ridge":
        raise ConfigError("the class test needs class probabilities; use trees or mlp")
    names = list(dict.fromkeys(data["landscape"]))
    trainable = [n for n in names if n not in set(test_only)]
    if len(trainable) < 2:
        raise DataError("the class test needs at least two training landscapes")
    classes = sorted(int(c) for c in np.unique(data[TYPE_TARGET]))
    groups = type_groups(data[data["landscape"].isin(trainable)])
    groups = np.array([groups[c] if c < len(groups) else groups[-1] for c in classes])
    slim = models.fit_columns(data, features)
    tests = {name: data[data["landscape"] == name].reset_index(drop=True) for name in names}
    calls: list[Callable[[], dict[str, Any]]] = []
    cells = data[["landscape", "x_center", "y_center"]]  # what the buffer reads, without copying the table
    for name, pool, _role, _k in held_out(names, test_only):
        keep = data["landscape"].isin(pool).to_numpy().copy()
        keep[keep] = far_from(cells[keep], tests[name], buffer_m, crs_of)
        calls.append(
            partial(_probability_args, kind, slim, keep, max_train_cells, tests[name], features,
                    classes)
        )
    if log:
        log(f"classes: {len(calls)} fits")
    rows: list[dict[str, Any]] = []
    fitted = models.run_fits(calls, n_jobs, fit=models.fit_type_probabilities)
    n_groups = int(groups.max()) + 1
    for (name, _train, role, k), result in zip(held_out(names, test_only), fitted, strict=True):
        test = tests[name]
        proba = result["proba"]
        base = {"experiment": "classes", "test": name, "predictors": role, "model": kind, "k": k}
        truth = test[TYPE_TARGET].to_numpy()
        six = _confident_scores(truth, proba, np.asarray(classes), coverages, target_accuracy)
        rows += results.rows(base, f"{len(classes)} types", six)
        group_proba = np.zeros((len(test), n_groups))
        for j in range(len(classes)):
            group_proba[:, groups[j]] += proba[:, j]
        group_truth = groups[np.searchsorted(classes, truth)]
        three = _confident_scores(
            group_truth, group_proba, np.arange(n_groups), coverages, target_accuracy
        )
        rows += results.rows(base, f"{n_groups} cover groups", three)
    if log:
        members = {GROUP_NAMES[g] if g < len(GROUP_NAMES) else str(g):
                   [c for c, gg in zip(classes, groups, strict=True) if gg == g]
                   for g in range(n_groups)}
        log(f"classes done; types in each cover group: {members}")
    frame = results.frame(rows)
    frame.attrs["cover_group_of_type"] = group_names(classes, groups)
    return frame


__all__ = ["coarse_classes", "group_names"]
