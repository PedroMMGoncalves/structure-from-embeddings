"""Scores and their intervals.

- ``regression_scores``, ``class_scores``, ``score_predictions`` and
  ``stratified_scores``: agreement of predictions with the LiDAR values;
- ``block_bootstrap``: intervals from resampling spatial blocks of one
  landscape;
- ``landscape_bootstrap`` and ``paired_gain``: intervals from resampling
  whole landscapes, or whole clusters of nearby landscapes;
- ``kappa_from_confusion``, ``group_scores`` and ``change_scores``: the
  scores of the hazard groups and of an updated map.

The two bootstraps are separate draw streams with their own constants
(``BLOCK_BOOTSTRAP_*`` and ``LANDSCAPE_BOOTSTRAP_*``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from ..base.errors import DataError
from ..data.targets import HEIGHT_CLASSES, TYPE_TARGET, cover_group
from . import results
from .hazard import GROUP_LABELS

BLOCK_BOOTSTRAP_REPS = 500
BLOCK_BOOTSTRAP_SEED = 1977
LANDSCAPE_BOOTSTRAP_REPS = 2000
LANDSCAPE_BOOTSTRAP_SEED = 2027
MIN_SUBSET_CELLS = 30


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """R2, RMSE and bias (prediction minus truth). R2 is NaN for a constant truth."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if y.shape != p.shape:
        raise DataError(f"shape mismatch: truth {y.shape}, prediction {p.shape}")
    if y.size == 0:
        raise DataError("cannot score an empty array")
    r2 = float(r2_score(y, p)) if y.size > 1 and np.var(y) > 0 else float("nan")
    return {
        "r2": r2,
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "bias": float(np.mean(p - y)),
    }


def class_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Share of cells with the exact class, and within one class (ordered classes)."""
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    if y.shape != p.shape or y.size == 0:
        raise DataError("class arrays must be non-empty and of equal shape")
    return {"exact": float(np.mean(y == p)), "within_one": float(np.mean(np.abs(y - p) <= 1))}


def block_bootstrap(
    statistic: Callable[[np.ndarray], float],
    blocks: np.ndarray,
    *,
    n_boot: int = BLOCK_BOOTSTRAP_REPS,
    seed: int = BLOCK_BOOTSTRAP_SEED,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of ``statistic`` when whole blocks are resampled.

    ``statistic`` receives an index array into the original samples. Blocks,
    not cells, are the resampling unit because neighbouring cells are not
    independent.
    """
    blocks = np.asarray(blocks)
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    if len(groups) < 2:
        raise DataError("block bootstrap needs at least two blocks")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(groups), len(groups))
        value = statistic(np.concatenate([groups[j] for j in picks]))
        if np.isfinite(value):
            values.append(value)
    if not values:
        raise DataError("no finite bootstrap replicate")
    tail = (1.0 - level) / 2.0
    return float(np.quantile(values, tail)), float(np.quantile(values, 1.0 - tail))


def score_predictions(test: pd.DataFrame, predictions: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Scores of every predicted target against the LiDAR values in ``test``."""
    scores: dict[str, dict[str, float]] = {}
    for target, predicted in predictions.items():
        truth = test[target].to_numpy()
        scores[target] = (
            class_scores(truth, predicted)
            if target == TYPE_TARGET
            else regression_scores(truth, predicted)
        )
    return scores


def stratified_scores(
    test: pd.DataFrame,
    predictions: Mapping[str, np.ndarray],
    base: Mapping[str, object],
    targets: Sequence[str] = ("height", "cover"),
) -> list[dict[str, Any]]:
    """RMSE and bias of each target within each LiDAR height class.

    The class label goes in the ``predictors`` column and the number of cells
    in the class is reported as the metric ``cells``. Classes with fewer than
    30 cells are left out.
    """
    rows: list[dict[str, Any]] = []
    height = test["height"].to_numpy()
    for low, high, label in HEIGHT_CLASSES:
        mask = (height >= low) & (height < high)
        if mask.sum() < MIN_SUBSET_CELLS:
            continue
        row_base = {**base, "experiment": f"{base['experiment']}-strata", "predictors": label}
        for target in targets:
            if target not in predictions:
                continue
            scores = regression_scores(test[target].to_numpy()[mask], predictions[target][mask])
            rows += results.rows(row_base, target, {"rmse": scores["rmse"], "bias": scores["bias"]})
            rows += results.rows(row_base, target, {"cells": float(mask.sum())})
    return rows


def cluster_label(clusters: Mapping[Any, Any] | None) -> Callable[[Any], str]:
    """The resampling unit of a landscape: its cluster in ``clusters``, or the landscape itself when it has none."""
    known = dict(clusters or {})
    return lambda name: f"cluster {known[name]!r}" if name in known else f"landscape {name!r}"


def _by_cluster(frame: pd.DataFrame, clusters: Mapping[Any, Any] | None) -> pd.DataFrame:
    """The rows of ``frame`` (indexed by landscape) summed per cluster, clusters in the order of their first row.

    A landscape without a cluster in ``clusters`` is its own.
    """
    if clusters is None:
        return frame
    return frame.groupby(frame.index.map(cluster_label(clusters)), sort=False).sum()


def landscape_bootstrap(counts: pd.DataFrame, stat: Callable[[pd.Series], float],
                        reps: int = LANDSCAPE_BOOTSTRAP_REPS, seed: int = LANDSCAPE_BOOTSTRAP_SEED,
                        clusters: Mapping[Any, Any] | None = None) -> tuple[float, float]:
    """95% interval of a pooled statistic, resampling landscapes, or clusters of them, with replacement.

    ``counts`` holds one row per landscape of additive counts; ``stat`` turns
    the summed counts of a resample into a number. With ``clusters`` (the
    cluster of each landscape) the unit drawn is a whole cluster, its
    landscapes' counts summed; a landscape without a cluster there is its
    own, and with every landscape its own cluster the interval is the
    landscape one.
    """
    unit = "clusters" if clusters is not None else "landscapes"
    counts = _by_cluster(counts, clusters)
    if len(counts) < 2:
        raise DataError(f"the landscape bootstrap needs at least two {unit}")
    values = counts.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = np.array([stat(pd.Series(values[rng.integers(0, n, n)].sum(axis=0), index=counts.columns))
                      for _ in range(reps)], dtype=float)
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:  # e.g. a precision of a strategy that never changes a cell
        return float("nan"), float("nan")
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))


def kappa_from_confusion(confusion: np.ndarray) -> float:
    """Cohen's kappa of a square confusion table of counts."""
    total = confusion.sum()
    observed = np.trace(confusion) / total
    expected = (confusion.sum(axis=0) * confusion.sum(axis=1)).sum() / total**2
    return float((observed - expected) / (1 - expected)) if expected < 1 else float("nan")


def paired_gain(first: pd.Series, second: pd.Series, reps: int = LANDSCAPE_BOOTSTRAP_REPS,
                seed: int = LANDSCAPE_BOOTSTRAP_SEED, clusters: Mapping[Any, Any] | None = None) -> dict[str, float]:
    """Median per-landscape difference first - second, its bootstrap interval and a Wilcoxon test.

    The series are indexed by landscape. With ``clusters`` the interval
    resamples whole clusters (the median of the gains of every landscape of
    the drawn clusters) and the Wilcoxon test runs on the mean gain of each
    cluster; a landscape without a cluster there is its own, and with every
    landscape its own cluster both are the landscape ones. ``better`` counts
    landscapes with a positive gain. The two series are paired by landscape,
    whatever their order; a landscape without a score in both is left out,
    and ``landscapes`` counts the pairs.
    """
    from scipy.stats import wilcoxon  # noqa: PLC0415

    paired = (first - second.reindex(first.index)).dropna()
    gain = paired.to_numpy(dtype=float)
    labels = paired.index.map(cluster_label(clusters)) if clusters is not None else paired.index
    members = [gain[np.asarray(labels == label)] for label in dict.fromkeys(labels)]
    rng = np.random.default_rng(seed)
    draws = [np.median(np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]))
             for _ in range(reps)]
    means = np.array([m.mean() for m in members])
    p_value = float(wilcoxon(means).pvalue) if (means != 0).any() else float("nan")
    return {"median": float(np.median(gain)), "low": float(np.percentile(draws, 2.5)),
            "high": float(np.percentile(draws, 97.5)), "wilcoxon_p": p_value,
            "better": int((gain > 0).sum()), "landscapes": int(gain.size), "clusters": len(members)}


def group_scores(truth: np.ndarray, guess: np.ndarray, labels: Sequence[int] = GROUP_LABELS) -> dict[str, float]:
    """Agreement, kappa (plain and linearly weighted), macro F1, per-group precision and recall, error sizes."""
    from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support  # noqa: PLC0415

    truth, guess = np.asarray(truth), np.asarray(guess)
    precision, recall, _f1, _n = precision_recall_fscore_support(truth, guess, labels=list(labels), average=None,
                                                                  zero_division=0)
    error = np.abs(guess.astype(int) - truth.astype(int))
    wrong = error > 0
    scores = {
        "agreement": float((truth == guess).mean()),
        "kappa": float(cohen_kappa_score(truth, guess, labels=list(labels))),
        "kappa_linear": float(cohen_kappa_score(truth, guess, labels=list(labels), weights="linear")),
        "macro_f1": float(f1_score(truth, guess, labels=list(labels), average="macro", zero_division=0)),
        "mean_abs_group_error": float(error.mean()),
        "wrong_two_or_more_groups": float((error >= 2)[wrong].mean()) if wrong.any() else float("nan"),
        "wrong_too_high": float((guess > truth)[wrong].mean()) if wrong.any() else float("nan"),
    }
    for k, label in enumerate(labels):
        scores[f"precision_{label}"] = float(precision[k])
        scores[f"recall_{label}"] = float(recall[k])
    return scores


def change_scores(truth: np.ndarray, before: np.ndarray, guess: np.ndarray) -> dict[str, float]:
    """Scores of an updated map: agreement, changed cells right, unchanged cells kept, and the change decision."""
    real, moved = truth != before, guess != before
    tp, fp = int((real & moved).sum()), int((~real & moved).sum())
    fn, tn = int((real & ~moved).sum()), int((~real & ~moved).sum())
    detected = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    kept = tn / (tn + fp) if tn + fp else float("nan")
    denominator = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    return {
        "agreement": float((guess == truth).mean()),
        "changed_right": float((guess == truth)[real].mean()) if real.any() else float("nan"),
        "unchanged_kept": float((guess == before)[~real].mean()) if (~real).any() else float("nan"),
        "change_detected": detected,
        "change_precision": precision,
        "change_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "false_change_rate": 1 - kept if kept == kept else float("nan"),
        "balanced_accuracy": (detected + kept) / 2 if detected == detected and kept == kept else float("nan"),
        "mcc": float((tp * tn - fp * fn) / denominator) if denominator else 0.0,
    }


def subset_rows(base: dict[str, Any], truth: pd.DataFrame, predicted: dict[str, np.ndarray],
                changed: np.ndarray, targets: Sequence[str]) -> list[dict[str, Any]]:
    """The rmse, bias and r2 of each target and, when cover is a target, the cover-group
    share right, for all, stable and changed cells (each subset with at least
    ``MIN_SUBSET_CELLS`` cells)."""
    rows = []
    for subset, cells in (("all", np.ones(len(truth), bool)), ("stable", ~changed), ("changed", changed)):
        if cells.sum() < MIN_SUBSET_CELLS:
            continue
        for target in targets:
            scores = regression_scores(truth[f"new_{target}"].to_numpy()[cells], predicted[target][cells])
            rows += [{**base, "target": f"{target} ({subset})", "metric": m, "value": v,
                      "low": np.nan, "high": np.nan} for m, v in scores.items() if m in ("rmse", "bias", "r2")]
        if "cover" not in targets:
            continue
        right = cover_group(predicted["cover"][cells]) == cover_group(truth["new_cover"].to_numpy()[cells])
        rows.append({**base, "target": f"cover groups ({subset})", "metric": "exact",
                     "value": float(right.mean()), "low": np.nan, "high": np.nan})
    return rows


__all__ = [
    "BLOCK_BOOTSTRAP_REPS",
    "BLOCK_BOOTSTRAP_SEED",
    "LANDSCAPE_BOOTSTRAP_REPS",
    "LANDSCAPE_BOOTSTRAP_SEED",
    "MIN_SUBSET_CELLS",
    "block_bootstrap",
    "change_scores",
    "class_scores",
    "group_scores",
    "kappa_from_confusion",
    "cluster_label",
    "landscape_bootstrap",
    "paired_gain",
    "regression_scores",
    "score_predictions",
    "stratified_scores",
    "subset_rows",
]
