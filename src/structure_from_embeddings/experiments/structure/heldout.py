"""Held-out experiments: within a landscape, unseen landscapes and transfer.

Every experiment takes the table from ``data.loading.load_landscapes`` and
returns a long-format DataFrame with one score per row
(``methods.results.RESULT_COLUMNS``):

- ``within_landscape``: 1 km blocks held out with a 500 m buffer, inside each
  landscape;
- ``unseen_landscape``: train on the other landscapes, predict the held-out
  one, with block-bootstrap intervals;
- ``transfer``: train once on every landscape that is not a test landscape
  and predict each test landscape; both leave out the training cells within
  ``buffer_m`` (500 m) of a held-out cell on the ground
  (``methods.validation.far_from``), as ``within`` does inside a landscape;
- ``compare_predictors``: the within and unseen tests for several predictor
  sets with one model;
- ``direct_height_map``: a height-map column read against LiDAR height with
  no model in between;
- the scores by LiDAR height class (``methods.stats.stratified_scores``),
  because a single score hides the under-prediction of tall stands.

Targets are the continuous ones in ``data.targets.CONTINUOUS_TARGETS`` plus the
structure type. No field data are involved: every score is agreement with
airborne LiDAR.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import ConfigError, DataError
from ...data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ...data.targets import TYPE_TARGET
from ...methods import models, results
from ...methods.stats import (
    MIN_SUBSET_CELLS,
    block_bootstrap,
    class_scores,
    regression_scores,
    score_predictions,
    stratified_scores,
)
from ...methods.validation import BUFFER_M, block_labels, drop_near, far_from, spatial_block_folds


def _fold_args(
    kind: str, slim: pd.DataFrame, train: np.ndarray, test: np.ndarray, features: Sequence[str]
) -> dict[str, Any]:
    return {"kind": kind, "train": slim.iloc[train], "test": slim.iloc[test], "features": features}


def _unseen_args(
    kind: str,
    slim: pd.DataFrame,
    keep: np.ndarray,
    cap: int | None,
    test: pd.DataFrame,
    features: Sequence[str],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "train": cap_per_landscape(slim[keep], cap, seed=TRAINING_SAMPLE_SEED),
        "test": models.fit_columns(test, features),
        "features": features,
    }


def within_landscape(
    data: pd.DataFrame,
    features: Sequence[str],
    kinds: Sequence[str] = ("ridge",),
    *,
    predictors: str = "embeddings",
    block_size_m: float = 1000.0,
    buffer_m: float = 500.0,
    seed: int = 1977,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Buffered block cross-validation inside each landscape.

    Each cell is predicted once, by a model that did not see it, and the
    scores of each ``(landscape, model)`` are computed from these out-of-fold
    predictions.
    """
    parts: dict[str, pd.DataFrame] = {}
    calls: list[Callable[[], dict[str, Any]]] = []
    where: list[tuple[str, str, np.ndarray]] = []
    for name, part in data.groupby("landscape", sort=False):
        part = part.reset_index(drop=True)
        parts[str(name)] = part
        folds = spatial_block_folds(
            part[["x_center", "y_center"]].to_numpy(),
            block_size_m=block_size_m,
            buffer_m=buffer_m,
            seed=seed,
        )
        slim = models.fit_columns(part, features)
        for kind in kinds:
            for train, test in folds:
                calls.append(partial(_fold_args, kind, slim, train, test, features))
                where.append((str(name), kind, test))
    out_of_fold: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (name, kind, test), predicted in zip(where, models.run_fits(calls, n_jobs), strict=True):
        merged = out_of_fold.setdefault((name, kind), {})
        for target, values in predicted.items():
            if target not in merged:
                # -1 marks a class not predicted yet; NaN cannot be stored as an integer
                empty = np.nan if np.issubdtype(values.dtype, np.floating) else -1
                merged[target] = np.full(len(parts[name]), empty, dtype=values.dtype)
            merged[target][test] = values
    rows: list[dict[str, Any]] = []
    for (name, kind), merged in out_of_fold.items():
        base = {"experiment": "within", "test": name, "predictors": predictors, "model": kind}
        for target, scores in score_predictions(parts[name], merged).items():
            rows += results.rows(base, target, scores)
    return results.frame(rows)


def _scores_with_intervals(
    test: pd.DataFrame,
    predicted: Mapping[str, np.ndarray],
    base: Mapping[str, object],
    blocks: np.ndarray,
    n_boot: int,
) -> list[dict[str, Any]]:
    """Every score of one test landscape, with a block-bootstrap interval."""
    rows: list[dict[str, Any]] = []
    for target, scores in score_predictions(test, predicted).items():
        truth, guess = test[target].to_numpy(), predicted[target]
        scorer: Callable[..., dict[str, float]] = (
            class_scores if target == TYPE_TARGET else regression_scores
        )
        for metric, value in scores.items():

            def statistic(
                index: np.ndarray,
                truth: np.ndarray = truth,
                guess: np.ndarray = guess,
                scorer: Callable[..., dict[str, float]] = scorer,
                metric: str = metric,
            ) -> float:
                return float(scorer(truth[index], guess[index])[metric])

            low, high = (
                block_bootstrap(statistic, blocks, n_boot=n_boot)
                if n_boot > 0 and np.unique(blocks).size > 1
                else (np.nan, np.nan)
            )
            rows.append(
                {**base, "target": target, "metric": metric, "value": value, "low": low, "high": high}
            )
    return rows


def transfer(
    data: pd.DataFrame,
    features: Sequence[str],
    test_names: Sequence[str],
    kinds: Sequence[str] = ("ridge",),
    *,
    max_train_cells: int | None = None,
    n_boot: int = 500,
    block_size_m: float = 1000.0,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Train once on every landscape not in ``test_names`` and predict each of those.

    Unlike ``unseen_landscape``, the test landscapes never train each other.
    This is the test for a different survey or region: for example train on
    Portugal only and predict landscapes in Spain. Scores by height class are
    included as ``transfer-strata``. Training cells within ``buffer_m`` of a
    test cell on the ground (``crs_of``: the CRS of each landscape; one CRS
    without it) are left out.
    """
    names = list(dict.fromkeys(data["landscape"]))
    missing = [n for n in test_names if n not in names]
    if missing:
        raise ConfigError(f"test landscape(s) not in the data: {missing}")
    train = data[~data["landscape"].isin(list(test_names))]
    if train.empty or not test_names:
        raise DataError("transfer needs at least one training and one test landscape")
    tests = data[data["landscape"].isin(list(test_names))].reset_index(drop=True)
    train = drop_near(train, tests, buffer_m, crs_of)
    if train.empty:
        raise DataError(f"every training cell lies within {buffer_m:g} m of a test landscape")
    rows: list[dict[str, Any]] = []
    predictions: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for kind in kinds:
        subset = cap_per_landscape(train, max_train_cells if kind != "ridge" else None, seed=TRAINING_SAMPLE_SEED)
        # one fit per model, then the predictions are split by test landscape
        everything = models.fit_predict(kind, subset, tests, features)
        for name in test_names:
            mask = (tests["landscape"] == name).to_numpy()
            test = tests[mask].reset_index(drop=True)
            predicted = {target: values[mask] for target, values in everything.items()}
            predictions[(name, kind)] = predicted
            base = {
                "experiment": "transfer", "test": name, "predictors": "embeddings",
                "model": kind, "k": train["landscape"].nunique(),
            }
            blocks = block_labels(test[["x_center", "y_center"]].to_numpy(), block_size_m)
            rows += stratified_scores(test, predicted, base)
            rows += _scores_with_intervals(test, predicted, base, blocks, n_boot)
            if log:
                log(f"transfer: {name} ({kind}) done")
    return results.frame(rows), predictions


def unseen_landscape(
    data: pd.DataFrame,
    features: Sequence[str],
    kinds: Sequence[str] = ("ridge",),
    *,
    predictors: str = "embeddings",
    max_train_cells: int | None = None,
    n_boot: int = 500,
    block_size_m: float = 1000.0,
    strata: bool = False,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    n_jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Train on all other landscapes and predict the held-out one.

    With ``strata`` the scores by LiDAR height class are appended as the
    experiment ``unseen-strata``.

    Every score carries a 95% interval from resampling 1 km blocks of the test
    landscape. The training cells within ``buffer_m`` of the held-out
    landscape are left out (on the ground; ``crs_of`` gives the CRS of each
    landscape, one CRS without it). ``max_train_cells`` then caps the cells
    drawn from each training landscape (used to keep the tree model
    tractable).
    """
    names = list(dict.fromkeys(data["landscape"]))
    if len(names) < 2:
        raise DataError("the unseen-landscape test needs at least two landscapes")
    slim = models.fit_columns(data, features)
    tests = {name: data[data["landscape"] == name].reset_index(drop=True) for name in names}
    cells = data[["landscape", "x_center", "y_center"]]  # what the buffer reads, without copying the table
    calls: list[Callable[[], dict[str, Any]]] = []
    where: list[tuple[str, str]] = []
    for name in names:
        others = (data["landscape"] != name).to_numpy()
        keep = others.copy()
        keep[others] = far_from(cells[others], tests[name], buffer_m, crs_of)
        for kind in kinds:
            cap = max_train_cells if kind != "ridge" else None
            calls.append(partial(_unseen_args, kind, slim, keep, cap, tests[name], features))
            where.append((name, kind))
    rows: list[dict[str, Any]] = []
    predictions: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for (name, kind), predicted in zip(where, models.run_fits(calls, n_jobs), strict=True):
        test = tests[name]
        blocks = block_labels(test[["x_center", "y_center"]].to_numpy(), block_size_m)
        predictions[(name, kind)] = predicted
        base = {
            "experiment": "unseen", "test": name, "predictors": predictors,
            "model": kind, "k": len(names) - 1,
        }
        if strata:
            rows += stratified_scores(test, predicted, base)
        rows += _scores_with_intervals(test, predicted, base, blocks, n_boot)
        if log and kind == kinds[-1]:
            log(f"unseen: {name} done")
    return results.frame(rows), predictions


def compare_predictors(
    data: pd.DataFrame,
    predictor_sets: Mapping[str, Sequence[str]],
    kind: str = "trees",
    *,
    max_train_cells: int | None = 6000,
    block_size_m: float = 1000.0,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    n_jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Run the within and unseen tests for several predictor sets with one model.

    ``buffer_m`` separates the training and test cells of both. The unseen
    test needs three landscapes or more; with fewer it is skipped, and
    ``log`` says so.
    """
    if not predictor_sets:
        raise ConfigError("no predictor set given")
    frames = []
    for label, columns in predictor_sets.items():
        within = within_landscape(
            data, columns, (kind,), predictors=label,
            block_size_m=block_size_m, buffer_m=buffer_m, n_jobs=n_jobs,
        )
        frames.append(within)
        if data["landscape"].nunique() > 2:
            unseen, _ = unseen_landscape(
                data, columns, (kind,), predictors=label,
                max_train_cells=max_train_cells, n_boot=0, block_size_m=block_size_m, buffer_m=buffer_m,
                crs_of=crs_of, n_jobs=n_jobs,
            )
            frames.append(unseen)
        elif log:
            log(f"predictors: {label}: unseen skipped, it needs more than "
                f"{data['landscape'].nunique()} landscapes")
        if log:
            log(f"predictors: {label} done")
    return pd.concat(frames, ignore_index=True)


def direct_height_map(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Score a height-map column against LiDAR height with no model in between.

    This is how a user would read a published canopy-height map. Cells where
    the map has no value are left out and counted.
    """
    rows: list[dict[str, Any]] = []
    for name, part in data.groupby("landscape", sort=False):
        valid = part[column].notna().to_numpy()
        base = {
            "experiment": "heightmap-direct", "test": name,
            "predictors": column, "model": "none",
        }
        if valid.sum() >= MIN_SUBSET_CELLS:
            scores = regression_scores(
                part["height"].to_numpy()[valid], part[column].to_numpy()[valid]
            )
            rows += results.rows(base, "height", scores)
        rows += results.rows(base, "height", {"cells_without_value": float((~valid).sum())})
    return results.frame(rows)


__all__ = [
    "compare_predictors",
    "direct_height_map",
    "transfer",
    "unseen_landscape",
    "within_landscape",
]
