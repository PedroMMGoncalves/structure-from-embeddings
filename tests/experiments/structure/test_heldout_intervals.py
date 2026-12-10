"""The held-out scores and their intervals, against a hand computation (review 7.1, 7.2)."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import heldout
from structure_from_embeddings.methods.models import make_regressor
from structure_from_embeddings.methods.stats import (
    BLOCK_BOOTSTRAP_SEED,
    class_scores,
    regression_scores,
)
from structure_from_embeddings.methods.validation import block_labels, spatial_block_folds


def _hand_interval(truth, guess, blocks, metric, n_boot, scorer=regression_scores):
    """The 95% percentile interval of ``metric`` when whole blocks are drawn with replacement."""
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    rng = np.random.default_rng(BLOCK_BOOTSTRAP_SEED)
    values = []
    for _ in range(n_boot):
        index = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        values.append(scorer(truth[index], guess[index])[metric])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _row(results: pd.DataFrame, **where) -> pd.Series:
    mask = np.ones(len(results), bool)
    for column, wanted in where.items():
        mask &= (results[column] == wanted).to_numpy()
    assert mask.sum() == 1, where
    return results[mask].iloc[0]


def _test_table() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(4)
    x = (np.arange(30) + 0.5) * 100.0  # three 1 km blocks of ten cells
    test = pd.DataFrame({"x_center": x, "y_center": 500.0, "cover": rng.uniform(0, 1, 30),
                         "stype": rng.integers(0, 3, 30)})
    guess = {"cover": test["cover"].to_numpy() + rng.normal(0, 0.1, 30),
             "stype": np.where(rng.uniform(size=30) < 0.7, test["stype"], 0)}
    return test, guess


def test_one_test_block_gives_no_interval() -> None:
    test, guess = _test_table()
    rows = heldout._scores_with_intervals(test, guess, {"test": "t"}, np.zeros(30, int), 50)
    assert rows and all(np.isnan(row["low"]) and np.isnan(row["high"]) for row in rows)
    rmse = next(row for row in rows if row["target"] == "cover" and row["metric"] == "rmse")
    assert rmse["value"] == regression_scores(test["cover"].to_numpy(), guess["cover"])["rmse"]


def test_intervals_draw_whole_one_km_blocks() -> None:
    test, guess = _test_table()
    blocks = block_labels(test[["x_center", "y_center"]].to_numpy(), 1000.0)
    assert list(np.bincount(blocks)) == [10, 10, 10]
    rows = pd.DataFrame(heldout._scores_with_intervals(test, guess, {"test": "t"}, blocks, 50))
    for metric in ("rmse", "r2", "bias"):
        row = _row(rows, target="cover", metric=metric)
        assert (row["low"], row["high"]) == _hand_interval(test["cover"].to_numpy(), guess["cover"], blocks,
                                                           metric, 50)
    row = _row(rows, target="stype", metric="exact")
    assert (row["low"], row["high"]) == _hand_interval(test["stype"].to_numpy(), guess["stype"], blocks,
                                                       "exact", 50, class_scores)


def test_the_unseen_interval_is_the_block_bootstrap_of_its_predictions(data) -> None:
    results, predictions = heldout.unseen_landscape(data, embedding_columns(data), ("ridge",), n_boot=50)
    test = data[data["landscape"] == "centre"].reset_index(drop=True)
    blocks = block_labels(test[["x_center", "y_center"]].to_numpy(), 1000.0)
    guess = predictions[("centre", "ridge")]["cover"]
    row = _row(results, test="centre", target="cover", metric="rmse")
    assert row["value"] == regression_scores(test["cover"].to_numpy(), guess)["rmse"]
    assert (row["low"], row["high"]) == _hand_interval(test["cover"].to_numpy(), guess, blocks, "rmse", 50)


def test_the_transfer_interval_is_the_block_bootstrap_of_its_predictions(data) -> None:
    results, predictions = heldout.transfer(data, embedding_columns(data), ["centre", "south"], ("ridge",),
                                            n_boot=20)
    test = data[data["landscape"] == "south"].reset_index(drop=True)
    blocks = block_labels(test[["x_center", "y_center"]].to_numpy(), 1000.0)
    guess = predictions[("south", "ridge")]["cover"]
    row = _row(results, experiment="transfer", test="south", target="cover", metric="rmse")
    assert (row["low"], row["high"]) == _hand_interval(test["cover"].to_numpy(), guess, blocks, "rmse", 20)


def test_within_landscape_scores_buffered_block_folds(data) -> None:
    features = embedding_columns(data)
    results = heldout.within_landscape(data, features, ("ridge",), block_size_m=800.0, buffer_m=200.0)
    part = data[data["landscape"] == "north"].reset_index(drop=True)
    folds = spatial_block_folds(part[["x_center", "y_center"]].to_numpy(), block_size_m=800.0, buffer_m=200.0,
                                seed=1977)
    x = part[features].to_numpy()
    for target in ("cover", "height"):
        y = part[target].to_numpy()
        out_of_fold = np.full(len(part), np.nan)
        for train, test in folds:
            out_of_fold[test] = make_regressor("ridge").fit(x[train], y[train]).predict(x[test])
        for metric, value in regression_scores(y, out_of_fold).items():
            assert _row(results, test="north", target=target, metric=metric)["value"] == pytest.approx(
                value, rel=1e-12, abs=1e-12), (target, metric)
