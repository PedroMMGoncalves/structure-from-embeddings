"""The hazard scores on hand cases: group agreement, kappa, F1, precision and recall, paired gain (review 7.1)."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.methods.stats import group_scores, kappa_from_confusion, paired_gain

TRUTH = np.array([1, 1, 2, 3, 4, 4])
GUESS = np.array([1, 3, 2, 3, 4, 2])
# rows LiDAR group 1-4, columns predicted group 1-4
CONFUSION = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 1, 0, 1]])


def test_group_scores_of_a_hand_case() -> None:
    scores = group_scores(TRUTH, GUESS)
    assert scores["agreement"] == pytest.approx(4 / 6)
    assert scores["kappa"] == pytest.approx(4 / 7)  # 0.5714: (4/6 - 8/36) / (1 - 8/36)
    assert scores["kappa_linear"] == pytest.approx(11 / 23)  # 0.4783: 1 - (2/9) / (23/54)
    assert scores["macro_f1"] == pytest.approx(2 / 3)
    assert [scores[f"recall_{g}"] for g in (1, 2, 3, 4)] == [0.5, 1.0, 1.0, 0.5]
    assert [scores[f"precision_{g}"] for g in (1, 2, 3, 4)] == [1.0, 0.5, 0.5, 1.0]
    assert scores["mean_abs_group_error"] == pytest.approx(4 / 6)
    assert scores["wrong_two_or_more_groups"] == 1.0 and scores["wrong_too_high"] == 0.5


def test_kappa_from_confusion_of_the_same_table() -> None:
    assert np.array_equal(pd.crosstab(TRUTH, GUESS).to_numpy(), CONFUSION)
    assert kappa_from_confusion(CONFUSION) == pytest.approx(4 / 7)
    assert np.isnan(kappa_from_confusion(np.array([[3, 0], [0, 0]])))  # one class only: kappa undefined


def test_paired_gain_of_a_hand_case() -> None:
    first = pd.Series([0.9, 0.8, 0.7], index=["x", "y", "z"])
    second = pd.Series([0.8, 0.8, 0.5], index=["x", "y", "z"])
    gain = paired_gain(first, second, reps=200, seed=1)
    assert gain["median"] == pytest.approx(0.1) and gain["better"] == 2 and gain["landscapes"] == 3
    assert gain["wilcoxon_p"] == pytest.approx(0.5)  # the tie is dropped: two positive differences
    rng = np.random.default_rng(1)
    draws = [np.median(rng.choice((first - second).to_numpy(), size=3, replace=True)) for _ in range(200)]
    assert (gain["low"], gain["high"]) == (np.percentile(draws, 2.5), np.percentile(draws, 97.5))
