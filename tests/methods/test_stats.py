import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.targets import HEIGHT_CLASSES
from structure_from_embeddings.methods.stats import (
    BLOCK_BOOTSTRAP_REPS,
    BLOCK_BOOTSTRAP_SEED,
    LANDSCAPE_BOOTSTRAP_REPS,
    LANDSCAPE_BOOTSTRAP_SEED,
    block_bootstrap,
    change_scores,
    class_scores,
    landscape_bootstrap,
    regression_scores,
    stratified_scores,
    subset_rows,
)


def test_regression_scores_values() -> None:
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    scores = regression_scores(truth, truth + 1.0)
    assert scores["rmse"] == pytest.approx(1.0)
    assert scores["bias"] == pytest.approx(1.0)
    assert scores["r2"] == pytest.approx(1.0 - 4.0 / 5.0)
    assert regression_scores(truth, truth)["r2"] == 1.0


def test_regression_scores_edge_cases() -> None:
    assert np.isnan(regression_scores(np.ones(3), np.zeros(3))["r2"])
    with pytest.raises(DataError, match="shape"):
        regression_scores(np.ones(3), np.ones(2))
    with pytest.raises(DataError, match="empty"):
        regression_scores(np.array([]), np.array([]))


def test_class_scores() -> None:
    scores = class_scores(np.array([0, 1, 2, 5]), np.array([0, 2, 2, 0]))
    assert scores == {"exact": 0.5, "within_one": 0.75}
    with pytest.raises(DataError):
        class_scores(np.array([]), np.array([]))


def test_stratified_scores_expose_bias_hidden_by_the_overall_score(data) -> None:
    north = data[data["landscape"] == "north"].reset_index(drop=True)
    flat = {"height": np.full(len(north), north["height"].mean()), "cover": north["cover"].to_numpy()}
    rows = pd.DataFrame(
        stratified_scores(north, flat, {"experiment": "unseen", "test": "north"})
    )
    assert set(rows["experiment"]) == {"unseen-strata"}
    bias = rows[(rows["target"] == "height") & (rows["metric"] == "bias")].set_index("predictors")
    labels = [label for _, _, label in HEIGHT_CLASSES if label in bias.index]
    assert len(labels) >= 2
    # a model that predicts the mean over-predicts short cells and under-predicts tall ones
    assert bias.loc[labels[0], "value"] > 0 > bias.loc[labels[-1], "value"]
    cells = rows[(rows["target"] == "height") & (rows["metric"] == "cells")]["value"].sum()
    assert cells <= len(north)
    cover_rmse = rows[(rows["target"] == "cover") & (rows["metric"] == "rmse")]["value"]
    assert (cover_rmse == 0.0).all()


def test_block_bootstrap_interval_brackets_the_mean_and_is_reproducible() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(5.0, 1.0, 400)
    blocks = np.repeat(np.arange(20), 20)

    def mean(index: np.ndarray) -> float:
        return float(values[index].mean())

    low, high = block_bootstrap(mean, blocks, n_boot=300, seed=3)
    assert low < values.mean() < high
    assert (low, high) == block_bootstrap(mean, blocks, n_boot=300, seed=3)


def test_block_bootstrap_is_wider_when_blocks_are_correlated() -> None:
    rng = np.random.default_rng(2)
    block_effect = np.repeat(rng.normal(0, 1.0, 20), 20)
    values = block_effect + rng.normal(0, 0.1, 400)
    as_blocks = block_bootstrap(lambda i: float(values[i].mean()), np.repeat(np.arange(20), 20))
    as_cells = block_bootstrap(lambda i: float(values[i].mean()), np.arange(400))
    assert (as_blocks[1] - as_blocks[0]) > 3 * (as_cells[1] - as_cells[0])


def test_block_bootstrap_errors() -> None:
    with pytest.raises(DataError, match="two blocks"):
        block_bootstrap(lambda i: 0.0, np.zeros(5))
    with pytest.raises(DataError, match="finite"):
        block_bootstrap(lambda i: float("nan"), np.arange(5), n_boot=5)


def test_bootstrap_resamples_landscapes_not_cells() -> None:
    # One landscape all right, one all wrong: resampling landscapes gives 0, 0.5 or 1;
    # resampling the 200 cells would give an interval close to 0.5.
    counts = pd.DataFrame({"n": [100, 100], "right": [100, 0]}, index=["a", "b"])
    low, high = landscape_bootstrap(counts, lambda s: s["right"] / s["n"], reps=500, seed=1)
    assert (low, high) == (0.0, 1.0)


def test_bootstrap_needs_two_landscapes() -> None:
    with pytest.raises(DataError, match="two landscapes"):
        landscape_bootstrap(pd.DataFrame({"n": [1]}, index=["a"]), lambda s: s["n"])


def test_change_scores_on_a_known_case() -> None:
    before = np.array([1, 1, 1, 1, 3, 3])
    truth = np.array([1, 1, 1, 3, 3, 1])
    guess = np.array([1, 3, 1, 3, 3, 3])
    scores = change_scores(truth, before, guess)
    assert scores["changed_right"] == 0.5
    assert scores["unchanged_kept"] == 0.75
    assert scores["change_precision"] == 0.5
    assert scores["change_detected"] == 0.5
    assert scores["change_f1"] == 0.5
    assert scores["false_change_rate"] == 0.25
    assert scores["agreement"] == pytest.approx(4 / 6)


def test_the_two_bootstraps_keep_their_own_constants() -> None:
    assert (BLOCK_BOOTSTRAP_REPS, BLOCK_BOOTSTRAP_SEED) == (500, 1977)
    assert (LANDSCAPE_BOOTSTRAP_REPS, LANDSCAPE_BOOTSTRAP_SEED) == (2000, 2027)


def test_subset_rows_score_all_stable_and_changed_cells_in_dict_order() -> None:
    import pandas as pd

    rng = np.random.default_rng(0)
    truth = pd.DataFrame({"new_cover": rng.uniform(0, 1, 80), "new_height": rng.uniform(0, 20, 80)})
    predicted = {"cover": truth["new_cover"].to_numpy() + 0.05, "height": truth["new_height"].to_numpy()}
    changed = np.arange(80) < 20  # 20 changed cells: fewer than MIN_SUBSET_CELLS
    rows = subset_rows({"test": "a"}, truth, predicted, changed, ("cover", "height"))
    assert [(r["target"], r["metric"]) for r in rows] == [
        ("cover (all)", "r2"), ("cover (all)", "rmse"), ("cover (all)", "bias"),
        ("height (all)", "r2"), ("height (all)", "rmse"), ("height (all)", "bias"),
        ("cover groups (all)", "exact"),
        ("cover (stable)", "r2"), ("cover (stable)", "rmse"), ("cover (stable)", "bias"),
        ("height (stable)", "r2"), ("height (stable)", "rmse"), ("height (stable)", "bias"),
        ("cover groups (stable)", "exact"),
    ]
    assert rows[2]["value"] == pytest.approx(0.05) and rows[0]["test"] == "a"


def test_kappa_ignores_land_cover_guesses_outside_the_groups() -> None:
    # a guess of 0 (no group) is not a fifth class: kappa is that of the 4 x 4 table without those cells
    from structure_from_embeddings.methods.stats import group_scores, kappa_from_confusion

    truth = np.array([1, 1, 2, 2, 3, 3, 4, 4, 1, 4])
    guess = np.array([1, 2, 2, 2, 3, 4, 4, 4, 0, 0])
    inside = guess > 0
    table = np.zeros((4, 4))
    for t, g in zip(truth[inside], guess[inside], strict=True):
        table[t - 1, g - 1] += 1
    scores = group_scores(truth, guess)
    assert scores["kappa"] == pytest.approx(kappa_from_confusion(table))
    assert scores["kappa"] == pytest.approx(2 / 3)


def test_linear_kappa_keeps_the_group_distances_when_a_group_is_absent() -> None:
    # groups 1, 2 and 4 only: a 2-for-4 error stays two groups apart, as on the four-group scale
    from sklearn.metrics import cohen_kappa_score

    from structure_from_embeddings.methods.stats import group_scores

    truth = np.array([1, 1, 2, 2, 4, 4, 4, 1])
    guess = np.array([1, 2, 2, 4, 4, 4, 2, 1])
    expected = cohen_kappa_score(truth, guess, labels=[1, 2, 3, 4], weights="linear")
    squeezed = cohen_kappa_score(truth, guess, weights="linear")
    assert abs(expected - squeezed) > 1e-3
    assert group_scores(truth, guess)["kappa_linear"] == pytest.approx(expected)


def test_time_intervals_resample_clusters() -> None:
    # issue #89: three landscapes of one cluster all right, one landscape alone all wrong
    from structure_from_embeddings.methods.stats import landscape_bootstrap

    counts = pd.DataFrame({"n": [10, 10, 10, 10], "right": [10, 10, 10, 0]}, index=["a1", "a2", "a3", "b1"])

    def share(s: pd.Series) -> float:
        return float(s["right"] / s["n"])

    assert landscape_bootstrap(counts, share) == (0.25, 1.0)
    clusters = {"a1": "A", "a2": "A", "a3": "A", "b1": "B"}
    assert landscape_bootstrap(counts, share, clusters=clusters) == (0.0, 1.0)
    # every landscape its own cluster: the landscape interval
    alone = {name: name for name in counts.index}
    assert landscape_bootstrap(counts, share, clusters=alone) == landscape_bootstrap(counts, share)
    with pytest.raises(DataError, match="at least two clusters"):
        landscape_bootstrap(counts, share, clusters=dict.fromkeys(counts.index, "A"))


def test_paired_gain_resamples_clusters_and_tests_their_mean_gains() -> None:
    from scipy.stats import wilcoxon

    from structure_from_embeddings.methods.stats import paired_gain

    rng = np.random.default_rng(4)
    index = [f"l{i}" for i in range(12)]
    first = pd.Series(rng.uniform(0.5, 0.9, 12), index=index)
    second = pd.Series(rng.uniform(0.4, 0.8, 12), index=index)
    plain = paired_gain(first, second, reps=200)
    assert paired_gain(first, second, reps=200, clusters={n: n for n in index}) == plain  # alone: the same
    clusters = {n: i // 3 for i, n in enumerate(index)}  # four clusters of three
    grouped = paired_gain(first, second, reps=200, clusters=clusters)
    means = (first - second).groupby(lambda n: clusters[n]).mean().to_numpy()
    assert grouped["wilcoxon_p"] == pytest.approx(float(wilcoxon(means).pvalue))
    assert grouped["median"] == plain["median"] and grouped["better"] == plain["better"]
    assert (grouped["clusters"], grouped["landscapes"]) == (4, 12)


def test_a_landscape_without_a_cluster_is_its_own_cluster_in_the_landscape_bootstrap() -> None:
    # review R2-7: as the docstrings of score_space and score_time say; it was a DataError
    from structure_from_embeddings.methods.stats import landscape_bootstrap

    counts = pd.DataFrame({"n": [10, 10, 10, 10], "right": [10, 10, 10, 0]}, index=["a1", "a2", "a3", "b1"])

    def share(s: pd.Series) -> float:
        return float(s["right"] / s["n"])

    partial = landscape_bootstrap(counts, share, clusters={"a1": "A", "a2": "A", "a3": "A"})
    assert partial == landscape_bootstrap(counts, share, clusters={"a1": "A", "a2": "A", "a3": "A", "b1": "b1"})
    assert partial == (0.0, 1.0)


def test_a_landscape_without_a_cluster_is_its_own_cluster_in_the_paired_gain() -> None:
    # review R2-7: it gave a NaN interval and a NaN p
    from structure_from_embeddings.methods.stats import paired_gain

    rng = np.random.default_rng(5)
    index = [f"l{i}" for i in range(8)]
    first = pd.Series(rng.uniform(0.5, 0.9, 8), index=index)
    second = pd.Series(rng.uniform(0.4, 0.8, 8), index=index)
    known = {"l0": 0, "l1": 0, "l2": 1, "l3": 1}  # l4 to l7 have none
    partial = paired_gain(first, second, reps=200, clusters=known)
    full = paired_gain(first, second, reps=200, clusters={**known, **{f"l{i}": f"own {i}" for i in range(4, 8)}})
    assert partial == full and np.isfinite([partial["low"], partial["high"], partial["wilcoxon_p"]]).all()
    assert partial["clusters"] == 6


def test_the_paired_gain_pairs_the_landscapes_by_name_whatever_their_order() -> None:
    # review of #61: the gains were taken in the sorted order of the aligned index and the clusters in the order
    # of ``first``, so a second series in another order put landscapes into the wrong clusters
    from structure_from_embeddings.methods.stats import paired_gain

    rng = np.random.default_rng(6)
    index = [f"l{i}" for i in range(9)]
    first = pd.Series(rng.uniform(0.5, 0.9, 9), index=index[::-1])
    second = pd.Series(rng.uniform(0.4, 0.8, 9), index=index)
    clusters = {"l0": "A", "l1": "B", "l2": "B", **{f"l{i}": "C" for i in range(3, 9)}}
    aligned = paired_gain(first, second.loc[first.index], reps=200, clusters=clusters)
    assert paired_gain(first, second, reps=200, clusters=clusters) == aligned


def test_the_paired_gain_leaves_out_a_landscape_scored_by_one_strategy_only() -> None:
    from structure_from_embeddings.methods.stats import paired_gain

    rng = np.random.default_rng(7)
    index = [f"l{i}" for i in range(8)]
    first = pd.Series(rng.uniform(0.5, 0.9, 8), index=index)
    second = pd.Series(rng.uniform(0.4, 0.8, 8), index=index)
    both = paired_gain(first.iloc[:7], second.iloc[:7], reps=200)
    gain = paired_gain(first, second.iloc[:7], reps=200)  # l7 has no second score
    assert gain == both and gain["landscapes"] == 7
    assert np.isfinite([gain["median"], gain["low"], gain["high"], gain["wilcoxon_p"]]).all()
