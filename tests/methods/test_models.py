import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.methods import models
from structure_from_embeddings.methods.models import (
    MODEL_KINDS,
    OUTPUT_COLUMNS,
    fit_outputs,
    fit_predict,
    make_classifier,
    make_regressor,
    predict_outputs,
)
from structure_from_embeddings.methods.stats import class_scores, regression_scores


@pytest.mark.parametrize("kind", ["ridge", "trees"])
def test_probes_fit_a_linear_signal(kind: str) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 4))
    y = 2.0 * x[:, 0] - x[:, 1]
    model = make_regressor(kind).fit(x[:400], y[:400])
    assert regression_scores(y[400:], model.predict(x[400:]))["r2"] > 0.9
    labels = (y > 0).astype(int)
    classifier = make_classifier(kind).fit(x[:400], labels[:400])
    assert class_scores(labels[400:], classifier.predict(x[400:]))["exact"] > 0.9


def test_model_kinds_and_unknown_kind() -> None:
    assert MODEL_KINDS == ("ridge", "trees", "mlp", "net")
    assert make_regressor("mlp") is not make_regressor("mlp")
    assert make_classifier("mlp") is not None
    with pytest.raises(ConfigError):
        make_regressor("forest")
    with pytest.raises(ConfigError):
        make_classifier("forest")


def test_ridge_statistics_reproduce_the_fitted_probe_and_add_up() -> None:
    from structure_from_embeddings.methods.models import RidgeStatistics, one_against_rest

    rng = np.random.default_rng(0)
    x = rng.normal(size=(900, 8)) * rng.uniform(0.1, 5.0, 8) + rng.normal(size=8)
    x[:, 3] = 2.5  # a constant column must not break the scaling
    y = 2.0 * x[:, 0] - x[:, 1] + rng.normal(size=900)
    labels = np.digitize(y, [-3.0, 0.0, 3.0])
    targets = np.column_stack([y, one_against_rest(labels, range(4))])
    whole = RidgeStatistics.from_arrays(x, targets)
    parts = RidgeStatistics.from_arrays(x[:300], targets[:300]) + RidgeStatistics.from_arrays(
        x[300:], targets[300:]
    )
    new = rng.normal(size=(200, 8)) * 2.0
    scores = parts.solve().predict(new)
    assert np.allclose(scores, whole.solve().predict(new))
    assert np.allclose(scores[:, 0], make_regressor("ridge").fit(x, y).predict(new), atol=1e-8)
    assert (scores[:, 1:].argmax(axis=1) == make_classifier("ridge").fit(x, labels).predict(new)).all()
    assert one_against_rest(np.array([0, 2]), [0, 1, 2]).tolist() == [[1, -1, -1], [-1, -1, 1]]
    with pytest.raises(DataError):
        RidgeStatistics.from_arrays(x[:5], targets[:4])
    with pytest.raises(DataError):
        RidgeStatistics.from_arrays(x[:1], targets[:1]).solve()


@pytest.mark.parametrize("kind", ["ridge", "trees"])
def test_a_structure_type_seen_once_in_training_does_not_break_the_classifier(data, kind) -> None:
    # Regression: with 25 landscapes a fold held one cell of the tallest type and the
    # tree model's stratified early-stopping split raised. More than 10,000 training
    # cells are needed to switch that split on.
    features = embedding_columns(data)
    train = pd.concat([data, data, data], ignore_index=True)
    assert len(train) > 10_000
    train.loc[train.index[0], "stype"] = 9
    test = data[data["landscape"] == "south"].reset_index(drop=True)
    predicted = fit_predict(kind, train, test, features, targets=())
    assert len(predicted["stype"]) == len(test)
    assert 9 not in set(predicted["stype"])


def test_classifier_falls_back_to_the_majority_when_one_type_is_learnable(data) -> None:
    features = embedding_columns(data)
    train = data.head(200).copy()
    train["stype"] = 1
    train.loc[train.index[0], "stype"] = 2
    predicted = fit_predict("ridge", train, data.tail(50), features, targets=())
    assert set(predicted["stype"]) == {1}


def test_predict_outputs_clips_to_physical_ranges_and_leaves_missing_cells_empty(data) -> None:
    features = embedding_columns(data)
    models = fit_outputs(data, features, "ridge")
    sample = data[features].head(50).copy()
    sample.iloc[0, 0] = np.nan
    sample.iloc[1] = 50.0  # far outside the training range
    out = predict_outputs(models, sample, features)
    assert list(out.columns) == list(OUTPUT_COLUMNS)
    assert out.iloc[0].isna().all()
    assert out["cover"].dropna().between(0.0, 1.0).all()
    assert (out["height"].dropna() >= 0.0).all()
    assert out.iloc[2:]["stype"].isin([0, 1, 2]).all()


def test_run_calls_gives_the_same_results_in_parallel(data) -> None:
    # Two ridge and two tree fits in this process and in two workers (one worker start).
    features = embedding_columns(data)
    cells = data.sample(300, random_state=0)
    train, test = cells.iloc[:200], cells.iloc[200:]

    def call(kind: str, rows: pd.DataFrame):
        return lambda: {"kind": kind, "train": rows, "test": test, "features": features}

    calls = [call(kind, rows) for kind in ("ridge", "trees") for rows in (train, train.iloc[:150])]
    one = models.run_calls(calls, 1, models.fit_predict)
    two = models.run_calls(calls, 2, models.fit_predict)
    assert len(one) == len(two) == 4
    for first, second in zip(one, two, strict=True):
        assert set(first) == set(second) == {"cover", "height", "shrub", "stype"}
        for target, values in first.items():
            np.testing.assert_array_equal(values, second[target])


@pytest.mark.parametrize("kind", ["ridge", "trees"])
def test_training_with_a_type_seen_once(data, kind) -> None:
    # `map train` (fit_outputs) leaves a type seen once out of the classifier, as the tests' fit_predict does:
    # with more than 10,000 cells the tree model's stratified early-stopping split refuses it
    features = embedding_columns(data)
    train = pd.concat([data, data, data], ignore_index=True)
    assert len(train) > 10_000
    train.loc[train.index[0], "stype"] = 9
    fitted = fit_outputs(train, features, kind)
    assert 9 not in set(fitted["stype"].classes_)
    out = predict_outputs(fitted, data[features].head(50), features)
    assert 9 not in set(out["stype"])

    # one learnable type only: every cell gets the majority type, as in fit_predict
    few = data.head(200).copy()
    few["stype"] = 1
    few.loc[few.index[0], "stype"] = 2
    alone = fit_outputs(few, features, kind)
    assert set(predict_outputs(alone, data[features].tail(50), features)["stype"]) == {1}
    assert (alone["stype"].predict_proba(data[features].tail(5).to_numpy()).max(axis=1) == 1.0).all()

    # every type learnable: the classifier is fitted on the cells as given, so the map model is the same to the bit
    every = fit_outputs(data, features, "ridge")["stype"]
    plain = make_classifier("ridge").fit(data[features].to_numpy(), data["stype"].to_numpy())
    assert np.array_equal(every[0].mean_, plain[0].mean_) and np.array_equal(every[1].coef_, plain[1].coef_)
