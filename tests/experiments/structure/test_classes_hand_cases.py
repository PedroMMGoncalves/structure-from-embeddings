"""The class test on hand cases: a type no training cell has, and an oracle classifier (review 7.1)."""

import numpy as np
import pandas as pd

from structure_from_embeddings.experiments.structure import classes as experiment
from structure_from_embeddings.methods import models

FEATURES = ["ae_00", "ae_01"]


def _landscapes() -> pd.DataFrame:
    """Three landscapes of 40 cells; type 2 is only in landscape c."""
    rng = np.random.default_rng(6)
    parts = []
    for i, (name, types) in enumerate((("a", [0, 1]), ("b", [0, 1]), ("c", [0, 1, 2]))):
        stype = np.resize(types, 40)
        cover = np.array([0.05, 0.3, 0.8])[stype]
        frame = pd.DataFrame(rng.normal(size=(40, 2)), columns=FEATURES)
        frame["ae_00"] += stype
        frame["x_center"], frame["y_center"] = 50_000.0 * i + 40.0 * np.arange(40), 0.0  # 50 km apart
        parts.append(frame.assign(landscape=name, stype=stype, cover=cover, height=4.0 * stype, shrub=0.1))
    return pd.concat(parts, ignore_index=True)


def test_a_type_without_learnable_training_cells_gets_a_zero_column() -> None:
    data = _landscapes()
    train = pd.concat([data[data["landscape"] == "a"], data[data["landscape"] == "c"].head(3)])  # one cell of 2
    proba = models.fit_type_probabilities("trees", train, data, FEATURES, [0, 1, 2, 3])["proba"]
    assert proba.shape == (len(data), 4)
    assert (proba[:, 2] == 0.0).all() and (proba[:, 3] == 0.0).all()  # one training cell; none
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_the_class_test_gives_a_type_absent_from_training_a_zero_column(monkeypatch) -> None:
    seen: dict[str, np.ndarray] = {}
    original = models.fit_type_probabilities

    def spy(kind, train, test, features, classes, **options):
        result = original(kind, train, test, features, classes, **options)
        seen[test["landscape"].iloc[0]] = result["proba"]
        return result

    monkeypatch.setattr(models, "fit_type_probabilities", spy)
    experiment.coarse_classes(_landscapes(), FEATURES, kind="trees", max_train_cells=None)
    assert set(seen) == {"a", "b", "c"}
    assert (seen["c"][:, 2] == 0.0).all()  # c is held out: no training landscape has type 2
    assert (seen["a"][:, 2] > 0.0).any()


def test_an_oracle_classifier_scores_exactly_one(monkeypatch) -> None:
    def oracle(kind, train, test, features, classes, **options):
        truth = test["stype"].to_numpy()
        return {"proba": (truth[:, None] == np.asarray(classes)[None, :]).astype(float)}

    monkeypatch.setattr(models, "fit_type_probabilities", oracle)
    results = experiment.coarse_classes(_landscapes(), FEATURES, kind="trees")
    assert set(results["target"]) == {"3 types", "3 cover groups"}
    assert (results["value"] == 1.0).all(), results[results["value"] != 1.0]
    assert set(results["metric"]) == {"exact", "accuracy_top80", "accuracy_top60", "accuracy_top50",
                                      "share_at_90"}
