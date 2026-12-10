"""The reliability test on a hand case: the members' predictions are fixed (review 7.1)."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.structure import reliability as experiment
from structure_from_embeddings.methods import models

# per test cell: the error of the ensemble mean and the spread of its two members
ERROR = np.array([0.1, 0.2, 0.3, 0.3, 0.6])
SPREAD = np.array([0.1, 0.2, 0.3, 0.3, 0.5])


def test_reliability_scores_a_hand_case(monkeypatch) -> None:
    names = ["a", "b", "c"]
    data = pd.concat([pd.DataFrame({"landscape": name, "ae_00": np.arange(5.0), "cover": 0.5, "height": 4.0,
                                    "x_center": 50_000.0 * i + 40.0 * np.arange(5), "y_center": 0.0})
                      for i, name in enumerate(names)], ignore_index=True)
    fits: dict[str, int] = {}
    trained: dict[str, set[str]] = {}

    def fit_predict(kind, train, test, features, targets, *, with_types=True):
        name = test["landscape"].iloc[0]
        sign = 1.0 if fits.setdefault(name, 0) == 0 else -1.0  # the members: mean + spread, mean - spread
        fits[name] += 1
        trained.setdefault(name, set()).update(train["landscape"])
        assert not with_types
        return {t: test[t].to_numpy() + ERROR + sign * SPREAD for t in targets}

    monkeypatch.setattr(models, "fit_predict", fit_predict)
    results = experiment.reliability(data, ["ae_00"], kind="ridge", members=2, max_train_cells=None)
    assert fits == dict.fromkeys(names, 2)
    for name in names:
        assert name not in trained[name]
        for target in ("cover", "height"):
            scores = results[(results["test"] == name) & (results["target"] == target)].set_index("metric")["value"]
            assert scores["disagreement"] == pytest.approx(0.28)
            assert scores["error"] == pytest.approx(0.3)
            # one cell in the top 20%: the largest error (0.6) is in the most disputed cell (0.5)
            assert scores["capture"] == 1.0
            assert scores["error_ratio"] == pytest.approx(0.6 / 0.1)
            assert scores["spearman"] == pytest.approx(1.0)
