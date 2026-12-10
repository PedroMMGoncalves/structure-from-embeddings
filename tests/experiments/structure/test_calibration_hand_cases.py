"""The calibration test on hand cases: the ensemble is replaced by fixed outputs (review 7.1)."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.structure import calibration as experiment

FEATURES = ["ae_00"]
CELLS = 10  # 9 cells with error 0.1, 1 with error 0.3
# the spread is the same in every cell, so its rank correlation with the error is not defined
pytestmark = pytest.mark.filterwarnings("ignore:An input array is constant")


def _landscapes(names: list[str]) -> pd.DataFrame:
    # LiDAR values of 0, so that the error of a prediction is the prediction itself, exactly
    parts = [pd.DataFrame({"landscape": name, "ae_00": np.arange(CELLS, dtype=float), "cover": 0.0,
                           "height": 0.0, "stype": np.arange(CELLS) % 2}) for name in names]
    return pd.concat(parts, ignore_index=True)


def _fixed_ensemble(errors: dict[str, np.ndarray]):
    """Mean = LiDAR value + the landscape's errors, spread 0.1, the true type with probability 1."""
    seen: dict[str, set[str]] = {}

    def ensemble(kind, train, test, features, targets, classes, **_options):
        name = test["landscape"].iloc[0]
        seen[name] = set(train["landscape"])
        error = errors[name]
        mean = np.column_stack([test[t].to_numpy() + error for t in targets])
        proba = (test["stype"].to_numpy()[:, None] == np.asarray(classes)[None, :]).astype(float)
        return {"mean": mean, "spread": np.full(mean.shape, 0.1), "proba": proba}

    return ensemble, seen


def _value(results: pd.DataFrame, test: str, target: str, metric: str) -> float:
    row = results[(results["test"] == test) & (results["target"] == target) & (results["metric"] == metric)]
    assert len(row) == 1, (test, target, metric)
    return float(row["value"].iloc[0])


def test_ninety_percent_of_errors_at_the_spread_give_factor_one_and_coverage_ninety(monkeypatch) -> None:
    names = ["a", "b", "c", "d"]
    usual = np.r_[np.full(9, 0.1), 0.3]
    ensemble, seen = _fixed_ensemble(dict.fromkeys(names, usual))
    monkeypatch.setattr(experiment, "ensemble", ensemble)
    results = experiment.calibration(_landscapes(names), FEATURES, kind="trees", members=2)
    for name in names:
        assert seen[name] == set(names) - {name}  # the ensemble of a landscape trains on the others
        for target in ("cover", "height"):
            assert _value(results, name, target, "factor") == 1.0
            assert _value(results, name, target, "rmse") == pytest.approx(np.sqrt((9 * 0.01 + 0.09) / 10))
            for suffix in ("", "_binned", "_constant", "_combined"):
                assert _value(results, name, target, f"coverage{suffix}") == pytest.approx(0.9), suffix
                assert _value(results, name, target, f"width{suffix}") == pytest.approx(0.1), suffix
        assert _value(results, name, "stype", "ece") == 0.0
        assert _value(results, name, "stype", "exact") == 1.0
        assert _value(results, name, "stype", "confidence") == 1.0


def test_the_factor_of_a_landscape_never_reads_its_own_errors(monkeypatch) -> None:
    # d errs by 0.5 on every cell (error over spread 5): the factor of a, b and c reads it, that of d does not
    names = ["a", "b", "c", "d"]
    usual = np.r_[np.full(9, 0.1), 0.3]
    errors = {"a": usual, "b": usual, "c": usual, "d": np.full(CELLS, 0.5)}
    ensemble, _seen = _fixed_ensemble(errors)
    monkeypatch.setattr(experiment, "ensemble", ensemble)
    results = experiment.calibration(_landscapes(names), FEATURES, kind="trees", members=2)
    assert _value(results, "d", "cover", "factor") == 1.0  # from a, b and c only
    assert _value(results, "d", "cover", "coverage") == 0.0  # its own errors of 0.5 fall outside 0.1
    for name in ("a", "b", "c"):
        # two usual landscapes and d, each weighted a third: the 90% quantile is in d
        assert _value(results, name, "cover", "factor") == pytest.approx(5.0)
        assert _value(results, name, "cover", "coverage") == 1.0
        assert _value(results, name, "cover", "width") == pytest.approx(0.5)
