"""The confidence bands on hand cases: per-class factors, bootstrap draws and caps, band factors (review 7.1)."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.methods import confidence
from structure_from_embeddings.methods.models import make_regressor

FEATURES = ["ae_00", "ae_01"]
CELLS = 10


def test_binned_factors_use_each_class_own_factor_and_the_overall_one_for_an_empty_class() -> None:
    ratios = [np.r_[np.full(300, 2.0), np.full(300, 1.0)]]
    classes = [np.r_[np.zeros(300, int), np.ones(300, int)]]
    assert confidence.band_factor(ratios) == 2.0  # the overall factor
    assert list(confidence.binned_factors(ratios, classes, 3)) == [2.0, 1.0, 2.0]


def _landscapes(names: list[str], error: np.ndarray, spread: np.ndarray) -> pd.DataFrame:
    """LiDAR values of 0; ``ae_00`` is the error a cell is to be predicted with, ``ae_01`` its spread."""
    parts = [pd.DataFrame({"landscape": name, "ae_00": error, "ae_01": spread, "cover": 0.0, "height": 0.0,
                           "row": np.arange(len(error)), "x_center": 50_000.0 * i + 40.0 * np.arange(len(error)),
                           "y_center": 0.0}) for i, name in enumerate(names)]  # 50 km apart
    return pd.concat(parts, ignore_index=True)


def test_bootstrap_draws_landscapes_with_replacement_and_caps_each_copy() -> None:
    data = _landscapes(["a", "b", "c"], np.zeros(CELLS), np.zeros(CELLS))
    part = confidence._bootstrap(data, ["a", "b", "c"], np.random.default_rng(1977), 4, 1977)
    # seed 1977 draws c, a, a: a drawn twice counts twice, each copy capped at 4 cells
    assert part["landscape"].value_counts().to_dict() == {"a#1": 4, "a#2": 4, "c#0": 4}
    assert list(dict.fromkeys(part["landscape"])) == ["a#1", "a#2", "c#0"]  # copies in sorted order
    rows = {label: sorted(group["row"]) for label, group in part.groupby("landscape")}
    assert rows["a#1"] == rows["a#2"]  # one seed: both copies keep the same cells
    uncapped = confidence._bootstrap(data, ["a", "b", "c"], np.random.default_rng(1977), None, 1977)
    assert uncapped["landscape"].value_counts().to_dict() == {"c#0": 10, "a#1": 10, "a#2": 10}


def test_fit_member_fits_one_model_per_target_on_its_part() -> None:
    rng = np.random.default_rng(0)
    part = pd.DataFrame(rng.normal(size=(40, 2)), columns=FEATURES)
    part["cover"], part["height"] = part["ae_00"], 3.0 * part["ae_01"]
    fitted = confidence.fit_member("ridge", part, FEATURES, ("cover", "height"), 1977)
    assert set(fitted) == {"cover", "height"}
    x = part[FEATURES].to_numpy()
    for target in ("cover", "height"):
        expected = make_regressor("ridge").fit(x, part[target].to_numpy()).predict(x)
        assert np.array_equal(fitted[target].predict(x), expected)


class _Plan:
    """A model that predicts each cell's planned error, plus or minus its planned spread."""

    def __init__(self, sign: float) -> None:
        self.sign = sign

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x[:, 0] + self.sign * x[:, 1]


def test_fit_bands_draws_and_factors_with_fixed_members(monkeypatch) -> None:
    calls: list[tuple[dict[str, int], int]] = []

    def fit_member(kind, part, features, targets, seed):
        calls.append((part["landscape"].value_counts().sort_index().to_dict(), seed))
        bootstrap = part["landscape"].str.contains("#").any()
        # the single model errs by the planned error; the two members are the planned spread apart
        sign = 0.0 if not bootstrap else (1.0 if seed == 1977 else -1.0)
        return {t: _Plan(sign) for t in targets}

    monkeypatch.setattr(confidence, "fit_member", fit_member)
    error = np.r_[np.full(9, 0.1), 0.3]  # error over spread: 1 on 90% of cells, 3 on 10%
    data = _landscapes(["a", "b", "c"], error, np.full(CELLS, 0.1))
    bands = confidence.fit_bands(data, FEATURES, "trees", members=2, max_train_cells=4)
    # each landscape left out: the single model on the others capped, then two members drawn with seed 1977
    assert calls[:3] == [({"b": 4, "c": 4}, 1977), ({"b#1": 4, "c#0": 4}, 1977), ({"b#0": 4, "b#1": 4}, 1978)]
    assert calls[3:6] == [({"a": 4, "c": 4}, 1977), ({"a#1": 4, "c#0": 4}, 1977), ({"a#0": 4, "a#1": 4}, 1978)]
    assert calls[6:9] == [({"a": 4, "b": 4}, 1977), ({"a#1": 4, "b#0": 4}, 1977), ({"a#0": 4, "a#1": 4}, 1978)]
    # the members of the map, on every landscape: c, a, a and a, c, b
    assert calls[9:] == [({"a#1": 4, "a#2": 4, "c#0": 4}, 1977), ({"a#0": 4, "b#2": 4, "c#1": 4}, 1978)]
    assert bands.factors == {"cover": 1.0, "height": 1.0}
    assert list(bands.usual_spread["cover"]) == [0.1, 0.1, 0.1]  # every class has too few cells: overall
    assert bands.class_widths["cover"] == pytest.approx([0.1, 0.1, 0.1])
    assert bands.class_widths["height"] == pytest.approx([0.1] * 5)
    # a cell whose members are twice the usual spread apart gets twice the width
    widths = bands.half_widths(np.array([[0.1, 0.2], [0.1, 0.05]]))
    assert widths["cover"] == pytest.approx([0.2, 0.1])
