import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.methods.confidence import band_factor, calibration_error

FEATURES = [f"ae_{i:02d}" for i in range(4)]


def _landscapes(n: int = 5, cells: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n):
        x = rng.normal(0, 1, (cells, len(FEATURES)))
        frame = pd.DataFrame(x, columns=FEATURES)
        frame["landscape"] = f"l{i}"
        frame["x_center"], frame["y_center"] = 50_000.0 * i + 40.0 * np.arange(cells), 0.0  # 50 km apart
        frame["cover"] = np.clip(0.5 + 0.2 * x[:, 0] + rng.normal(0, 0.05, cells), 0, 1)
        frame["height"] = 10 * frame["cover"] + rng.normal(0, 1, cells)
        frame["shrub"] = 0.3
        frame["stype"] = (frame["cover"] > 0.5).astype(int)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def test_calibration_error_is_zero_when_confidence_matches_accuracy() -> None:
    confidence = np.full(1000, 0.75)
    right = np.arange(1000) % 4 != 0  # 75% right
    ece, bins = calibration_error(confidence, right)
    assert ece == pytest.approx(0.0, abs=1e-12)
    assert len(bins) == 1 and bins["cells"].iloc[0] == 1000
    overconfident, _ = calibration_error(np.full(1000, 0.95), right)
    assert overconfident == pytest.approx(0.2)


def test_band_factor_weights_landscapes_equally() -> None:
    small, large = np.full(10, 5.0), np.full(1000, 1.0)
    # by cells the 90% quantile would be 1; by landscape half the weight is on 5
    assert band_factor([small, large], level=0.6) == 5.0
    assert band_factor([small, large], level=0.4) == 1.0


def test_fit_bands_gives_a_band_per_target_and_predict_outputs_writes_it() -> None:
    from structure_from_embeddings.methods.confidence import fit_bands
    from structure_from_embeddings.methods.models import (
        CONFIDENCE_COLUMNS,
        fit_outputs,
        predict_outputs,
    )

    data = _landscapes(n=4, cells=200)
    bands = fit_bands(data, FEATURES, "trees", members=3)
    assert set(bands.factors) == {"cover", "height"} and all(f > 0 for f in bands.factors.values())
    widths = bands.half_widths(data[FEATURES].to_numpy()[:50])
    assert widths["height"].shape == (50,) and (widths["height"] >= 0).all()
    models = fit_outputs(data, FEATURES, "trees")
    table = data[FEATURES].head(20).copy()
    table.iloc[0, 0] = np.nan
    out = predict_outputs(models, table, FEATURES, bands=bands)
    assert list(out.columns[-3:]) == list(CONFIDENCE_COLUMNS)
    assert out["type_probability"].iloc[1:].between(0, 1).all()
    assert out.iloc[0].isna().all()
    assert list(predict_outputs(models, table, FEATURES).columns) == ["cover", "height", "shrub", "stype"]


def test_fit_bands_needs_two_members() -> None:
    from structure_from_embeddings.methods.confidence import fit_bands

    with pytest.raises(ConfigError):
        fit_bands(_landscapes(), FEATURES, "trees", members=1)


def test_binned_factors_fall_back_where_a_class_is_small() -> None:
    from structure_from_embeddings.methods.confidence import (
        band_classes,
        binned_factors,
        class_labels,
    )

    assert list(band_classes("height", np.array([1.0, 3.0, 25.0]))) == [0, 1, 4]
    assert class_labels("cover") == ["below 0.1", "0.1-0.4", "above 0.4"]
    ratios = [np.r_[np.full(300, 1.0), np.full(5, 9.0)]]
    classes = [np.r_[np.zeros(300, int), np.ones(5, int)]]
    factors = binned_factors(ratios, classes, 3)
    assert factors[0] == 1.0  # enough cells: its own factor
    assert factors[1] == factors[2] == 1.0  # too few cells: the overall factor (90% quantile is 1)


def test_reference_spread_is_the_median_per_class() -> None:
    from structure_from_embeddings.methods.confidence import reference_spread

    spreads = [np.r_[np.full(300, 1.0), np.full(300, 3.0)]]
    classes = [np.r_[np.zeros(300, int), np.ones(300, int)]]
    assert list(reference_spread(spreads, classes, 3)) == [1.0, 3.0, 2.0]  # empty class: overall median


class _Constant:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.value)


def test_combined_band_widens_only_where_the_spread_is_unusual() -> None:
    from structure_from_embeddings.methods.confidence import Bands

    # two members 2 m apart: spread 1 m
    members = ({"height": _Constant(10.0)}, {"height": _Constant(12.0)})
    widths = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    usual = np.array([0.5, 0.5, 2.0, 0.5, 0.5])
    bands = Bands(targets=("height",), members=members, factors={"height": 9.0},
                  class_widths={"height": widths}, usual_spread={"height": usual})
    x = np.zeros((2, 1))
    out = bands.half_widths(x, {"height": np.array([7.0, 15.0])})["height"]
    assert out[0] == pytest.approx(3.0)  # 5-10 m class: spread below usual, fixed width
    assert out[1] == pytest.approx(8.0)  # 10-20 m class: spread twice the usual, width doubled


def test_band_factor_takes_the_exact_rank() -> None:
    # the 90% quantile of n equally weighted values is the ceil(0.9 n)-th: the 9th of 10, the 27th of 30, the
    # 2700th of 3000, not the next one up that a cumulative sum just below 0.9 gives
    for n, rank in ((10, 9), (30, 27), (3000, 2700)):
        assert band_factor([np.arange(1.0, n + 1.0)], 0.9) == float(rank)
    # two landscapes of 10 cells, weighted equally: 0.9 is reached at the 18th of the 20 sorted values
    assert band_factor([np.arange(1.0, 11.0), np.arange(1.0, 11.0) + 0.5], 0.9) == 9.5
    assert band_factor([np.arange(1.0, 11.0)], 0.85) == 9.0  # 8.5 cells: the 9th


def test_band_factor_at_level_one() -> None:
    for n in (3, 10, 30, 49):
        assert band_factor([np.arange(1.0, n + 1.0)], 1.0) == float(n)
    assert band_factor([np.arange(1.0, 4.0), np.arange(1.0, 8.0)], 1.0) == 7.0


def test_fit_bands_never_trains_a_fold_on_cells_near_the_held_out_landscape(monkeypatch) -> None:
    # review R3: the factors of `sfe map train --confidence` come from leaving each landscape out; a neighbour's
    # cells within 500 m of it must not train that fold (the rule of the calibration experiment's ensembles)
    from scipy.spatial import cKDTree

    from structure_from_embeddings.data.targets import derive_targets
    from structure_from_embeddings.methods import confidence

    from ..conftest import N_SIDE, synthetic_table

    a, b = synthetic_table("a", seed=0), synthetic_table("b", seed=1)
    b["y_center"] += N_SIDE * 40.0  # b's southern row 40 m north of a's northern row
    c = synthetic_table("c", seed=2, offset_m=50_000.0)
    data = pd.concat([derive_targets(t) for t in (a, b, c)], ignore_index=True)
    data["cell"] = np.arange(len(data), dtype=float)
    features = ["ae_00", "ae_01", "cell"]
    seen: list[set[int]] = []
    fit = confidence.fit_member

    def spy(kind, part, features, targets, seed):
        seen.append({int(v) for v in part["cell"]})
        return fit(kind, part, features, targets, seed)

    monkeypatch.setattr(confidence, "fit_member", spy)
    confidence.fit_bands(data, features, "ridge", members=2)
    xy = data[["x_center", "y_center"]].to_numpy()
    distance, _ = cKDTree(xy[(data["landscape"] == "a").to_numpy()]).query(xy, k=1)
    in_b = (data["landscape"] == "b").to_numpy()
    near = set(data.loc[in_b & (distance < 500.0), "cell"].astype(int))
    assert len(near) == 12 * N_SIDE
    a_out = seen[:3]  # a left out: the single model, then the two members of its fold
    assert all(not near & cells for cells in a_out)
    assert set(data.loc[in_b & (distance >= 500.0), "cell"].astype(int)) <= a_out[0]  # b's far cells still train
    assert any(near & cells for cells in seen[9:])  # the members of the map train on every cell
