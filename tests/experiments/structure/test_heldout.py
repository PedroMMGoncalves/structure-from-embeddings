import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import heldout
from structure_from_embeddings.methods import models
from structure_from_embeddings.methods.results import RESULT_COLUMNS

FOLDS = {"block_size_m": 800.0, "buffer_m": 200.0}


def _value(results: pd.DataFrame, **where) -> float:
    mask = np.ones(len(results), bool)
    for column, wanted in where.items():
        mask &= (results[column] == wanted).to_numpy()
    assert mask.sum() == 1, where
    return float(results.loc[mask, "value"].iloc[0])


def test_within_landscape_recovers_the_signal_and_predicts_every_cell(data, monkeypatch) -> None:
    # A spy on the fit records the cells each fold predicts: together the folds
    # of a landscape must predict each of its cells exactly once.
    features = embedding_columns(data)
    tested: dict[str, list[int]] = {}
    original = models.fit_predict

    def spy(kind, train, test, features, *args, **kwargs):
        (name,) = set(test["landscape"])
        tested.setdefault(name, []).extend(test.index.tolist())
        return original(kind, train, test, features, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    results = heldout.within_landscape(data, features, ("ridge",), **FOLDS)
    assert list(results.columns) == list(RESULT_COLUMNS)
    assert set(results["test"]) == {"north", "centre", "south"}
    assert _value(results, test="north", target="cover", metric="r2") > 0.9
    assert _value(results, test="north", target="height", metric="rmse") < 1.5
    assert _value(results, test="south", target="stype", metric="within_one") > 0.9
    sizes = data["landscape"].value_counts()
    assert set(tested) == set(sizes.index)
    for name, cells in tested.items():
        assert len(cells) == sizes[name], name
        assert sorted(cells) == list(range(sizes[name])), name


def test_unseen_landscape_scores_carry_block_bootstrap_intervals(data) -> None:
    features = embedding_columns(data)
    results, predictions = heldout.unseen_landscape(data, features, ("ridge",), n_boot=50)
    assert set(results["test"]) == {"north", "centre", "south"}
    assert (results["k"] == 2).all()
    row = results[(results["test"] == "centre") & (results["target"] == "cover")]
    rmse = row[row["metric"] == "rmse"].iloc[0]
    assert rmse["low"] <= rmse["value"] <= rmse["high"]
    assert rmse["value"] < 0.05
    assert ("centre", "ridge") in predictions


def test_unseen_landscape_never_trains_on_the_test_landscape(data, monkeypatch) -> None:
    seen: list[tuple[set, set]] = []
    original = models.fit_predict

    def spy(kind, train, test, features, *args, **kwargs):
        seen.append((set(train["landscape"]), set(test["landscape"])))
        return original(kind, train, test, features, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    heldout.unseen_landscape(data, embedding_columns(data), ("ridge",), n_boot=0)
    assert len(seen) == 3
    assert all(len(test) == 1 and not (train & test) for train, test in seen)


def test_max_train_cells_caps_the_slower_models_only(data, monkeypatch) -> None:
    sizes: dict[str, int] = {}
    original = models.fit_predict

    def spy(kind, train, test, features, *args, **kwargs):
        sizes[kind] = len(train)
        return original(kind, train, test, features, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    heldout.unseen_landscape(
        data, embedding_columns(data), ("ridge", "trees"), n_boot=0, max_train_cells=100
    )
    assert sizes["trees"] == 200  # 100 from each of the two training landscapes
    assert sizes["ridge"] > 200


def test_compare_predictors_ranks_informative_above_noise(data) -> None:
    rng = np.random.default_rng(0)
    extended = data.assign(noise=rng.normal(size=len(data)))
    results = heldout.compare_predictors(
        extended,
        {"signal": embedding_columns(data), "noise": ["noise"]},
        kind="ridge",
        max_train_cells=None,
        **FOLDS,
    )
    assert set(results["experiment"]) == {"within", "unseen"}
    for experiment in ("within", "unseen"):
        signal = results[
            (results["experiment"] == experiment)
            & (results["predictors"] == "signal")
            & (results["target"] == "cover")
            & (results["metric"] == "rmse")
        ]["value"].mean()
        noise = results[
            (results["experiment"] == experiment)
            & (results["predictors"] == "noise")
            & (results["target"] == "cover")
            & (results["metric"] == "rmse")
        ]["value"].mean()
        assert signal < 0.5 * noise
    with pytest.raises(ConfigError):
        heldout.compare_predictors(data, {})


def test_unseen_needs_two_landscapes(data) -> None:
    with pytest.raises(DataError, match="two"):
        heldout.unseen_landscape(data[data["landscape"] == "north"], embedding_columns(data))


def test_training_tables_are_built_one_fit_at_a_time(data, monkeypatch) -> None:
    # Regression: the parallel version built every fit's training table before running
    # any, which for 29 landscapes needed about 25 GB and ran out of memory.
    features = embedding_columns(data)
    alive = {"now": 0, "most": 0}
    original_args, original_fit = heldout._unseen_args, models.fit_predict

    def counting_args(*args, **kwargs):
        alive["now"] += 1
        alive["most"] = max(alive["most"], alive["now"])
        return original_args(*args, **kwargs)

    def releasing_fit(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        alive["now"] -= 1
        return result

    monkeypatch.setattr(heldout, "_unseen_args", counting_args)
    monkeypatch.setattr(models, "fit_predict", releasing_fit)
    heldout.unseen_landscape(data, features, ("ridge", "trees"), n_boot=0, max_train_cells=300)
    assert alive["most"] == 1


def test_direct_height_map_scores_without_a_model_and_counts_gaps(data) -> None:
    extended = data.assign(map_height=data["height"] - 2.0)
    extended.loc[extended.index[:5], "map_height"] = np.nan
    results = heldout.direct_height_map(extended, "map_height")
    north = results[results["test"] == "north"].set_index("metric")["value"]
    assert north["bias"] == pytest.approx(-2.0)
    assert north["rmse"] == pytest.approx(2.0)
    assert north["cells_without_value"] == 5.0
    assert set(results["experiment"]) == {"heightmap-direct"}


def test_unseen_landscape_appends_strata_only_when_asked(data) -> None:
    from structure_from_embeddings.data.embeddings import embedding_columns

    features = embedding_columns(data)
    plain, _ = heldout.unseen_landscape(data, features, ("ridge",), n_boot=0)
    with_strata, _ = heldout.unseen_landscape(data, features, ("ridge",), n_boot=0, strata=True)
    assert set(plain["experiment"]) == {"unseen"}
    assert set(with_strata["experiment"]) == {"unseen", "unseen-strata"}


def test_transfer_trains_only_on_the_other_landscapes(data, monkeypatch) -> None:
    features = embedding_columns(data)
    seen: list[tuple[set, set]] = []
    original = models.fit_predict

    def spy(kind, train, test, columns, *args, **kwargs):
        seen.append((set(train["landscape"]), set(test["landscape"])))
        return original(kind, train, test, columns, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    results, predictions = heldout.transfer(data, features, ["centre", "south"], ("ridge",), n_boot=20)
    assert seen == [({"north"}, {"centre", "south"})]  # one fit, never on a test landscape
    assert set(results["experiment"]) == {"transfer", "transfer-strata"}
    assert set(results["test"]) == {"centre", "south"}
    assert (results.loc[results["experiment"] == "transfer", "k"] == 1).all()
    rmse = results[
        (results["experiment"] == "transfer") & (results["test"] == "south")
        & (results["target"] == "cover") & (results["metric"] == "rmse")
    ].iloc[0]
    assert rmse["low"] <= rmse["value"] <= rmse["high"] and rmse["value"] < 0.05
    n_south = int((data["landscape"] == "south").sum())
    assert len(predictions[("south", "ridge")]["cover"]) == n_south


def test_transfer_rejects_unknown_or_all_test_landscapes(data) -> None:
    features = embedding_columns(data)
    with pytest.raises(ConfigError, match="not in the data"):
        heldout.transfer(data, features, ["nowhere"])
    with pytest.raises(DataError, match="at least one training"):
        heldout.transfer(data, features, ["north", "centre", "south"])


def test_unseen_ignores_training_cells_near_the_held_out_landscape() -> None:
    # review F10: two landscapes sharing a strip of four rows, as palma_tilos and palma_barlovento; each held-out
    # landscape is predicted as if the other's cells within 500 m of it had never been in the table
    from scipy.spatial import cKDTree

    from structure_from_embeddings.data.targets import derive_targets

    from ...conftest import N_SIDE, synthetic_table

    a, b = synthetic_table("a", seed=0), synthetic_table("b", seed=1)
    b["y_center"] += (N_SIDE - 4) * 40.0
    data = pd.concat([derive_targets(a), derive_targets(b)], ignore_index=True)
    data["stype"] = (data["cover"] > 0.5).astype(int)
    features = embedding_columns(data)
    _, predicted = heldout.unseen_landscape(data, features, ("ridge",), n_boot=0)
    xy = data[["x_center", "y_center"]].to_numpy()
    for name in ("a", "b"):
        mine = (data["landscape"] == name).to_numpy()
        distance, _ = cKDTree(xy[mine]).query(xy, k=1)
        apart = data[mine | (distance >= 500.0)].reset_index(drop=True)
        assert len(apart) < len(data)
        _, expected = heldout.unseen_landscape(apart, features, ("ridge",), n_boot=0)
        for target in ("cover", "height", "shrub"):
            np.testing.assert_allclose(predicted[(name, "ridge")][target], expected[(name, "ridge")][target],
                                       rtol=1e-10, atol=1e-12)
