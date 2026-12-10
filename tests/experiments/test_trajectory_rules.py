"""The map-age and trajectory test on an exact case: which years each strategy reads, and its map age."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from structure_from_embeddings.data.pairs import STRUCTURE_COLUMNS
from structure_from_embeddings.data.yearly import year_columns
from structure_from_embeddings.experiments import trajectory
from structure_from_embeddings.experiments.update import changed_cells

YEARS = (2017, 2018, 2019)


def _pair(seed: int, n: int = 300) -> pd.DataFrame:
    """Flown in 2017 and 2019, burned after 2018: the first band of a year is that year's cover, exactly."""
    rng = np.random.default_rng(seed)
    old = rng.uniform(0.3, 0.9, n)
    new = np.where(rng.random(n) < 0.3, 0.02, old)
    table = pd.DataFrame({"landscape": f"l{seed}", "new_cell_id": np.arange(n)})
    for when, value in (("old", old), ("new", new)):
        for column in STRUCTURE_COLUMNS:
            table[f"{when}_{column}"] = value
    for year, cover in zip(YEARS, (old, old, new), strict=True):
        bands = rng.normal(size=(n, len(year_columns(year))))
        bands[:, 0] = cover
        table = pd.concat([table, pd.DataFrame(bands, columns=year_columns(year))], axis=1)
    return table


def test_only_the_strategies_that_read_the_newest_year_see_the_fire(monkeypatch) -> None:
    monkeypatch.setattr(trajectory, "make_regressor", lambda kind: LinearRegression())
    tables = [_pair(seed) for seed in range(6)]
    results = trajectory.trajectory_test(tables, YEARS, kind="ridge", folds=3, targets=("cover",),
                                         max_train_cells=None)
    ages = results.groupby("predictors")["k"].agg(lambda k: sorted(set(k))).to_dict()
    assert ages == {"update": [0, 1, 2], "embeddings": [0, 1, 2], "trajectory": [0], "persistence": [2]}
    rmse = results[(results["target"] == "cover (all)") & (results["metric"] == "rmse")]
    worst = rmse.groupby(["predictors", "k"])["value"].max()
    for strategy in ("update", "embeddings", "trajectory"):
        assert worst[(strategy, 0)] < 1e-6, strategy  # the 2019 band is the new cover
    for strategy in ("update", "embeddings"):
        for age in (1, 2):
            assert worst[(strategy, age)] > 0.05, (strategy, age)  # 2017 and 2018 are before the fire
    persistence = rmse[rmse["predictors"] == "persistence"].set_index("test")["value"]
    for table in tables:
        name = table["landscape"].iloc[0]
        expected = np.sqrt(np.mean((table["old_cover"] - table["new_cover"]) ** 2))
        assert abs(persistence[name] - expected) < 1e-12, name
    stable = results[(results["predictors"] == "persistence") & (results["target"] == "cover (stable)")
                      & (results["metric"] == "rmse")]
    assert (stable["value"] == 0.0).all()
    assert changed_cells(tables[0]).any()
