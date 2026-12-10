import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.pairs import STRUCTURE_COLUMNS
from structure_from_embeddings.data.targets import VEGETATION_LAYERS
from structure_from_embeddings.data.yearly import YEARLY_BANDS, YEARLY_TABLE, year_columns
from structure_from_embeddings.experiments.spatial import landscape_grids
from structure_from_embeddings.experiments.trajectory import (
    add_trajectory,
    trajectory_predictors,
    trajectory_test,
)

YEARS = (2017, 2018, 2019)


def _pair(seed: int, n: int = 300) -> pd.DataFrame:
    """A landscape flown in 2017 and 2019; a share of cells burned in 2018."""
    rng = np.random.default_rng(seed)
    cover = rng.uniform(0.3, 0.9, n)
    fire = rng.random(n) < 0.2
    new_cover = np.where(fire, 0.02, cover)
    table = pd.DataFrame({"landscape": f"l{seed}", "new_cell_id": np.arange(n)})
    for when, value in (("old", cover), ("new", new_cover)):
        table[f"{when}_cover"] = value
        table[f"{when}_height"] = 20.0 * value
        table[f"{when}_shrub"] = 0.5 * (1 - value)
        for layer in VEGETATION_LAYERS:
            table[f"{when}_dens_{layer}"] = value
    for year in YEARS:
        state = cover if year == 2017 else new_cover
        values = state[:, None] + rng.normal(0, 0.02, (n, len(YEARLY_BANDS)))
        table = pd.concat([table, pd.DataFrame(values, columns=year_columns(year))], axis=1)
    return table


def test_predictor_sets_name_the_newest_year() -> None:
    sets = trajectory_predictors(YEARS, 2017, 2019)
    assert set(sets) == {"update | 2017", "update | 2018", "update | 2019", "embeddings | 2017",
                         "embeddings | 2018", "embeddings | 2019", "trajectory | 2019"}
    assert len(sets["trajectory | 2019"]) == len(STRUCTURE_COLUMNS) + 3 * len(YEARLY_BANDS)
    assert len(sets["update | 2017"]) == len(STRUCTURE_COLUMNS) + len(YEARLY_BANDS)


def test_map_age_and_trajectory_on_a_synthetic_fire() -> None:
    tables = [_pair(seed) for seed in range(6)]
    results = trajectory_test(tables, YEARS, kind="ridge", folds=3, targets=("cover", "height"))

    def rmse(strategy, age, subset="changed"):
        rows = results[(results["predictors"] == strategy) & (results["k"] == age)
                       & (results["target"] == f"cover ({subset})") & (results["metric"] == "rmse")]
        return rows["value"].mean()

    assert set(results["k"]) == {0, 1, 2}
    # a map made with embeddings after the fire sees it; one made before does not
    assert rmse("update", 1) < 0.5 * rmse("update", 2)
    assert rmse("persistence", 2, "stable") == pytest.approx(0.0)
    assert rmse("trajectory", 0) < 0.5 * rmse("persistence", 2)
    with pytest.raises(DataError):
        trajectory_test(tables[:2], YEARS, folds=3)


def test_add_trajectory_joins_on_the_new_cell(tmp_path) -> None:
    table = _pair(0)
    yearly = table[["new_cell_id", *year_columns(2017)]].rename(columns={"new_cell_id": "cell_id"})
    landscape = Landscape(name="l0", label="test", bbox=(-8.0, 41.0, -7.95, 41.045), year=2019)
    landscape.directory(tmp_path).mkdir(parents=True)
    yearly.iloc[:100].to_parquet(landscape.directory(tmp_path) / YEARLY_TABLE, index=False)
    paired = table.drop(columns=[c for y in YEARS for c in year_columns(y)])
    joined = add_trajectory([paired], {"l0": landscape}, tmp_path)
    assert len(joined) == 1 and len(joined[0]) == 100
    with pytest.raises(DataError):
        add_trajectory([paired.assign(landscape="l0")], {"l0": landscape}, tmp_path / "none")


def test_landscape_grids_place_cells() -> None:
    data = pd.DataFrame({"landscape": "a", "row": [5, 5, 6], "col": [2, 3, 3],
                         "cover": [0.1, 0.2, 0.3], "height": 1.0, "shrub": 0.0, "stype": [0, 1, 2],
                         "ae_00": [1.0, 2.0, 3.0]})
    grid = landscape_grids(data, ["ae_00"])["a"]
    assert grid["x"].shape == (1, 2, 2)
    assert grid["mask"].sum() == 3 and not grid["mask"][1, 0]
    assert grid["s"][1, 0] == -1 and grid["x"][0, 1, 1] == 3.0


def test_temporal_strategies_run() -> None:
    pytest.importorskip("torch")
    from structure_from_embeddings.experiments.trajectory import temporal_strategies

    tables = [_pair(seed, n=200) for seed in range(6)]
    extra = temporal_strategies(YEARS, epochs=2, batch=256)
    results = trajectory_test(tables, YEARS, kind="ridge", folds=3, targets=("cover",), extra=extra)
    assert {"transformer", "mlp on the trajectory", "mlp on the flight years"} <= set(results["predictors"])
    assert results[results["metric"] == "rmse"]["value"].notna().all()


def test_trajectory_folds_deal_clusters_and_alone_are_the_landscape_folds() -> None:
    # issue #89: the folds deal whole clusters of nearby landscapes; each landscape alone gives today's folds
    from structure_from_embeddings.base.errors import ConfigError

    tables = [_pair(seed) for seed in range(6)]
    names = [str(t["landscape"].iloc[0]) for t in tables]
    plain = trajectory_test(tables, YEARS, kind="ridge", folds=3, targets=("cover",))
    alone = trajectory_test(tables, YEARS, kind="ridge", folds=3, targets=("cover",),
                            clusters={name: i for i, name in enumerate(names)})
    pd.testing.assert_frame_equal(plain, alone)
    paired = trajectory_test(tables, YEARS, kind="ridge", folds=3, targets=("cover",),
                             clusters={name: i // 2 for i, name in enumerate(names)})
    assert not paired["value"].equals(plain["value"])  # three clusters of two: other folds, other scores
    with pytest.raises(ConfigError, match="6 landscapes form 2 cluster"):
        trajectory_test(tables, YEARS, kind="ridge", folds=3, clusters={name: i % 2 for i, name in enumerate(names)})


def test_run_trajectory_writes_the_results_and_records_the_clusters(tmp_path, monkeypatch) -> None:
    # review of #61: the driver of `sfe evaluate trajectory` had no test
    from structure_from_embeddings.base.runs import Run
    from structure_from_embeddings.experiments import trajectory

    tables = [_pair(seed) for seed in range(6)]
    monkeypatch.setattr(trajectory, "load_pairs", lambda registry, data_root, suffix: tables)
    monkeypatch.setattr(trajectory, "add_trajectory", lambda pairs, registry, data_root: pairs)
    registry = {f"l{i}": Landscape(f"l{i}", "", 2019, (-2.0 + 0.2 * i, 42.0, -1.95 + 0.2 * i, 42.05))
                for i in range(6)}  # 12 km apart: six clusters
    lines: list[str] = []
    results = trajectory.run_trajectory(registry, tmp_path, "_2017", Run(tmp_path), years=YEARS, kind="ridge",
                                        folds=3, neural=False, log=lines.append)
    assert results.attrs["clusters"] == {"cluster_km": 5.0, "clusters": [[f"l{i}"] for i in range(6)]}
    written = pd.read_csv(tmp_path / "results.csv")
    assert len(written) == len(results) and set(written["test"]) == set(registry)
    assert lines[0].startswith("6 paired landscape(s) with yearly embeddings")
