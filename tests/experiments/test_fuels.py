import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.fuels import attach_fuels, fuel_test


def _data(n_landscapes: int = 3, cells: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n_landscapes):
        x = rng.normal(0, 1, (cells, 3))
        frame = pd.DataFrame(x, columns=["ae_00", "ae_01", "te_00"])
        frame["landscape"] = f"l{i}"
        frame["cell_id"] = [f"l{i}:r{j}:c0" for j in range(cells)]
        frame["x_center"], frame["y_center"] = 50_000.0 * i, 40.0 * np.arange(cells)  # 50 km apart
        frame["fuel_type"] = np.where(x[:, 0] > 0, 3, 5)
        frame["stype"] = (x[:, 0] > 0).astype(int)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def test_fuel_test_scores_embeddings_and_baselines() -> None:
    results = fuel_test(_data(), ["ae_00", "ae_01", "te_00"], ("trees",))
    exact = results[(results["target"] == "fuel type") & (results["metric"] == "exact")]
    by = exact.groupby("predictors")["value"].mean()
    assert set(by.index) == {"embeddings", "via structure types", "majority"}
    assert by["embeddings"] > 0.9 and by["via structure types"] > 0.9 and by["majority"] < 0.7
    recall = results[results["metric"] == "recall"]["target"]
    assert (recall.str.startswith("FT") | recall.str.contains(" group: ")).all()


def test_fuel_test_scores_groups_and_counts_the_confusion() -> None:
    confusion: list[pd.DataFrame] = []
    results = fuel_test(_data(), ["ae_00", "ae_01", "te_00"], ("trees",), confusion=confusion)
    exact = results[results["metric"] == "exact"].groupby(["target", "predictors"])["value"].mean()
    # types 3 and 5 fall in different groups: the groups score as the types do
    assert exact[("fuel group", "embeddings")] == pytest.approx(exact[("fuel type", "embeddings")])
    assert "cover group: shrubs" in set(results["target"])
    table = pd.concat(confusion)
    assert set(table.columns) == {"truth", "guess", "cells", "test", "predictors", "model"}
    per = table.groupby(["test", "predictors", "model"])["cells"].sum()
    assert (per == 200).all()


def test_fuel_test_skips_types_too_rare_to_learn() -> None:
    data = _data(cells=6000)  # over 10,000 training cells: the trees stop early on a stratified split
    data.loc[data.index[0], "fuel_type"] = 2  # one cell of a type, in l0, which that split cannot hold
    results = fuel_test(data, ["ae_00", "ae_01", "te_00"], ("trees",))
    assert set(results["test"]) == {"l0", "l1", "l2"}


def test_attach_fuels_needs_a_fuel_table(tmp_path) -> None:
    from structure_from_embeddings.data.landscapes import Landscape

    landscape = Landscape(name="l0", label="l0", year=2024, bbox=(-8.1, 40.0, -8.0, 40.1))
    with pytest.raises(DataError):
        attach_fuels(_data(1), [landscape], tmp_path)
    (tmp_path / "l0").mkdir()
    pd.DataFrame({"cell_id": ["l0:r1:c0", "l0:r2:c0"], "fuel_type_vegetation": [3, 5]}).to_csv(
        tmp_path / "l0" / "fuel_strata_40m.csv", index=False)
    joined = attach_fuels(_data(1).drop(columns="fuel_type"), [landscape], tmp_path)
    assert joined["fuel_type"].tolist() == [3, 5]


def test_attach_fuels_default_is_the_documented_reading_not_the_stored_alias(tmp_path) -> None:
    """The tables on disk store ``fuel_type`` as the first reading; the default is the vegetation reading."""
    from structure_from_embeddings.data.landscapes import Landscape
    from structure_from_embeddings.lidar.fuelstrata import DEFAULT_READING

    landscape = Landscape(name="l0", label="l0", year=2024, bbox=(-8.1, 40.0, -8.0, 40.1))
    (tmp_path / "l0").mkdir()
    pd.DataFrame({"cell_id": ["l0:r1:c0", "l0:r2:c0"], "fuel_type": [1, 1], "fuel_type_all": [1, 1],
                  "fuel_type_vegetation": [3, 5], "fuel_type_first": [1, 1]}).to_csv(
        tmp_path / "l0" / "fuel_strata_40m.csv", index=False)
    data = _data(1).drop(columns="fuel_type")
    assert DEFAULT_READING == "vegetation"
    assert attach_fuels(data, [landscape], tmp_path)["fuel_type"].tolist() == [3, 5]
    assert attach_fuels(data, [landscape], tmp_path, "first")["fuel_type"].tolist() == [1, 1]
