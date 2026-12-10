import numpy as np
import pandas as pd

from structure_from_embeddings.experiments import attribution as attribution_module
from structure_from_embeddings.experiments.attribution import (
    MIN_BLOCK_CELLS,
    block_table,
    correlations,
    covariate_groups,
    partition,
)


def _cells(seed: int = 0, landscapes: int = 10, n: int = 10000) -> pd.DataFrame:
    """Height error grows with aridity; nothing else matters."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(landscapes):
        aridity = rng.uniform(0.3, 2.0)
        x, y = 10_000.0 * i + rng.uniform(0, 5000, n), rng.uniform(0, 5000, n)  # 10 km apart
        height = rng.uniform(0, 20, n)
        frame = pd.DataFrame({
            "landscape": f"l{i}", "region": "r", "x_center": x, "y_center": y,
            "height": height, "cover": rng.uniform(0, 1, n), "stype": rng.integers(0, 6, n),
            "clim_aridity_index": aridity + rng.normal(0, 0.01, n),
            "soil_clay_pct": rng.uniform(5, 40, n), "ter_slope": rng.uniform(0, 30, n),
            "novelty": rng.uniform(1, 2, n),
        })
        frame["pred_height"] = height + rng.normal(0, 1, n) * 4 / aridity
        frame["pred_cover"] = frame["cover"] + rng.normal(0, 0.1, n)
        frame["pred_stype"] = frame["stype"]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def test_blocks_average_cells_per_km() -> None:
    blocks = block_table(_cells(), ["clim_aridity_index", "soil_clay_pct", "ter_slope"])
    assert len(blocks) == 10 * 25
    assert (blocks["cells"] >= 200).all()
    assert blocks["type_right"].eq(1.0).all()
    expected = blocks["err_height"] / blocks["veg_height"].clip(lower=2.0)
    assert np.allclose(blocks["rel_err_height"], expected)
    groups = covariate_groups(blocks)
    assert groups["climate"] == ["clim_aridity_index"] and "veg_height" in groups["vegetation"]


def test_partition_finds_the_group_that_matters() -> None:
    blocks = block_table(_cells(), ["clim_aridity_index", "soil_clay_pct", "ter_slope"])
    r2 = partition(blocks, responses=("err_height",)).set_index("predictors")["r2"]
    assert r2["climate alone"] > 0.5
    assert r2["soil alone"] < 0.2
    assert r2["all"] - r2["all but climate"] > 0.3
    rho = correlations(blocks, responses=("err_height",))["err_height"]
    assert rho["clim_aridity_index"] < -0.5


def test_blocks_need_two_hundred_cells() -> None:
    assert MIN_BLOCK_CELLS == 200


def test_attribution_with_zero_cap_uses_every_cell(tmp_path, monkeypatch) -> None:
    """--max-train-cells 0 reaches the run as no cap, and without a cap the common model trains on every pool cell."""
    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app
    from structure_from_embeddings.experiments import attribution

    seen: dict[str, object] = {}

    def run(registry, data_root, run, *, max_train_cells, log):
        seen["cap"] = max_train_cells
        blocks = pd.DataFrame()
        blocks.attrs["clusters"] = {"cluster_km": 5.0, "clusters": [["a"]]}  # as run_attribution returns them
        return blocks

    monkeypatch.setattr(attribution, "run_attribution", run)
    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  a: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "attribution", "--registry", str(registry), "--data-root",
                                      str(tmp_path), "--max-train-cells", "0", "--output", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert seen == {"cap": None}

    rng = np.random.default_rng(0)
    data = pd.DataFrame({"landscape": ["p1"] * 40 + ["p2"] * 30 + ["a"] * 20, "ae_00": rng.normal(size=90),
                         "cover": rng.uniform(size=90), "height": rng.uniform(0, 20, 90),
                         "shrub": rng.uniform(size=90), "stype": rng.integers(0, 3, 90)})
    data["x_center"] = data["landscape"].map({"p1": 0.0, "p2": 50_000.0, "a": 100_000.0}) + 40.0 * np.arange(90)
    data["y_center"] = 0.0  # the landscapes 50 km apart: no pool cell lies within 500 m of the panel
    trained: list[int] = []
    novelty = attribution._novelty

    def spy(train, test, seed, **kwargs):
        trained.append(len(train))
        return novelty(train, test, seed, **kwargs)

    monkeypatch.setattr(attribution, "_novelty", spy)
    cells = attribution.common_model_predictions(data, ["ae_00"], pool=["p1", "p2"], panel=["a"],
                                                 max_train_cells=None)
    assert trained == [70] and len(cells) == 20

def test_novelty_ignores_origin_columns() -> None:
    # map 7.H D3: novelty is the distance in embedding space, whatever other predictors the common model has
    from structure_from_embeddings.experiments.attribution import common_model_predictions

    rng = np.random.default_rng(1)
    names = ["p1"] * 300 + ["p2"] * 300 + ["a"] * 100
    data = pd.DataFrame({"landscape": names, "ae_00": rng.normal(size=700), "te_000": rng.normal(size=700),
                         "cover": rng.uniform(size=700), "height": rng.uniform(0, 20, 700),
                         "shrub": rng.uniform(size=700), "stype": rng.integers(0, 3, 700)})
    data["origin_density"] = np.where(data["landscape"] == "a", 9.0, 3.0) + rng.normal(0, 1, 700)
    data["origin_year"] = np.where(data["landscape"] == "p2", 2017.0, 2024.0)
    data["x_center"] = data["landscape"].map({"p1": 0.0, "p2": 50_000.0, "a": 100_000.0}) + 40.0 * np.arange(700)
    data["y_center"] = 0.0
    options = {"pool": ["p1", "p2"], "panel": ["a"], "max_train_cells": None}
    with_origin = common_model_predictions(data, ["ae_00", "te_000", "origin_density", "origin_year"], **options)
    embeddings = common_model_predictions(data, ["ae_00", "te_000"], **options)
    np.testing.assert_allclose(with_origin["novelty"].to_numpy(), embeddings["novelty"].to_numpy())


def test_blocks_record_the_crs_of_their_landscape() -> None:
    # review R6: blocks.csv carries each block's CRS, which the figure's refit of the folds needs
    cells = _cells(landscapes=2)
    cells["crs"] = cells["landscape"].map({"l0": "EPSG:3763", "l1": "EPSG:25829"})
    blocks = block_table(cells, ["clim_aridity_index"])
    assert blocks.groupby("landscape")["crs"].unique().map(list).to_dict() == {"l0": ["EPSG:3763"],
                                                                              "l1": ["EPSG:25829"]}
    assert "crs" not in block_table(cells.drop(columns="crs"), ["clim_aridity_index"])


def test_attribution_folds_deal_whole_clusters_of_nearby_landscapes(monkeypatch) -> None:
    # issue #89: ten landscapes in five clusters of two, five folds: a cluster's blocks are held out together
    import sklearn.ensemble

    seen: list[list[str]] = []

    class Recorder:
        def __init__(self, **_kwargs) -> None:
            pass

        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.zeros(len(x))

    blocks = block_table(_cells(landscapes=10), ["clim_aridity_index", "soil_clay_pct", "ter_slope"])
    clusters = {f"l{i}": i // 2 for i in range(10)}
    real = attribution_module.cluster_folds

    def spy(names, folds, seed, groups=None):
        fold_of = real(names, folds, seed, groups)
        seen.append([sorted(n for n in names if fold_of[n] == f) for f in range(folds)])
        return fold_of

    monkeypatch.setattr(sklearn.ensemble, "HistGradientBoostingRegressor", Recorder)
    monkeypatch.setattr(attribution_module, "cluster_folds", spy)
    partition(blocks, responses=("err_height",), clusters=clusters)
    assert sorted(seen[0]) == sorted([f"l{2 * c}", f"l{2 * c + 1}"] for c in range(5))


def test_the_attribution_run_and_its_manifest_record_the_clusters(tmp_path, monkeypatch) -> None:
    # review R2-10c: the clusters the folds deal went into blocks.csv only; the manifest records them too
    import json

    from typer.testing import CliRunner

    from structure_from_embeddings.base.runs import open_run
    from structure_from_embeddings.cli import app
    from structure_from_embeddings.data.covariates import COVARIATE_TABLE
    from structure_from_embeddings.data.landscapes import Landscape
    from structure_from_embeddings.experiments import attribution
    from structure_from_embeddings.methods.validation import (
        CLUSTER_GAP_KM,
        cluster_record,
        landscape_clusters,
    )

    # l0-l1, l2-l3 and l4-l5 about 2 km apart, the pairs about 14 km from each other; one pool landscape
    panel = [Landscape(name=f"l{i}", label=f"l{i}", year=2024,
                       bbox=(-8.0 + 0.2 * (i // 2) + 0.03 * (i % 2), 40.0, -7.99 + 0.2 * (i // 2) + 0.03 * (i % 2),
                             40.01)) for i in range(6)]
    pool_list = [Landscape(name="p", label="p", year=2024, bbox=(-7.0, 41.0, -6.99, 41.01), pool=True)]
    cells = _cells(landscapes=6, n=3000)
    cells["cell_id"] = cells.groupby("landscape").cumcount()
    cells["shrub"], cells["pred_shrub"] = 0.1, 0.1
    for ls in panel:
        mine = cells[cells["landscape"] == ls.name]
        ls.directory(tmp_path).mkdir(parents=True)
        mine[["cell_id", "clim_aridity_index"]].to_parquet(ls.directory(tmp_path) / COVARIATE_TABLE, index=False)
    predicted = cells.drop(columns=["clim_aridity_index", "region"])

    def chosen(_registry, _names, _root, *, built, pool=None, tables=()):
        return panel if pool is False else pool_list if pool else [*panel, *pool_list]

    monkeypatch.setattr(attribution, "choose", chosen)
    monkeypatch.setattr(attribution, "load_landscapes", lambda *args, **kwargs: pd.DataFrame({"ae_00": [0.0]}))
    monkeypatch.setattr(attribution, "origin_features", lambda data, by_name: (data, []))
    monkeypatch.setattr(attribution, "common_model_predictions", lambda *args, **kwargs: predicted.copy())
    monkeypatch.setattr(attribution, "partition", lambda blocks, **kwargs: pd.DataFrame(
        {"predictors": ["all"], "response": ["err_height"], "r2": [0.5]}))
    monkeypatch.setattr(attribution, "correlations", lambda blocks, **kwargs: pd.DataFrame({"err_height": [0.0]}))
    expected = cluster_record(landscape_clusters(panel), CLUSTER_GAP_KM)
    assert sorted(len(members) for members in expected["clusters"]) == [2, 2, 2]
    with open_run(tmp_path / "run" / "manifest.json", command="evaluate attribution", config={}) as run:
        blocks = attribution.run_attribution({}, tmp_path, run, max_train_cells=None, log=lambda _text: None)
    assert blocks.attrs["clusters"] == expected

    # the command puts them into its manifest's parameters
    monkeypatch.undo()
    monkeypatch.setattr(attribution, "run_attribution", lambda *args, **kwargs: blocks)
    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  a: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8")
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["evaluate", "attribution", "--registry", str(registry), "--data-root",
                                      str(tmp_path), "--output", str(out)])
    assert result.exit_code == 0, result.output
    parameters = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["parameters"]
    assert parameters["cluster_km"] == CLUSTER_GAP_KM and parameters["clusters"] == expected["clusters"]

