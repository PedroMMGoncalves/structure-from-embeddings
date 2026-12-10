"""Every held-out test keeps its training cells 500 m away from the held-out landscape (design B23).

Two synthetic landscapes overlap by a strip of four rows, as palma_tilos and
palma_barlovento do; a third lies 50 km away. Each test of a held-out
landscape must give what it gives on a table from which the cells of the
other landscapes within 500 m of that landscape were removed beforehand (an
independent KD-tree here).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.targets import derive_targets, fit_typology
from structure_from_embeddings.experiments import hazard
from structure_from_embeddings.experiments.attribution import partition
from structure_from_embeddings.experiments.fuels import fuel_test
from structure_from_embeddings.experiments.structure.calibration import calibration
from structure_from_embeddings.experiments.structure.classes import coarse_classes
from structure_from_embeddings.experiments.structure.curve import learning_curve
from structure_from_embeddings.experiments.structure.heldout import compare_predictors, transfer
from structure_from_embeddings.experiments.structure.reliability import reliability
from structure_from_embeddings.experiments.structure.scaling import scaling
from structure_from_embeddings.methods import models
from structure_from_embeddings.methods.confidence import ensemble

from ..conftest import N_SIDE, synthetic_table

STRIP_ROWS = 4  # rows of b on a's ground: 160 m, as the two La Palma grids


def overlapping() -> pd.DataFrame:
    """Landscapes a and b sharing a strip of cells, and c 50 km away, with three structure types."""
    a = synthetic_table("a", seed=0)
    b = synthetic_table("b", seed=1)
    b["y_center"] += (N_SIDE - STRIP_ROWS) * 40.0  # b's last rows lie on a's first rows
    c = synthetic_table("c", seed=2, offset_m=50_000.0)
    data = pd.concat([derive_targets(t) for t in (a, b, c)], ignore_index=True)
    data["stype"] = fit_typology(data, 3).assign(data)
    return data


def without_near(data: pd.DataFrame, name: str, buffer_m: float = 500.0) -> pd.DataFrame:
    """``data`` without the cells of the other landscapes that lie within ``buffer_m`` of a cell of ``name``."""
    mine = (data["landscape"] == name).to_numpy()
    xy = data[["x_center", "y_center"]].to_numpy()
    distance, _ = cKDTree(xy[mine]).query(xy, k=1)
    return data[mine | (distance >= buffer_m)].reset_index(drop=True)


@pytest.fixture(scope="module")
def near() -> pd.DataFrame:
    data = overlapping()
    # the precondition: about a quarter of b lies within 500 m of a, and nothing of c
    dropped = len(data) - len(without_near(data, "a"))
    assert 0.2 * N_SIDE**2 < dropped < 0.3 * N_SIDE**2
    assert (without_near(data, "a")["landscape"] == "c").sum() == N_SIDE**2
    return data


def _rows(frame: pd.DataFrame, test: str) -> pd.DataFrame:
    return frame[frame["test"] == test].reset_index(drop=True)


def test_transfer_drops_training_cells_near_the_test_landscapes(near) -> None:
    features = embedding_columns(near)
    _, full = transfer(near, features, ["a"], ("ridge",), n_boot=0)
    _, apart = transfer(without_near(near, "a"), features, ["a"], ("ridge",), n_boot=0)
    for target, values in full[("a", "ridge")].items():
        np.testing.assert_allclose(values, apart[("a", "ridge")][target], rtol=1e-10, atol=1e-12)


def test_the_unseen_part_of_compare_predictors_keeps_the_buffer(near) -> None:
    sets = {"both": embedding_columns(near)}
    full = compare_predictors(near, sets, kind="ridge")
    apart = compare_predictors(without_near(near, "a"), sets, kind="ridge")
    pd.testing.assert_frame_equal(_rows(full, "a"), _rows(apart, "a"), rtol=1e-10)


def test_the_learning_curve_keeps_the_buffer(near) -> None:
    features = embedding_columns(near)
    full = learning_curve(near, features, ("ridge",), subsets=2)
    apart = learning_curve(without_near(near, "a"), features, ("ridge",), subsets=2)
    pd.testing.assert_frame_equal(_rows(full, "a"), _rows(apart, "a"), rtol=1e-10)


def test_the_slower_models_of_the_curve_keep_the_buffer(near, monkeypatch) -> None:
    trained: list[int] = []
    original = models.fit_predict

    def spy(kind, train, test, features, *args, **kwargs):
        if set(test["landscape"]) == {"a"}:
            trained.append(int((train["landscape"] == "b").sum()))
        return original(kind, train, test, features, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    learning_curve(near, embedding_columns(near), ("trees",), subsets=1, max_train_cells=None)
    kept = int((without_near(near, "a")["landscape"] == "b").sum())
    assert trained and set(trained) <= {0, kept}  # b, when drawn, trains without its cells near a
    assert kept in trained


def test_reliability_keeps_the_buffer(near) -> None:
    features = embedding_columns(near)
    full = reliability(near, features, kind="ridge", members=2, max_train_cells=300)
    apart = reliability(without_near(near, "a"), features, kind="ridge", members=2, max_train_cells=300)
    pd.testing.assert_frame_equal(_rows(full, "a"), _rows(apart, "a"), rtol=1e-10)


def test_the_class_test_keeps_the_buffer(near) -> None:
    features = embedding_columns(near)
    full = coarse_classes(near, features, kind="trees", max_train_cells=300)
    apart = coarse_classes(without_near(near, "a"), features, kind="trees", max_train_cells=300)
    six = [f"{near['stype'].nunique()} types"]
    pd.testing.assert_frame_equal(_rows(full[full["target"].isin(six)], "a"),
                                  _rows(apart[apart["target"].isin(six)], "a"))


def test_the_calibration_ensembles_keep_the_buffer(near) -> None:
    features = embedding_columns(near)
    classes = sorted(int(c) for c in np.unique(near["stype"]))
    test = near[near["landscape"] == "a"].reset_index(drop=True)
    apart = without_near(near, "a")
    full = ensemble("trees", near[near["landscape"] != "a"], test, features, ("cover", "height"), classes,
                    members=2, max_train_cells=100)
    kept = ensemble("trees", apart[apart["landscape"] != "a"], test, features, ("cover", "height"), classes,
                    members=2, max_train_cells=100)
    for key in ("mean", "spread", "proba"):
        np.testing.assert_allclose(full[key], kept[key], rtol=1e-10)
    # calibration passes its buffer to the ensembles: the type scores of a come from a's ensemble alone
    by_run = [calibration(frame, features, kind="trees", members=2, max_train_cells=100) for frame in (near, apart)]
    types = [_rows(frame[frame["target"] == "stype"], "a") for frame in by_run]
    pd.testing.assert_frame_equal(types[0], types[1])


def test_the_scaling_pool_keeps_the_buffer_from_the_panel(near) -> None:
    features = embedding_columns(near)
    options = {"pool": ["b", "c"], "panel": ["a"], "steps": (1,), "repeats": 2, "kind": "ridge"}
    full = scaling(near, features, **options)
    apart = scaling(without_near(near, "a"), features, **options)
    pd.testing.assert_frame_equal(full, apart, rtol=1e-10)


def test_the_fuel_test_keeps_the_buffer(near) -> None:
    def with_fuels(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["fuel_type"] = np.select([frame["cover"] < 0.4, frame["height"] < 12.0], [1, 4], 5)
        return frame

    features = embedding_columns(near)
    full = fuel_test(with_fuels(near), features, ("ridge",))
    apart = fuel_test(with_fuels(without_near(near, "a")), features, ("ridge",))
    pd.testing.assert_frame_equal(_rows(full, "a"), _rows(apart, "a"))


def test_the_hazard_space_test_keeps_the_buffer(tmp_path, monkeypatch) -> None:
    names = ("north", "centre", "south")
    tables = {}
    for i, name in enumerate(names):
        table = synthetic_table(name, seed=i, offset_m=100_000.0 if name == "south" else 0.0)
        if name == "centre":
            table["y_center"] += (N_SIDE - STRIP_ROWS) * 40.0  # centre's last rows lie on north's first rows
        tables[name] = table
    landscapes = [Landscape(name, name, 2024, (-8.1, 40.0 + i, -8.0, 40.1 + i)) for i, name in enumerate(names)]
    for landscape in landscapes:
        table = tables[landscape.name]
        landscape.directory(tmp_path).mkdir()
        table.to_csv(landscape.table_path(tmp_path), index=False)
        pd.DataFrame({"cell_id": table["cell_id"], "cos_n4": "5.1.2.1"}).to_parquet(
            landscape.directory(tmp_path) / "reference_40m.parquet", index=False)
    closest: list[tuple[set[str], float]] = []
    original = models.fit_outputs

    def spy(train, features, kind="trees"):
        held = next(n for n in names if n not in set(train["landscape"]))
        mine = tables[held][["x_center", "y_center"]].to_numpy()
        distance, _ = cKDTree(mine).query(train[["x_center", "y_center"]].to_numpy(), k=1)
        closest.append((set(train["landscape"]), float(distance.min())))
        return original(train, features, kind)

    monkeypatch.setattr(models, "fit_outputs", spy)
    hazard.space_predictions(landscapes, tmp_path, kind="ridge", max_train_cells=None, log=lambda _t: None)
    assert [sorted(trained) for trained, _ in closest] == [["centre", "south"], ["north", "south"],
                                                            ["centre", "north"]]
    assert min(distance for _, distance in closest) >= 500.0


def _blocks(crs: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Four landscapes of 3 x 3 blocks: l1 shares its western blocks with the eastern blocks of l0."""
    rows = []
    origins = {"l0": (0, 0), "l1": (2, 0), "l2": (50, 0), "l3": (100, 0)}
    for name, (x0, y0) in origins.items():
        for bx in range(x0, x0 + 3):
            for by in range(y0, y0 + 3):
                rows.append({"landscape": name, "region": "r", "block": f"{name}:{bx}:{by}",
                             "err_height": float(bx + by), "veg_height": float(bx), "clim_t": float(by),
                             "soil_clay": 1.0, "ter_slope": 2.0, "novelty": 0.5})
    return pd.DataFrame(rows), crs


class _Recorder:
    """A stand-in regressor that records how many blocks each fit sees."""

    sizes: list[int] = []

    def __init__(self, **_kwargs) -> None:
        self.mean = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> _Recorder:
        _Recorder.sizes.append(len(y))
        self.mean = float(np.mean(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.mean)


@pytest.mark.parametrize(("crs", "sizes"), [
    # one CRS: holding out l0 drops the six blocks of l1 that share or touch its column 2, and the other
    # way round the six of l0 in columns 1 and 2
    ({}, {"l0": 18 + 3, "l1": 18 + 3, "l2": 27, "l3": 27}),
    # another CRS for l1: its blocks share coordinates with l0's, not ground
    ({"l0": "EPSG:3763", "l1": "EPSG:4083", "l2": "EPSG:3763", "l3": "EPSG:3763"},
     {"l0": 27, "l1": 27, "l2": 27, "l3": 27}),
])
def test_attribution_folds_drop_training_blocks_that_touch_a_held_out_block(monkeypatch, crs, sizes) -> None:
    import sklearn.ensemble

    blocks, crs_of = _blocks(crs)
    _Recorder.sizes = []
    monkeypatch.setattr(sklearn.ensemble, "HistGradientBoostingRegressor", _Recorder)
    partition(blocks, responses=("err_height",), folds=4, crs_of=crs_of or None)
    # four folds of one landscape each, eleven predictor sets: each fold's size repeats eleven times
    assert sorted(_Recorder.sizes) == sorted(n for n in sizes.values() for _ in range(11))


def test_attribution_folds_carry_held_out_blocks_into_the_other_crs(monkeypatch) -> None:
    # a Portuguese block and a Spanish one on the same ground near the border, in two CRS
    import sklearn.ensemble

    pytest.importorskip("pyproj")
    from pyproj import Transformer

    x_pt, y_pt = Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True).transform(-6.95, 41.0)
    x_es, y_es = Transformer.from_crs("EPSG:4326", "EPSG:25829", always_xy=True).transform(-6.95, 41.0)
    at = {"l0": [(x_pt, y_pt)], "l1": [(x_es, y_es), (x_es + 5_000.0, y_es)],
          "l2": [(x_pt - 60_000.0 + 1_000.0 * k, y_pt) for k in range(3)],
          "l3": [(x_pt - 120_000.0 + 1_000.0 * k, y_pt) for k in range(3)]}
    rows = [{"landscape": name, "region": "r", "block": f"{name}:{int(x // 1000)}:{int(y // 1000)}",
             "err_height": float(k), "veg_height": 1.0, "clim_t": 2.0, "soil_clay": 1.0, "ter_slope": 2.0,
             "novelty": 0.5} for name, points in at.items() for k, (x, y) in enumerate(points)]
    crs_of = {"l0": "EPSG:3763", "l1": "EPSG:25829", "l2": "EPSG:3763", "l3": "EPSG:3763"}
    _Recorder.sizes = []
    monkeypatch.setattr(sklearn.ensemble, "HistGradientBoostingRegressor", _Recorder)
    partition(pd.DataFrame(rows), responses=("err_height",), folds=4, crs_of=crs_of)
    # l0 held out: l1 keeps only its block 5 km away (1 + 3 + 3); l1 held out: l0's block is left out (3 + 3);
    # l2 or l3 held out: everything else trains (1 + 2 + 3)
    assert sorted(_Recorder.sizes) == sorted(n for n in (7, 6, 6, 6) for _ in range(11))


def test_the_attribution_model_keeps_its_pool_cells_away_from_the_panel(near) -> None:
    # review R7: the common model trains on the pool only; pool cells within 500 m of a panel cell never train it
    from structure_from_embeddings.experiments.attribution import common_model_predictions

    features = embedding_columns(near)
    options = {"pool": ["b", "c"], "panel": ["a"], "max_train_cells": None}
    full = common_model_predictions(near, features, **options)
    apart = common_model_predictions(without_near(near, "a"), features, **options)
    pd.testing.assert_frame_equal(full.reset_index(drop=True), apart.reset_index(drop=True))
