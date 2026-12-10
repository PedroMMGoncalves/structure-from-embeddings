"""The unseen-landscape test (T17): it informs and never blocks; its record reaches the card and the products."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.maps import test as unseen
from structure_from_embeddings.maps import train as training
from structure_from_embeddings.maps.limits import UNTESTED, evidence_line
from structure_from_embeddings.maps.train import TrainRequest, train_folder
from structure_from_embeddings.methods.families.base import Family
from structure_from_embeddings.methods.families.registry import FAMILIES
from structure_from_embeddings.methods.stats import block_bootstrap, regression_scores
from structure_from_embeddings.methods.validation import block_labels


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "cuda_available", lambda: False)


def _box(x: float, width: float = 0.05) -> tuple[float, float, float, float]:
    return (x, 40.0, x + width, 40.05)


def test_folds_leave_one_out_up_to_12_then_10_grouped_folds_without_neighbours() -> None:
    far = [Landscape(f"l{i:02d}", "", 2024, _box(-9.0 + i)) for i in range(12)]
    plan = unseen.folds(far)
    assert [tested for tested, _ in plan] == [[ls.name] for ls in far]
    assert all(len(train) == 11 for _, train in plan)
    many = [Landscape(f"l{i:02d}", "", 2024, _box(-9.0 + 0.5 * i, 0.1)) for i in range(25)]
    plan = unseen.folds(many)
    assert len(plan) == 10 and sorted(n for tested, _ in plan for n in tested) == [ls.name for ls in many]
    assert all(not set(tested) & set(train) for tested, train in plan)
    # a landscape 300 m from the tested one never trains its model; one 900 m away does
    near = [Landscape("a", "", 2024, _box(-8.0)), Landscape("b", "", 2024, _box(-8.0 + 0.05 + 300 / 85_000)),
            Landscape("c", "", 2024, _box(-7.9 + 900 / 85_000)), Landscape("d", "", 2024, _box(-6.0))]
    assert unseen.box_distance_m(near[0].bbox, near[1].bbox) == pytest.approx(300, rel=0.05)
    train_of = dict((tested[0], train) for tested, train in unseen.folds(near))
    assert train_of["a"] == ["c", "d"] and "a" not in train_of["b"] and "b" in train_of["c"]


def test_the_scores_and_intervals_are_those_of_the_unseen_experiment(data) -> None:
    part = data[data["landscape"] == "north"].reset_index(drop=True)
    guess = {"height": part["height"].to_numpy() + np.linspace(-1, 1, len(part)), "stype": part["stype"].to_numpy()}
    scores = unseen.landscape_scores(part, guess, n_boot=50)
    expected = regression_scores(part["height"].to_numpy(), guess["height"])
    blocks = block_labels(part[["x_center", "y_center"]].to_numpy(), 1000.0)
    low, high = block_bootstrap(lambda i: regression_scores(part["height"].to_numpy()[i], guess["height"][i])["rmse"],
                                blocks, n_boot=50)
    assert scores["height"]["rmse"] == {"value": expected["rmse"], "low": low, "high": high}
    assert scores["stype"]["exact"]["value"] == 1.0


def test_three_landscapes_give_a_test_with_ranges_and_two_give_an_untested_model(tmp_path, landscapes,
                                                                                 data_root) -> None:
    tested = train_folder(landscapes, data_root, tmp_path / "three.sfemodel",
                          TrainRequest(family="ridge"), log=lambda _: None)
    test = json.loads((tmp_path / "three.sfemodel" / "test.json").read_text(encoding="utf-8"))
    assert test == tested.test and test["landscapes"] == ["north", "centre", "south"]
    assert test["folds"] == "leave one landscape out" and test["model_sha256"] == tested.record["sha256"]
    for target in ("cover", "height", "shrub"):
        span = test["rmse"][target]
        assert span["min"] <= span["median"] <= span["max"]
    row = test["per_landscape"][0]
    assert row["trained_on"] == ["centre", "south"] and row["scores"]["height"]["r2"]["low"] is not None
    assert test["hazard"] is None  # only with forest inputs
    assert test["warnings"] == [unseen.FEW_WARNING] and unseen.FEW_WARNING in tested.warnings
    assert evidence_line(test).startswith("Unseen-landscape test: 3 landscapes; height RMSE ")
    card = json.loads((tmp_path / "three.sfemodel" / "card.json").read_text(encoding="utf-8"))
    assert card["tested"] and card["test"]["rmse"] == test["rmse"] and card["limits"][1] == evidence_line(test)
    assert "per_landscape" not in card["test"]
    untested = train_folder(landscapes[:2], data_root, tmp_path / "two.sfemodel", TrainRequest(family="ridge"),
                            log=lambda _: None)
    warning = "2 landscapes: trained but not testable; its error is unknown"
    assert untested.test is None and untested.warnings == [warning]
    assert not (tmp_path / "two.sfemodel" / "test.json").exists()
    card = json.loads((tmp_path / "two.sfemodel" / "card.json").read_text(encoding="utf-8"))
    assert not card["tested"] and card["untested_reason"] == warning and card["limits"][1] == UNTESTED
    assert warning in (tmp_path / "two.sfemodel" / "card.md").read_text(encoding="utf-8")
    assert any(warning in line for line in untested.lines)


def test_the_test_refuses_fewer_than_three_landscapes_and_all_neighbours(data, landscapes) -> None:
    kwargs = {"family": FAMILIES["ridge"], "settings": {"alpha": 1.0}, "features": embedding_columns(data), "cap": None}
    with pytest.raises(DataError, match="Fewer than 3 training landscapes: no test is possible"):
        unseen.unseen_test(data, landscapes[:2], **kwargs)
    # every landscape on the same ground: each fold is left without a training cell, and nothing is tested
    north = data[data["landscape"] == "north"]
    crowded = pd.concat([north.assign(landscape=ls.name) for ls in landscapes], ignore_index=True)
    with pytest.raises(unseen.Untestable, match="every training cell lies within 500 m of the cells it predicts"):
        unseen.unseen_test(crowded, landscapes, **kwargs)


def test_with_forest_inputs_the_test_scores_the_hazard_groups(data, landscapes, cos_gpkg) -> None:
    from structure_from_embeddings.data.forest import ready_made_for

    table = ready_made_for("cos25v1_n4_c")
    assert table is not None
    forest = unseen.ForestInputs(cos_gpkg, "cos2025v1", "cos25v1_n4_c", table)
    test = unseen.unseen_test(data, landscapes, family=FAMILIES["ridge"], settings={"alpha": 1.0},
                              features=embedding_columns(data), cap=None, forest=forest, n_boot=0)
    rows = {row["landscape"]: row for row in test["per_landscape"]}
    assert rows["north"]["hazard"]["cells"] == 60 * 40  # columns 10-49: oak and pine, eucalypt, cork oak, acacia
    assert rows["centre"]["hazard"] == {"cells": 0, "agreement": None}  # no polygon there
    hazard = test["hazard"]
    assert hazard["agreement"]["min"] == hazard["agreement"]["max"] == rows["north"]["hazard"]["agreement"]
    assert sum(entry["cells"] for entry in hazard["recall"].values()) == 60 * 40
    assert hazard["field"] == "cos25v1_n4_c" and len(hazard["table_sha256"]) == 64
    brief = unseen.evidence_block(test)
    assert brief["hazard"]["agreement"] == hazard["agreement"] and "per_landscape" not in brief


# ---------------------------------------------------------------------- the numbers of the test, with stub models

TARGETS = ["cover", "height", "shrub"]
INDEX = "landscape_index"  # an input column the tests set: which landscape a row comes from


class _Recorder:
    """An estimator that predicts by ``rule`` from its inputs and logs the landscapes it is fitted on and asked for."""

    def __init__(self, log: list[tuple[str, list[int]]], rule: Callable[[np.ndarray], np.ndarray]) -> None:
        self.log, self.rule = log, rule

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *, progress: Any, cancelled: Any) -> None:
        self.log.append(("fit", sorted({int(v) for v in X[:, -1]})))

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.log.append(("predict", sorted({int(v) for v in X[:, -1]})))
        return self.rule(X), np.zeros(len(X), dtype=int)

    def save(self, folder: Any) -> list[Any]:
        return []


def _stub(log: list[tuple[str, list[int]]], rule: Callable[[np.ndarray], np.ndarray]) -> Family:
    return Family(id="stub", label="stub", device="cpu", settings=(), saved_as="nothing",
                  maker=lambda settings, device, seed, threads: _Recorder(log, rule),
                  loader=lambda folder, device: _Recorder(log, rule))


def _forest_test(data: pd.DataFrame, landscapes: list[Landscape], cos_gpkg: Any,
                 rule: Callable[[np.ndarray], np.ndarray]) -> tuple[dict[str, Any], dict[str, str]]:
    from structure_from_embeddings.data.forest import read_table, ready_made_for
    from structure_from_embeddings.methods.hazard import GROUPS

    table = ready_made_for("cos25v1_n4_c")
    assert table is not None
    indexed = data.assign(**{INDEX: data["landscape"].map({ls.name: i for i, ls in enumerate(landscapes)})})
    forest = unseen.ForestInputs(cos_gpkg, "cos2025v1", "cos25v1_n4_c", table)
    test = unseen.unseen_test(indexed, landscapes, family=_stub([], rule), settings={}, features=[*TARGETS, INDEX],
                              cap=None, forest=forest, n_boot=0)
    return test, dict(read_table(table, allowed=GROUPS).types)


def _forest_types(part: pd.DataFrame, types: dict[str, str]) -> np.ndarray:
    """The forest type of each cell of ``north`` from the bands of tests/maps/conftest.py (column 10: the oak tie)."""
    codes = {1: "5.1.2.1", 2: "5.1.1.6", 3: "5.1.1.1", 4: "5.1.1.7"}
    kinds = ["5.1.1.3" if col == 10 else codes.get(col // 10) for col in part["col"]]
    return np.array(["" if code is None else types.get(code, "") for code in kinds], dtype=object)


def test_a_model_that_predicts_the_lidar_structure_agrees_on_every_forest_cell(data, landscapes, cos_gpkg) -> None:
    test, _types = _forest_test(data, landscapes, cos_gpkg, lambda X: X[:, :3])
    rows = {row["landscape"]: row for row in test["per_landscape"]}
    assert rows["north"]["hazard"] == {"cells": 60 * 40, "agreement": 1.0}
    assert test["hazard"]["agreement"] == {"min": 1.0, "median": 1.0, "max": 1.0}
    recall = test["hazard"]["recall"]
    assert sum(entry["cells"] for entry in recall.values()) == 60 * 40
    assert all(entry["recall"] == 1.0 for entry in recall.values() if entry["cells"])


def test_a_constant_model_scores_the_share_of_its_one_structure(data, landscapes, cos_gpkg) -> None:
    """Agreement and recall computed again here, with methods.hazard on the same cells."""
    from structure_from_embeddings.methods.hazard import GROUP_LABELS, hazard_group

    cover, height = 0.7, 12.0  # closed and tall on every cell
    test, types = _forest_test(data, landscapes, cos_gpkg,
                               lambda X: np.column_stack([np.full(len(X), cover), np.full(len(X), height),
                                                          np.zeros(len(X))]))
    part = data[data["landscape"] == "north"].reset_index(drop=True)
    kinds = _forest_types(part, types)
    forest = kinds != ""
    lidar = hazard_group(kinds, part["cover"].to_numpy(float), part["height"].to_numpy(float))
    guess = hazard_group(kinds, np.full(len(part), cover), np.full(len(part), height))
    expected = float((lidar[forest] == guess[forest]).mean())
    assert 0.0 < expected < 1.0  # some forest cells have another LiDAR group: the test can tell
    rows = {row["landscape"]: row for row in test["per_landscape"]}
    assert rows["north"]["hazard"] == {"cells": int(forest.sum()), "agreement": pytest.approx(expected)}
    for group in GROUP_LABELS:
        mine = forest & (lidar == group)
        hits = int((guess[mine] == group).sum())
        assert test["hazard"]["recall"][str(group)] == {"cells": int(mine.sum()),
                                                        "recall": hits / int(mine.sum()) if mine.any() else None}


def test_no_fold_is_fitted_on_the_landscape_it_tests_or_on_its_neighbours(data, landscapes) -> None:
    """The core promise of the test (5.7, T17): a recording model shows which landscapes each fold saw."""
    near = Landscape("near", "", 2024, (-8.0 + 300 / 85_000, 40.0, -7.95, 40.1))  # 300 m east of centre
    every = [*landscapes, near]
    assert unseen.box_distance_m(landscapes[1].bbox, near.bbox) < unseen.BUFFER_M
    rows = pd.concat([data, data[data["landscape"] == "centre"].assign(landscape="near")], ignore_index=True)
    index = {ls.name: i for i, ls in enumerate(every)}
    rows[INDEX] = rows["landscape"].map(index)
    log: list[tuple[str, list[int]]] = []
    test = unseen.unseen_test(rows, every, family=_stub(log, lambda X: X[:, :3]), settings={},
                              features=[*TARGETS, INDEX], cap=None, n_boot=0)
    fits = [found for kind, found in log if kind == "fit"]
    asked = [found for kind, found in log if kind == "predict"]
    assert len(fits) == len(asked) == len(test["per_landscape"]) == 4
    for row, fitted, predicted in zip(test["per_landscape"], fits, asked, strict=True):
        assert fitted == sorted(index[name] for name in row["trained_on"]), row["landscape"]
        assert index[row["landscape"]] not in fitted and predicted == [index[row["landscape"]]]
    by_name = {row["landscape"]: row for row in test["per_landscape"]}
    # near is a copy of centre's cells: all of them lie within 500 m of the other's, so neither trains the other
    assert by_name["centre"]["trained_on"] == ["north", "south"] and by_name["near"]["trained_on"] == [
        "north", "south"]
    assert by_name["centre"]["cells_left_out_within_buffer"] == {"near": 3600}
    assert by_name["north"]["cells_left_out_within_buffer"] == {}


def test_a_neighbour_trains_with_its_far_cells_and_never_with_its_near_ones() -> None:
    """The cell rule of the held-out experiments (B23): a landscape next to the tested one is not dropped whole."""
    from scipy.spatial import cKDTree

    from structure_from_embeddings.data.targets import derive_targets

    from ..conftest import N_SIDE, synthetic_table

    a, b = synthetic_table("a", seed=0), synthetic_table("b", seed=1)
    b["y_center"] += N_SIDE * 40.0  # b's southern row touches a's northern row: adjacent grids, no shared cell
    c = synthetic_table("c", seed=2, offset_m=50_000.0)
    data = pd.concat([derive_targets(t) for t in (a, b, c)], ignore_index=True)
    data["stype"] = 0
    data[INDEX] = np.arange(len(data))  # the last input: which cell a row is
    boxes = {"a": (-8.1, 40.0, -8.0, 40.05), "b": (-8.1, 40.05, -8.0, 40.1), "c": (-7.5, 40.0, -7.4, 40.05)}
    landscapes = [Landscape(name, "", 2024, box) for name, box in boxes.items()]
    assert unseen.box_distance_m(boxes["a"], boxes["b"]) == 0.0  # the landscape rule would drop b whole
    log: list[tuple[str, list[int]]] = []
    test = unseen.unseen_test(data, landscapes, family=_stub(log, lambda X: X[:, :3]), settings={},
                              features=[*TARGETS, INDEX], cap=None, n_boot=0)
    xy = data[["x_center", "y_center"]].to_numpy()
    distance, _ = cKDTree(xy[(data["landscape"] == "a").to_numpy()]).query(xy, k=1)
    in_b = (data["landscape"] == "b").to_numpy()
    near, far = set(data.loc[in_b & (distance < 500.0), INDEX]), set(data.loc[in_b & (distance >= 500.0), INDEX])
    assert len(near) == 12 * N_SIDE and len(far) == (N_SIDE - 12) * N_SIDE  # 12 rows of b, 40 to 480 m from a
    fits = [set(found) for kind, found in log if kind == "fit"]
    row = test["per_landscape"][0]
    assert row["landscape"] == "a" and row["trained_on"] == ["b", "c"]
    assert far <= fits[0] and not near & fits[0]
    assert row["cells_left_out_within_buffer"] == {"b": len(near)}
    assert test["landscapes"] == ["a", "b", "c"] and test["warnings"] == [unseen.FEW_WARNING]
    assert "without their cells within 500 m" in test["design"]


def test_a_neighbour_across_a_grid_boundary_keeps_the_buffer_on_the_ground() -> None:
    """Landscapes in two CRS side by side (a national grid and a UTM zone): the rule measures on the ground."""
    pytest.importorskip("pyproj")
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    from structure_from_embeddings.data.targets import derive_targets

    from ..conftest import N_SIDE, synthetic_table

    x0, y0 = Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True).transform(-6.95, 41.0)
    a, b = synthetic_table("a", seed=0), synthetic_table("b", seed=1)
    for table in (a, b):
        table["x_center"] += x0
        table["y_center"] += y0 - 100_000.0
    b["y_center"] += N_SIDE * 40.0  # b's southern row 40 m north of a's northern row, on the ground
    ground = b[["x_center", "y_center"]].to_numpy()
    utm = Transformer.from_crs("EPSG:3763", "EPSG:25829", always_xy=True).transform(ground[:, 0], ground[:, 1])
    b["x_center"], b["y_center"] = utm  # b given in UTM 29N
    c = synthetic_table("c", seed=2, offset_m=50_000.0)
    data = pd.concat([derive_targets(t) for t in (a, b, c)], ignore_index=True)
    data["stype"] = 0
    data[INDEX] = np.arange(len(data))
    landscapes = [Landscape("a", "", 2024, (-7.0, 40.9, -6.9, 41.0)),
                  Landscape("b", "", 2024, (-7.0, 41.0, -6.9, 41.1), crs="EPSG:25829"),
                  Landscape("c", "", 2024, (-8.1, 40.0, -8.0, 40.05))]
    log: list[tuple[str, list[int]]] = []
    test = unseen.unseen_test(data, landscapes, family=_stub(log, lambda X: X[:, :3]), settings={},
                              features=[*TARGETS, INDEX], cap=None, n_boot=0)
    in_a, in_b = (data["landscape"] == "a").to_numpy(), (data["landscape"] == "b").to_numpy()
    distance, _ = cKDTree(ground[:, :]).query(
        np.column_stack([a["x_center"], a["y_center"]]), k=1)  # in TM06: a's cells against b's ground
    near_a = set(data.loc[in_a, INDEX].to_numpy()[distance < 500.0])
    fits = [set(found) for kind, found in log if kind == "fit"]
    by_name = {row["landscape"]: row for row in test["per_landscape"]}
    assert by_name["a"]["trained_on"] == ["b", "c"] and by_name["a"]["cells_left_out_within_buffer"] == {"b": 720}
    assert by_name["b"]["cells_left_out_within_buffer"] == {"a": len(near_a)} == {"a": 720}
    assert not near_a & fits[1]  # b held out: a's cells near b never train
    assert len(fits[0] & set(data.loc[in_b, INDEX])) == N_SIDE**2 - 720  # a held out: b's far cells train
