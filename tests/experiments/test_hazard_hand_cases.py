"""The hazard tests on hand cases: the shifted strategy, the space scores and intervals, the train/test split."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.experiments import hazard
from structure_from_embeddings.methods import models

from ..conftest import synthetic_table


def test_the_shifted_old_structure_adds_the_mean_change_of_the_other_landscapes() -> None:
    cells = pd.DataFrame({"landscape": ["a", "a", "b", "c"], "old_cover": 0.5, "new_cover": [0.6, 0.7, 0.5, 0.9],
                          "old_height": 5.0, "new_height": [6.0, 8.0, 5.0, 5.0]})
    cover, height = hazard.shifted_old_structure(cells)
    # cell-weighted, without the landscape itself: a takes (0 + 0.4) / 2, b (0.3 + 0.4) / 3, c (0.3 + 0) / 3
    assert cover == pytest.approx([0.7, 0.7, 0.5 + 0.7 / 3, 0.6])
    assert height == pytest.approx([5.0, 5.0, 5.0 + 4.0 / 3, 5.0 + 4.0 / 3])


def test_the_shifted_old_structure_leaves_out_the_cluster_of_the_landscape() -> None:
    # review R2-4: a and b form one cluster; each takes the mean change of the other clusters only (c here)
    cells = pd.DataFrame({"landscape": ["a", "a", "b", "c"], "old_cover": 0.5, "new_cover": [0.6, 0.7, 0.5, 0.9],
                          "old_height": 5.0, "new_height": [6.0, 8.0, 5.0, 5.0]})
    plain = hazard.shifted_old_structure(cells)
    alone = hazard.shifted_old_structure(cells.assign(cluster=[0, 0, 1, 2]))
    for got, expected in zip(alone, plain, strict=True):  # every landscape its own cluster: unchanged
        np.testing.assert_array_equal(got, expected)
    cover, height = hazard.shifted_old_structure(cells.assign(cluster=[0, 0, 0, 1]))
    assert cover == pytest.approx([0.9, 0.9, 0.9, 0.6])  # a and b take c's change, c the mean of their three
    assert height == pytest.approx([5.0, 5.0, 5.0, 5.0 + 4.0 / 3])


def test_the_shift_clips_cover_to_zero_and_one_and_leaves_height_unclipped() -> None:
    cells = pd.DataFrame({"landscape": ["a", "b"], "old_cover": [0.95, 0.3], "new_cover": [0.95, 0.5],
                          "old_height": [0.5, 10.0], "new_height": [0.5, 8.0]})
    cover, height = hazard.shifted_old_structure(cells)
    assert cover == pytest.approx([1.0, 0.3])  # 0.95 + 0.2 clipped
    assert height == pytest.approx([-1.5, 10.0])  # 0.5 - 2 is kept


def _space_cells() -> pd.DataFrame:
    """Maritime pine. a: 4 closed tall cells (group 2), 3 predicted right; b: 4 closed low (group 4), 1 right."""
    a = pd.DataFrame({"landscape": "a", "cover": 0.8, "height": 12.0, "pred_cover": 0.8,
                      "pred_height": [12.0, 12.0, 12.0, 5.0]})
    b = pd.DataFrame({"landscape": "b", "cover": 0.8, "height": 5.0, "pred_cover": 0.8,
                      "pred_height": [5.0, 12.0, 12.0, 12.0]})
    cells = pd.concat([a, b], ignore_index=True)
    cells["cell_id"] = [f"{name}:r{i}:c0" for i, name in enumerate(cells["landscape"])]
    cells["forest_type"] = "maritime_pine"
    return cells


def _replay(right: np.ndarray, cells: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    """The landscape bootstrap by hand: landscapes drawn with replacement, counts summed."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, len(right), len(right))
        draws.append(right[pick].sum() / cells[pick].sum())
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def test_the_space_scores_and_their_landscape_intervals() -> None:
    results = hazard.score_space(_space_cells(), reps=3, seed=5)["results"]
    main = results[(results["cover_cut"] == 0.5) & (results["height_cut"] == 8.0)].set_index(["strategy", "metric"])
    assert main.loc[("embeddings", "agreement"), "value"] == pytest.approx(0.5)  # 3 + 1 of 8, pooled
    # the land-cover strategy takes the other landscape's structure: wrong in every cell
    assert main.loc[("land cover", "agreement"), "value"] == 0.0
    interval = main.loc[("embeddings", "agreement_interval")]
    assert interval["value"] == 0.5
    assert (interval["low"], interval["high"]) == _replay(np.array([3, 1]), np.array([4, 4]), 3, 5)
    difference = main.loc[("embeddings - land cover", "agreement_difference")]
    assert difference["value"] == pytest.approx((4 - 0) / 8)
    assert (difference["low"], difference["high"]) == _replay(np.array([3, 1]), np.array([4, 4]), 3, 5)
    gain = main.loc[("embeddings - land cover", "landscape_median_gain"), "value"]
    assert gain == pytest.approx(np.median([0.75, 0.25]))
    assert main.loc[("embeddings - land cover", "landscapes_better"), "value"] == 2
    text = hazard.summary_text(results, "space")
    assert (f"  embeddings - land cover: agreement_difference 0.500 ({difference['low']:.3f} to "
            f"{difference['high']:.3f})") in text.splitlines()


FOREST = {"5.1.2.1", "5.1.1.6"}


def _workspace(root) -> list[Landscape]:
    landscapes = [Landscape(name, name, 2024, (-8.1, 40.0 + i, -8.0, 40.1 + i))
                  for i, name in enumerate(["north", "centre", "south"])]
    codes = np.array(["5.1.2.1", "5.1.1.6", "2.1.1.1", "5.1.2.1"])
    for i, landscape in enumerate(landscapes):
        table = synthetic_table(landscape.name, seed=i, offset_m=50_000.0 * i)
        landscape.directory(root).mkdir()
        table.to_csv(landscape.table_path(root), index=False)
        reference = pd.DataFrame({"cell_id": table["cell_id"], "cos_n4": codes[np.arange(len(table)) % 4]})
        reference.iloc[::5].to_parquet(landscape.directory(root) / "reference_40m.parquet", index=False)
    return landscapes


def test_space_predictions_never_train_on_the_held_out_landscape(tmp_path, monkeypatch) -> None:
    landscapes = _workspace(tmp_path)
    trained: list[dict[str, int]] = []
    original = models.fit_outputs

    def spy(data, features, kind="trees"):
        trained.append(data["landscape"].value_counts().sort_index().to_dict())
        return original(data, features, kind)

    monkeypatch.setattr(models, "fit_outputs", spy)
    cells = hazard.space_predictions(landscapes, tmp_path, kind="ridge", max_train_cells=100, log=lambda _t: None)
    # held out in turn: the other two, 100 cells each, drawn once
    assert trained == [{"centre": 100, "south": 100}, {"north": 100, "south": 100}, {"centre": 100, "north": 100}]
    assert list(cells.columns) == ["landscape", "cell_id", "cos_n4", "forest_type", "cover", "height",
                                   "pred_cover", "pred_height"]
    # every fifth cell has a reference row (inner join), three in four of them forest
    assert cells["landscape"].value_counts().to_dict() == {"north": 540, "centre": 540, "south": 540}
    assert set(cells["cos_n4"]) == FOREST and set(cells["forest_type"]) == {"maritime_pine", "eucalypt"}


def test_attach_forest_types_keeps_the_forest_cells_with_a_reference_row(tmp_path) -> None:
    landscapes = _workspace(tmp_path)
    table = pd.DataFrame({"landscape": "north", "cell_id": ["north:r0:c0", "north:r0:c1", "north:r0:c5",
                                                             "north:r0:c10"]})
    forest = hazard.attach_forest_types(table, landscapes, tmp_path)
    # c0 is pine and c5 eucalypt; c1 has no reference row; c10 is crops
    assert list(forest["cell_id"]) == ["north:r0:c0", "north:r0:c5"]
    assert list(forest["forest_type"]) == ["maritime_pine", "eucalypt"]


def test_the_time_strategies_include_the_shifted_old_structure() -> None:
    cells = pd.DataFrame({"landscape": ["a", "a", "b", "c"], "old_cover": 0.5, "new_cover": [0.6, 0.7, 0.5, 0.9],
                          "old_height": 5.0, "new_height": [6.0, 8.0, 5.0, 5.0],
                          "update cover": 0.6, "update height": 6.0})
    strategies = hazard.time_strategies(cells)
    assert set(strategies) == {"update", "shifted"}
    for got, expected in zip(strategies["shifted"], hazard.shifted_old_structure(cells), strict=True):
        assert np.array_equal(got, expected)


def test_a_space_run_from_saved_cells_writes_the_scores_it_computes(tmp_path) -> None:
    saved = tmp_path / "cells.parquet"
    _space_cells().to_parquet(saved, index=False)
    summary = hazard.run_hazard("space", [], tmp_path, tmp_path / "out", cells=saved, model="trees",
                                max_train_cells=100, predictors="embeddings", forest="diverse", reps=3,
                                arguments={}, log=lambda _text: None)
    scored = hazard.score_space(_space_cells(), reps=3)
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["confusion.csv", "landscapes.csv", "manifest.json",
                                                     "results.csv", "summary.txt"]
    for name, frame in scored.items():
        written = pd.read_csv(out / f"{name}.csv")
        pd.testing.assert_frame_equal(written, frame.reset_index(drop=True), check_dtype=False)
    assert summary == hazard.summary_text(scored["results"], "space")
    assert (out / "summary.txt").read_text(encoding="utf-8") == summary
