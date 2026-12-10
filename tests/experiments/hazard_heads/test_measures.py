"""The measures of a hazard head on a hand-made table whose found, precision and agreement are known."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.hazard_heads.measures import (
    confirm_measures,
    crossfit_cut,
    group_table,
    head_measures,
    margin,
    smooth,
)

# type, LiDAR cover and height, predicted cover and height; groups of maritime pine: open-tall 1, closed-tall 2,
# closed-low 4, open-low 3; of the diverse forests 1, 1, 2, 3
TABLE = [
    ("maritime_pine", 0.8, 5.0, 0.8, 5.0),    # 4 -> 4
    ("maritime_pine", 0.8, 5.0, 0.8, 12.0),   # 4 -> 2 (under)
    ("maritime_pine", 0.8, 6.0, 0.3, 5.0),    # 4 -> 3 (under)
    ("maritime_pine", 0.8, 12.0, 0.7, 6.0),   # 2 -> 4 (over)
    ("maritime_pine", 0.3, 5.0, 0.3, 6.0),    # 3 -> 3
    ("maritime_pine", 0.3, 5.0, 0.9, 4.0),    # 3 -> 4 (over)
    ("maritime_pine", 0.3, 12.0, 0.3, 12.0),  # 1 -> 1
    ("maritime_pine", 0.3, 12.0, 0.2, 6.0),   # 1 -> 3 (over)
    ("diverse", 0.8, 5.0, 0.8, 5.0),          # 2 -> 2
    (None, 0.3, 5.0, 0.9, 1.0),               # not forest: never scored
]


def _columns() -> tuple[np.ndarray, ...]:
    frame = pd.DataFrame(TABLE, columns=["type", "cover", "height", "cover_hat", "height_hat"])
    return (frame["type"].to_numpy(dtype=object), *(frame[c].to_numpy(float) for c in frame.columns[1:]))


def test_hazard_measures_on_known_table() -> None:
    types, cover, height, cover_hat, height_hat = _columns()
    forest = pd.notna(types)
    row = head_measures(types, cover, height, forest, cover_hat, height_hat, margin(cover_hat, height_hat))
    expected = {
        "g4 found": 1 / 3, "g4 precision": 1 / 3, "g3 found": 1 / 2, "g3 precision": 1 / 3,
        "agreement": 4 / 9, "under": 2 / 9, "over": 3 / 9, "high found": 4 / 5, "high precision": 4 / 6,
        "height RMSE": np.sqrt(124 / 9), "height bias in g4": 2.0,
        # scores of the eight pine cells: 3, -4, -4, 2, -4, 4, -4, -6; group 4: the first three
        "g4 average precision": 19 / 42,
        "precision at 30% of g4 found": 1 / 3,  # cut -1.2: scores 4, 3, 2
        "precision at 50% of g4 found": 3 / 7,  # cut -4: seven cells, three of them group 4
    }
    assert row.keys() == expected.keys()
    for key, value in expected.items():
        assert row[key] == pytest.approx(value), key


def test_a_head_without_group_4_has_no_precision_and_shapes_replace_the_structure() -> None:
    types, cover, height, cover_hat, height_hat = _columns()
    forest = pd.notna(types)
    open_tall = np.full(len(types), "open_tall", dtype=object)
    row = head_measures(types, cover, height, forest, cover_hat, height_hat, margin(cover_hat, height_hat),
                        shapes=open_tall)
    assert row["g4 found"] == 0.0
    assert np.isnan(row["g4 precision"])
    assert row["agreement"] == pytest.approx(2 / 9)  # the two open and tall pine cells


def test_cells_without_a_score_are_not_scored() -> None:
    types, cover, height, cover_hat, height_hat = _columns()
    forest = pd.notna(types)
    score = margin(cover_hat, height_hat)
    score[1] = np.nan  # the group-4 cell predicted closed and tall
    row = head_measures(types, cover, height, forest, cover_hat, height_hat, score)
    assert row["g4 found"] == pytest.approx(1 / 2)
    assert row["agreement"] == pytest.approx(4 / 8)


def test_confirm_measures_on_the_same_table() -> None:
    types, cover, height, cover_hat, height_hat = (a[:9] for a in _columns())
    row = confirm_measures(types, cover, height, cover_hat, height_hat)
    assert (row["cells"], row["g4 cells"]) == (9, 3)
    assert isinstance(row["cells"], int)
    for key, value in {"g4 found": 1 / 3, "g4 precision": 1 / 3, "g4 AP": 19 / 42, "g3 found": 1 / 2,
                       "g3 precision": 1 / 3, "agreement": 4 / 9, "under": 2 / 9, "over": 3 / 9,
                       "height RMSE": np.sqrt(124 / 9)}.items():
        assert row[key] == pytest.approx(value), key


def test_margin_is_the_smaller_distance_into_closed_and_low() -> None:
    assert margin(np.array([0.75, 0.55, 0.2]), np.array([7.0, 2.0, 3.0])).tolist() == pytest.approx([1.0, 1.0, -6.0])


def test_smooth_takes_the_mean_of_the_cells_present_around_each_cell() -> None:
    meta = pd.DataFrame({"landscape": ["a"] * 4 + ["b"], "row": [0, 0, 1, 1, 0], "col": [0, 1, 0, 1, 0]})
    values = np.array([1.0, 2.0, 3.0, np.nan, 10.0])
    out = smooth(meta, values)
    assert out[:3] == pytest.approx([2.0, 2.0, 2.0])  # the three cells present, each the mean of all three
    assert np.isnan(out[3])  # no value of its own: stays missing
    assert out[4] == 10.0  # another landscape: its neighbours are its own


def test_the_height_cut_is_chosen_on_the_other_folds() -> None:
    types = np.array(["maritime_pine"] * 4, dtype=object)
    lidar = np.array([4, 4, 4, 4])
    forest = np.ones(4, dtype=bool)
    fold = np.array([0, 0, 1, 1])
    cover_hat = np.full(4, 0.9)
    height_hat = np.array([9.0, 9.0, 8.5, 8.5])
    shift = crossfit_cut(types, lidar, forest, fold, cover_hat, height_hat, folds=2)
    assert shift.tolist() == [1.0, 1.0, 1.5, 1.5]  # the first step that takes the other fold below 8 m


def test_group_table_on_a_known_example() -> None:
    lidar = np.array([1, 1, 2, 2, 3, 3, 4, 4, 0, 2])
    guess = np.array([1, 2, 2, 1, 3, 4, 3, 3, 2, 0])  # the last two are not scored
    table = group_table(lidar, guess)
    assert table.loc["all", "cells"] == 8
    assert table.loc["all", "right"] == pytest.approx(3 / 8)
    assert table.loc["all", "under"] == pytest.approx(3 / 8)
    assert table.loc["all", "over"] == pytest.approx(2 / 8)
    assert table.loc[4, "under"] == 1.0 and np.isnan(table.loc[4, "over"]) and np.isnan(table.loc[1, "under"])
    assert table.loc[2, "share"] == pytest.approx(0.25)
    unordered = group_table(lidar, guess, ordinal=False)
    assert np.isnan(unordered.loc["all", "under"]) and unordered.loc["all", "other"] == pytest.approx(5 / 8)
