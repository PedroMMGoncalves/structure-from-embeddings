"""The pieces of the preparation that need no landscape: fire history, neighbourhood, boxes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.hazard_heads.prepare import (
    fire_features,
    near,
    neighbourhood,
)

BURNED = pd.DataFrame({
    "cell_id": ["a", "b", "c"],
    "burned_1975_1989": [0.0, 0.0, 0.0],  # 1982
    "burned_1990_1999": [0.6, 0.0, 0.0],  # 1995
    "burned_2000_2008": [0.0, 0.0, 0.0],  # 2004
    "burned_2010": [0.2, 0.0, 0.0],
    "burned_2015": [0.0, 0.7, 0.0],
    "burned_2021": [0.9, 0.0, 0.0],  # after the survey of 2018
})


def test_the_fire_history_before_the_survey() -> None:
    fire = fire_features(BURNED, 2018).set_index("cell_id")
    # years before the survey, a fire when half of the cell burned
    assert fire.loc["a"].tolist() == [23.0, 1.0, 0.2, 0.2]  # 1995 only; the shares of 2010 within 10 and 20 years
    assert fire.loc["b"].tolist() == [3.0, 1.0, 0.7, 0.7]
    assert fire.loc["c"].tolist() == [60.0, 0.0, 0.0, 0.0]


def test_a_fire_in_or_after_the_survey_year_never_enters_any_fire_column() -> None:
    later = pd.DataFrame({"cell_id": ["x", "y"], "burned_2018": [1.0, 0.0], "burned_2020": [0.0, 0.8]})
    fire = fire_features(later, 2018).set_index("cell_id")
    for cell in ("x", "y"):
        assert fire.loc[cell].tolist() == [60.0, 0.0, 0.0, 0.0], cell
    # the same fires a year before the survey count
    before = fire_features(later.rename(columns={"burned_2018": "burned_2017"}), 2018).set_index("cell_id")
    assert before.loc["x"].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_a_share_below_one_half_is_not_a_fire() -> None:
    shares = pd.DataFrame({"cell_id": ["low", "half"], "burned_2012": [0.49, 0.5]})
    fire = fire_features(shares, 2018).set_index("cell_id")
    assert fire.loc["low"].tolist() == [60.0, 0.0, 0.49, 0.49]  # not burned; its share is still kept
    assert fire.loc["half"].tolist() == [6.0, 1.0, 0.5, 0.5]


def test_the_neighbourhood_is_the_mean_of_the_cells_around() -> None:
    e = np.array([[1.0], [2.0], [3.0], [10.0]], dtype=np.float32)
    r, c = np.array([0, 0, 1, 3]), np.array([0, 1, 0, 3])
    ctx = neighbourhood(e, r, c)
    assert ctx.dtype == np.float32
    assert ctx[:3, 0].tolist() == pytest.approx([2.5, 2.0, 1.5])
    assert np.isnan(ctx[3, 0])  # no neighbour


def test_boxes_within_500_m_are_near() -> None:
    box = (-8.0, 40.0, -7.9, 40.1)
    assert near(box, (-7.895, 40.0, -7.8, 40.1))
    assert not near(box, (-7.89, 40.0, -7.8, 40.1))
