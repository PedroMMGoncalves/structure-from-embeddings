import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.lidar.fuelstrata import (
    FIRST_COLUMNS,
    STRATA_COLUMNS,
    count_strata,
    prometheus_types,
    strata_counts,
)


def _cell(veg: list[int], first: int = 100, canopy: int = 0, max_height: float = 0.0) -> dict:
    return {**dict(zip(STRATA_COLUMNS, veg, strict=True)), "first": first, "first_canopy": canopy,
            "max_height": max_height, "ground": 0, **dict(zip(FIRST_COLUMNS, veg, strict=True))}


@pytest.mark.parametrize(
    ("veg", "canopy", "max_height", "expected"),
    [
        ([0, 0, 0, 0, 0], 0, 0.0, 1),          # no return: grass (or bare)
        ([70, 10, 10, 10, 0], 0, 1.0, 1),      # mostly below 0.3 m: grass
        ([10, 40, 20, 0, 0], 0, 0.6, 2),       # open, mode 0.3-0.6 m: low shrubs
        ([10, 5, 50, 5, 0], 0, 1.9, 3),        # open, mode 0.6-2 m: medium shrubs
        ([10, 5, 10, 30, 40], 30, 6.0, 4),     # cover 30%, mode above 4 m, next 2-4 m: high shrubs
        ([30, 2, 2, 2, 60], 70, 20.0, 5),      # closed, next mode 0-0.3 m: no understory
        ([10, 30, 5, 2, 60], 70, 20.0, 6),     # closed, next mode 0.3-0.6 m: understory
        ([10, 5, 30, 2, 60], 70, 20.0, 6),     # closed, shrubs 0.6-2 m under crowns above 12 m
        ([10, 5, 30, 2, 60], 70, 10.0, 7),     # same under crowns of 10 m: vertical continuity
        ([5, 2, 20, 30, 60], 70, 20.0, 7),     # closed, 2-4 m then 0.6-2 m: vertical continuity
        ([20, 2, 5, 30, 60], 70, 20.0, 5),     # closed, 2-4 m then 0-0.3 m
        ([0, 0, 0, 0, 50], 60, 20.0, 5),       # canopy with nothing under it
    ],
)
def test_prometheus_rules(veg: list[int], canopy: int, max_height: float, expected: int) -> None:
    table = pd.DataFrame([_cell(veg, canopy=canopy, max_height=max_height)])
    assert prometheus_types(table)[0] == expected


def test_count_strata_bins_vegetation_and_first_returns() -> None:
    dtm = np.zeros((40, 40))  # 2 m pixels: a 2 x 2 grid of 40 m cells
    x = np.array([5.0, 5.0, 5.0, 5.0, 45.0, 45.0])
    y = np.array([75.0, 75.0, 75.0, 75.0, 35.0, 35.0])
    z = np.array([0.0, 0.4, 1.0, 9.0, 0.1, 3.0])
    classification = np.array([2, 3, 4, 5, 2, 4])
    first = np.array([True, False, True, True, True, False])
    out = count_strata(x, y, z, classification, first, dtm, left=0.0, top=80.0, pixel_m=2.0, n_rows=2, n_cols=2)
    assert out["returns"][0].tolist() == [1, 1, 1, 0, 1]  # top-left cell; the ground return is in 0-0.3 m
    assert out["returns"][3].tolist() == [1, 0, 0, 1, 0]  # bottom-right cell
    assert out["first"][0] == 3 and out["first_canopy"][0] == 1
    assert out["max_height"][0] == 9.0 and out["max_height"][3] == 3.0
    assert np.isneginf(out["max_height"][1])


def test_ground_returns_count_in_the_lowest_stratum_whatever_their_height() -> None:
    dtm = np.zeros((20, 20))
    out = count_strata(np.array([5.0, 6.0]), np.array([35.0, 35.0]), np.array([0.5, 0.5]), np.array([2, 3]),
                       np.array([True, True]), dtm, left=0.0, top=40.0, pixel_m=2.0, n_rows=1, n_cols=1)
    assert out["returns"][0].tolist() == [1, 1, 0, 0, 0]
    assert out["max_height"][0] == 0.5  # from the vegetation return only


def test_the_three_readings_of_the_strata() -> None:
    cell = _cell([50, 10, 30, 5, 5])
    cell.update({"ground": 45, **dict(zip(FIRST_COLUMNS, [20, 5, 60, 10, 5], strict=True))})
    table = pd.DataFrame([cell])
    assert strata_counts(table, "all")[0].tolist() == [50, 10, 30, 5, 5]
    assert strata_counts(table, "vegetation")[0].tolist() == [5, 10, 30, 5, 5]
    assert strata_counts(table, "first")[0].tolist() == [20, 5, 60, 10, 5]
    # open (no canopy): the most populated stratum below 4 m decides
    assert prometheus_types(table, "all")[0] == 1  # ground returns make 0-0.3 m the mode
    assert prometheus_types(table, "vegetation")[0] == 3
    assert prometheus_types(table, "first")[0] == 3


def test_grass_on_a_slope_stays_in_the_lowest_stratum() -> None:
    """Review G02 in the fuel strata: grass 0.15 m above a 35 degree plane, the terrain exact at the pixel
    centres. Against the pixel that holds a return it reads up to 0.85 m and falls in the shrub strata."""
    rng = np.random.default_rng(6)
    side, n = 40.0, 8000
    x, y = rng.uniform(0, side, n), rng.uniform(0, side, n)
    slope = np.tan(np.radians(35.0))
    centres = (np.arange(20) + 0.5) * 2.0
    dtm = np.tile(100.0 + slope * centres, (20, 1))
    out = count_strata(x, y, 100.15 + slope * x, np.full(n, 3), np.ones(n, bool), dtm, left=0.0, top=side,
                       pixel_m=2.0, n_rows=1, n_cols=1)
    assert out["returns"].tolist() == [[n, 0, 0, 0, 0]]
    assert out["max_height"][0] == pytest.approx(0.15, abs=1e-6)


def test_the_ground_heights_give_the_median_ground_offset() -> None:
    """The histogram of ground-return heights (1 cm bins, -1 to +1 m) and its median, interpolated in its bin."""
    from structure_from_embeddings.lidar.fuelstrata import GROUND_HEIGHT_BINS, ground_height_median

    z = np.array([100.30, 100.31, 100.32, 100.40, 102.0, 100.33])  # one ground return beyond +1 m
    out = count_strata(np.full(6, 5.0), np.full(6, 35.0), z, np.r_[np.full(5, 2), 3], np.ones(6, bool),
                       np.full((20, 20), 100.0), left=0.0, top=40.0, pixel_m=2.0, n_rows=1, n_cols=1)
    assert out["ground_heights"].shape == (GROUND_HEIGHT_BINS,) == (200,)
    assert out["ground_heights"].sum() == 5 and out["ground_heights"][-1] == 1  # the vegetation return is left out
    assert ground_height_median(out["ground_heights"]) == pytest.approx(0.315, abs=0.005)
    assert np.isnan(ground_height_median(np.zeros(GROUND_HEIGHT_BINS)))
