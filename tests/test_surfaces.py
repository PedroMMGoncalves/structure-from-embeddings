import numpy as np
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.lidar.surfaces import accumulate, empty_surfaces, fill_gaps, finish

GRID = {"left": 0.0, "top": 8.0, "pixel_m": 2.0}


def _points(rows):
    x, y, z, cls, first = (np.array(column) for column in zip(*rows, strict=True))
    return x, y, z, cls, first.astype(bool)


def test_terrain_is_the_mean_ground_and_surface_the_highest_first_return() -> None:
    state = empty_surfaces(4, 4)
    accumulate(
        *state,
        *_points([
            (1.0, 7.0, 100.4, 2, True),   # pixel (0, 0): two ground returns, mean 100.2
            (1.5, 7.5, 100.0, 2, False),
            (1.0, 7.0, 112.0, 5, True),   # canopy first return above them
            (1.0, 7.0, 118.0, 5, False),  # higher, but not a first return
            (1.0, 7.0, 150.0, 7, True),   # noise is ignored
            (3.0, 7.0, 101.0, 2, True),   # pixel (0, 1): bare ground
        ]),
        **GRID,
    )
    terrain, surface = finish(*state)
    assert terrain[0, 0] == pytest.approx(100.2)
    assert surface[0, 0] == pytest.approx(112.0)
    assert terrain[0, 1] == pytest.approx(101.0)
    assert surface[0, 1] == pytest.approx(101.0)


def test_gaps_on_a_slope_are_filled_from_both_sides_not_the_nearest() -> None:
    # a plane rising 1 m per pixel to the east, with a three-pixel gap in the middle
    cols = np.arange(9, dtype=float)
    values = np.tile(cols, (5, 1))
    known = np.ones_like(values, bool)
    known[:, 3:6] = False
    filled = fill_gaps(values, known)
    # a plane is filled exactly; the nearest pixel would have been off by one or two metres
    np.testing.assert_allclose(filled, values, atol=1e-9)
    assert np.array_equal(filled[known], values[known])


def test_fill_gaps_reaches_large_gaps_and_keeps_known_values() -> None:
    values = np.full((80, 80), 5.0)
    known = np.zeros_like(values, bool)
    known[0, 0] = True  # a single known pixel must still fill a large grid
    filled = fill_gaps(values, known)
    assert np.allclose(filled, 5.0)


def test_terrain_gaps_are_filled_and_far_surface_is_nodata() -> None:
    state = empty_surfaces(4, 4)
    accumulate(
        *state,
        *_points([
            (1.0, 7.0, 100.0, 2, True),  # ground in pixel (0, 0)
            (3.0, 7.0, 110.0, 5, True),  # canopy only in pixel (0, 1)
        ]),
        **GRID,
    )
    terrain, surface = finish(*state)
    support = np.zeros((4, 4), bool)
    support[:2, :3] = True  # the two pixels with returns and their neighbours
    assert np.allclose(terrain[support], 100.0)  # filled from the only ground pixel
    assert np.isnan(terrain[~support]).all()  # outside the support of the data: no terrain (#84)
    assert surface[0, 1] == pytest.approx(110.0)
    assert np.isnan(surface[1, 1])  # no first return: no surface, not bare ground (#84)
    assert np.isnan(surface[3, 3])  # no return anywhere near


def test_surface_is_never_below_terrain_and_points_outside_are_ignored() -> None:
    state = empty_surfaces(2, 2)
    accumulate(
        *state,
        *_points([
            (1.0, 7.0, 100.0, 2, False),
            (1.0, 7.0, 99.0, 3, True),    # a first return below the ground mean
            (50.0, 7.0, 5.0, 2, True),    # outside the grid
            (1.0, 7.0, np.nan, 2, True),  # invalid height
        ]),
        **GRID,
    )
    terrain, surface = finish(*state)
    assert terrain[0, 0] == pytest.approx(100.0)
    assert surface[0, 0] == pytest.approx(100.0)


def test_accumulation_over_several_calls_matches_one_call() -> None:
    rng = np.random.default_rng(0)
    n = 500
    x, y = rng.uniform(0, 8, n), rng.uniform(0, 8, n)
    cls = rng.choice([2, 5], n)
    z = np.where(cls == 2, 100.0, 110.0) + rng.normal(0, 1, n)
    first = rng.random(n) > 0.3
    once = empty_surfaces(4, 4)
    accumulate(*once, x, y, z, cls, first, **GRID)
    twice = empty_surfaces(4, 4)
    accumulate(*twice, x[:200], y[:200], z[:200], cls[:200], first[:200], **GRID)
    accumulate(*twice, x[200:], y[200:], z[200:], cls[200:], first[200:], **GRID)
    for a, b in zip(finish(*once), finish(*twice), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)


def test_a_cloud_without_ground_is_an_error() -> None:
    state = empty_surfaces(2, 2)
    accumulate(*state, *_points([(1.0, 7.0, 110.0, 5, True)]), **GRID)
    with pytest.raises(DataError, match="no ground"):
        finish(*state)
