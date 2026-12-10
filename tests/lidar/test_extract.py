"""Issue #93: what a build keeps of the returns of every 10 m cell (``lidar.extract``)."""

from __future__ import annotations

import numpy as np
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.lidar.extract import (
    GROUND_HEIGHT_BINS,
    HEIGHT_BINS,
    HEIGHT_EDGES_M,
    RETURN_GROUPS,
    STORED_KINDS,
    STRATA,
    Extraction,
    PixelProducts,
    add_height_points,
    flags_of,
    group_of,
)
from structure_from_embeddings.lidar.fuelstrata import (
    CONTINUITY_MAX_HEIGHT_M,
    STRATA_EDGES_M,
    count_strata,
)
from structure_from_embeddings.lidar.layers import LAYER_EDGES_M, cell_index, count_heights


def _points(n: int = 30_000, seed: int = 8) -> dict[str, np.ndarray]:
    """Returns over 2 x 1 cells of 40 m with heights from -3 to 62 m, some on every edge, of classes 1 to 5;
    one in twenty-five of a malformed pulse (return number 0 or above the returns of its pulse, 0 returns)."""
    rng = np.random.default_rng(seed)
    edges = [*LAYER_EDGES_M, *STRATA_EDGES_M, CONTINUITY_MAX_HEIGHT_M, -2.0, 60.0, 0.0, 3.95, 0.1]
    height = np.r_[rng.uniform(-3.0, 62.0, n - len(edges)), edges]
    classification = rng.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.3, 0.2, 0.2, 0.25])
    total = rng.integers(1, 7, n)
    number = np.minimum(rng.integers(1, 7, n), total)
    malformed = rng.random(n) < 0.04
    number[malformed], total[malformed] = rng.integers(0, 16, malformed.sum()), rng.integers(0, 16, malformed.sum())
    return {"x": rng.uniform(0.0, 80.0, n), "y": rng.uniform(-40.0, 0.0, n), "height": height,
            "classification": classification, "return_number": number, "number_of_returns": total,
            "intensity": rng.integers(0, 65536, n)}


def _extract(points: dict[str, np.ndarray]) -> tuple[Extraction, np.ndarray]:
    row, col, inside = cell_index(points["x"], points["y"], left=0.0, top=0.0, n_rows=1, n_cols=2, cell_m=40.0,
                                  subcells=4)
    height = points["height"]
    good = inside & (height >= -2.0) & (height <= 60.0)
    extraction = Extraction(4, 8)
    cell = row * 8 + col
    ground = points["classification"] == 2
    add_height_points(extraction, cell[good], height[good],
                      flags_of(points["return_number"], points["number_of_returns"])[good],
                      group_of(points["classification"], ground)[good], points["intensity"][good])
    return extraction.finish(), good


def test_the_bins_hold_every_edge_the_package_uses() -> None:
    assert HEIGHT_BINS == 154 and HEIGHT_EDGES_M[0] == 0.0 and HEIGHT_EDGES_M[-1] == 60.0
    assert set(LAYER_EDGES_M) | set(STRATA_EDGES_M) | {CONTINUITY_MAX_HEIGHT_M} <= set(HEIGHT_EDGES_M)
    steps = np.diff(HEIGHT_EDGES_M)
    assert np.allclose(steps[:40], 0.1) and np.allclose(steps[40:], 0.5)


def test_the_layer_counts_are_sums_of_the_histograms_exactly() -> None:
    """The six layer counts of the tables, all and first returns, are the sums of the kept histograms: the
    other returns by the layer of their bin, the ground returns (their own group) in the lowest layer."""
    points = _points()
    extraction, _good = _extract(points)
    kept = np.isin(points["classification"], (1, 2, 3, 4, 5))
    layers = count_heights(points["x"], points["y"], points["height"], points["return_number"] == 1, left=0.0,
                           top=0.0, n_rows=1, n_cols=2, cell_m=40.0, is_ground=points["classification"] == 2,
                           subcells=4)
    assert kept.all()
    np.testing.assert_array_equal(extraction.layers("all"), layers[0])
    np.testing.assert_array_equal(extraction.layers("first"), layers[1])


def test_the_fuel_strata_are_sums_of_the_histograms() -> None:
    """``count_strata`` (classes 2 to 5, ground in the lowest stratum) from the histograms: the counts of the
    strata, of first returns by stratum, of ground and of first returns exactly; the first returns above 4 m
    exactly but for heights of exactly 4 m (above, not from); the highest vegetation return to its bin, which
    decides the 12 m rule but for heights of exactly 12 m."""
    points = _points()
    points = {k: v[points["classification"] != 1] for k, v in points.items()}
    extraction, good = _extract(points)
    strata = count_strata(points["x"], points["y"], points["height"], points["classification"],
                          points["return_number"] == 1, np.zeros((20, 40)), left=0.0, top=0.0, pixel_m=2.0,
                          n_rows=4, n_cols=8, cell_m=10.0)
    edges = np.r_[0, np.searchsorted(np.asarray(STRATA_EDGES_M), np.asarray(HEIGHT_EDGES_M), side="right")]
    vegetation = ("class_3", "class_4", "class_5")
    for kind, name in (("all", "returns"), ("first", "first_strata")):
        histogram = extraction.histogram(kind, vegetation)
        derived = np.stack([histogram[:, edges == s].sum(axis=1) for s in range(5)], axis=1)
        derived[:, 0] += extraction.histogram(kind, ("ground",)).sum(axis=1)
        np.testing.assert_array_equal(derived, strata[name])
    np.testing.assert_array_equal(extraction.histogram("all", ("ground",)).sum(axis=1), strata["ground"])
    np.testing.assert_array_equal(extraction.histogram("first", ("ground", *vegetation)).sum(axis=1), strata["first"])
    above = np.asarray(HEIGHT_EDGES_M)[np.arange(HEIGHT_BINS) - 1] >= 4.0
    above[0] = False
    first_canopy = extraction.histogram("first", ("ground", *vegetation))[:, above].sum(axis=1)
    on_edge = np.bincount((cell_index(points["x"], points["y"], left=0.0, top=0.0, n_rows=1, n_cols=2,
                                      cell_m=40.0, subcells=4)[0] * 8
                           + cell_index(points["x"], points["y"], left=0.0, top=0.0, n_rows=1, n_cols=2,
                                        cell_m=40.0, subcells=4)[1])[good & (points["height"] == 4.0)
                                                                      & (points["return_number"] == 1)],
                          minlength=32)
    np.testing.assert_array_equal(first_canopy - on_edge, strata["first_canopy"])
    histogram = extraction.histogram("all", vegetation)
    top_bin = np.where(histogram.any(axis=1), HEIGHT_BINS - 1 - np.argmax(histogram[:, ::-1] > 0, axis=1), -1)
    lower = np.r_[-2.0, HEIGHT_EDGES_M][np.maximum(top_bin, 0)]
    upper = np.r_[HEIGHT_EDGES_M, 60.0][np.maximum(top_bin, 0)]
    found = strata["max_height"]
    assert ((lower <= found) & ((found < upper) | (found == 60.0)))[top_bin >= 0].all()


def test_the_intensity_is_summed_by_stratum_and_the_counts_are_the_histograms() -> None:
    points = _points()
    extraction, good = _extract(points)
    row, col, _ = cell_index(points["x"], points["y"], left=0.0, top=0.0, n_rows=1, n_cols=2, cell_m=40.0,
                             subcells=4)
    cell = (row * 8 + col)[good]
    ground = (points["classification"] == 2)[good]
    layer = np.searchsorted(np.asarray(LAYER_EDGES_M), points["height"][good], side="right")
    stratum = np.where(ground, 0, 1 + layer)
    intensity = points["intensity"][good].astype(np.int64)
    expected = np.zeros((32, len(STRATA)), np.int64)
    np.add.at(expected, (cell, stratum), intensity)
    np.testing.assert_array_equal(extraction.intensity_sum[:, 0], expected)
    squares = np.zeros((32, len(STRATA)), np.int64)
    np.add.at(squares, (cell, stratum), intensity ** 2)
    np.testing.assert_array_equal(extraction.intensity_sq[:, 0], squares)
    assert extraction.ground_heights.sum() == ground.sum() and extraction.ground_heights.size == GROUND_HEIGHT_BINS


def test_the_extraction_is_kept_and_read_back_and_pasted_into_a_larger_grid() -> None:
    points = _points()
    extraction, _good = _extract(points)
    extraction.add_kept(np.array([0, 0, 31]), first=np.array([True, False, True]), return_number=np.array([1, 2, 1]),
                        number_of_returns=np.array([2, 2, 1]), scan=np.array([-10.5, 3.0, 7.25]),
                        source=np.array([7, 7, 9]), gps=np.array([3.0e8, 3.1e8, 2.9e8]), attributes={})
    extraction.add_dropped(np.array([0, 1, 1]), np.array([6, 6, 9]), withheld=np.array([False, True, False]),
                           overlap=np.array([True, False, False]), dropped=np.array([True, True, True]))
    again = Extraction.from_arrays(extraction.arrays())
    for kind in ("all", "first", "last", "single"):
        np.testing.assert_array_equal(again.histogram(kind), extraction.histogram(kind))
    assert again.return_number[0].tolist() == [1, 1, 0, 0, 0] and again.pulse_returns[31].tolist() == [1, 0, 0, 0, 0]
    assert again.scan_max[0] == 10.5 and again.scan_sum[31] == 7.25 and again.gps_min[0] == 3.0e8
    assert again.source_counts()[[0, 31]].tolist() == [1, 1] and again.dropped == {6: again.dropped[6], 9: again.dropped[9]}
    assert again.dropped[6][:2].tolist() == [1, 1] and again.withheld[1] == 1 and again.overlap[0] == 1
    larger = Extraction(8, 16)
    larger.paste(again, 4, 8)
    np.testing.assert_array_equal(larger.histogram("all").reshape(8, 16, -1)[4:, 8:].reshape(32, -1),
                                  extraction.histogram("all"))
    assert larger.histogram("all").reshape(8, 16, -1)[:4].sum() == 0
    assert larger.finish().source_counts().reshape(8, 16)[4, 8] == 1 and larger.gps_max.reshape(8, 16)[4, 8] == 3.1e8
    assert set(RETURN_GROUPS) == {"ground", "class_3", "class_4", "class_5", "other"}


def test_the_histograms_are_kept_as_a_partition_of_the_returns() -> None:
    """On disk the four kinds are kept as the parts they are made of (single returns, first and last of
    several, intermediate: ``STORED_KINDS``), each return counted once, so a cell of single returns keeps one
    count a bin instead of four; the kinds are read back from them exactly."""
    singles = Extraction(1, 2)
    add_height_points(singles, np.zeros(5, np.int64), np.array([0.2, 0.2, 1.0, 5.0, 5.0]), flags_of(
        np.ones(5, np.int64), np.ones(5, np.int64)), np.full(5, 1), np.zeros(5, np.int64))
    stored = singles.arrays()
    assert stored["hist_count"].tolist() == [2, 1, 2] and STORED_KINDS[0] == "single"
    extraction, _good = _extract(_points())
    again = Extraction.from_arrays(extraction.arrays())
    assert extraction.arrays()["hist_count"].sum() == extraction.histogram("all").sum()  # each return once
    for kind in ("all", "first", "last", "single"):
        np.testing.assert_array_equal(again.histogram(kind), extraction.histogram(kind))


def test_every_pair_of_return_number_and_returns_of_the_pulse_falls_in_one_part() -> None:
    """Review H1: a malformed return (number 0, or above the returns of its pulse, or a pulse of 0 returns)
    falls in exactly one of the stored parts, as a well-formed one does, for every pair from 0 to 15: first is
    return number 1, last the number of returns (of a pulse that has some), single both; the kinds read back
    are those of the return exactly."""
    for number in range(16):
        for total in range(16):
            extraction = Extraction(1, 1)
            add_height_points(extraction, np.zeros(1, np.int64), np.array([1.0]),
                              flags_of(np.array([number]), np.array([total])), np.array([4]), np.array([100]))
            stored = extraction.arrays()
            assert stored["hist_count"].tolist() == [1], (number, total)
            again = Extraction.from_arrays(stored)
            first, last = number == 1, number == total and total > 0
            for kind, expected in (("all", 1), ("first", first), ("last", last), ("single", first and last)):
                assert again.histogram(kind).sum() == extraction.histogram(kind).sum() == expected, (
                    number, total, kind)


def test_kinds_that_are_not_made_of_parts_are_refused_before_they_are_stored() -> None:
    """A single return that is not a first return would give a negative part: an error, not a count."""
    extraction = Extraction(1, 1)
    extraction.add_heights(np.zeros(1, np.int64), np.array([1.0]), first=np.array([False]), last=np.array([True]),
                           single=np.array([True]), group=np.array([4]), intensity=np.array([0]))
    with pytest.raises(DataError, match="negative"):
        extraction.arrays()


def test_the_pixels_count_returns_and_keep_the_highest_first_return_on_1_m() -> None:
    pixels = PixelProducts(2, 2)
    pixels.add(np.array([0, 0, 1]), np.array([0, 0, 1]), np.array([0, 1, 3]), np.array([0, 0, 3]),
               first=np.array([True, True, False]), ground=np.array([False, True, True]),
               intensity=np.array([100, 50, 7]), height=np.array([12.5, 0.1, 0.0]))
    assert pixels.first.tolist() == [2, 0, 0, 0] and pixels.returns.tolist() == [2, 0, 0, 1]
    assert pixels.ground.tolist() == [1, 0, 0, 1] and pixels.intensity.tolist() == [150, 0, 0, 0]
    assert pixels.height_1m.reshape(4, 4)[0, 0] == 12.5 and pixels.height_1m.reshape(4, 4)[1, 0] == 0.1
    assert np.isinf(pixels.height_1m.reshape(4, 4)[3, 3])  # no first return there


def test_the_mean_of_an_attribute_that_some_files_lack_is_recoverable() -> None:
    """Review L4: a file without an attribute adds no value to its sum; the kept returns of the cell from files
    without it are counted (``attribute_missing``), so its mean over the returns that have it is known, also
    once tiles of both kinds are put together."""
    with_nir = Extraction(1, 2, ("nir",))
    with_nir.add_kept(np.array([0, 0, 1]), first=np.array([True, False, True]), return_number=np.array([1, 2, 1]),
                      number_of_returns=np.array([2, 2, 1]), scan=None, source=None, gps=None,
                      attributes={"nir": np.array([10.0, 20.0, 40.0])})
    without = Extraction(1, 2)
    without.add_kept(np.array([0, 1, 1]), first=np.array([True, True, True]), return_number=np.array([1, 1, 1]),
                     number_of_returns=np.array([1, 1, 1]), scan=None, source=None, gps=None, attributes={})
    for order in ((without, with_nir), (with_nir, without)):
        total = Extraction(1, 2)
        for part in order:
            total.paste(part, 0, 0)
        again = Extraction.from_arrays(total.finish().arrays())
        having = again.kept - again.attribute_missing[:, :, 0]
        assert having[:, 0].tolist() == [2, 1] and having[:, 1].tolist() == [1, 1]
        assert (again.attribute_sum[:, 0, 0] / having[:, 0]).tolist() == [15.0, 40.0]


def test_week_seconds_and_adjusted_gps_time_are_kept_apart() -> None:
    """Review L4: files of week seconds and files of adjusted standard GPS time give their first and last times
    apart (a week second is not a date), and their ranges apart."""
    extraction = Extraction(1, 1)
    common = {"first": np.array([True]), "return_number": np.array([1]), "number_of_returns": np.array([1]),
              "scan": None, "source": None, "attributes": {}}
    extraction.add_kept(np.array([0]), gps=np.array([4.35e8]), **common)
    extraction.add_kept(np.array([0]), gps=np.array([123456.5]), gps_week=True, **common)
    again = Extraction.from_arrays(extraction.finish().arrays())
    assert (again.gps_min[0], again.gps_max[0]) == (4.35e8, 4.35e8)
    assert (again.gps_week_min[0], again.gps_week_max[0]) == (123456.5, 123456.5)
    assert again.seen["gps"] == [4.35e8, 4.35e8] and again.seen["gps_week"] == [123456.5, 123456.5]
