"""The landscape-block bootstrap on a tiny table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.hazard_heads.intervals import (
    KEYS,
    NAMES,
    bootstrap_table,
    landscape_counts,
    pair_table,
    ratios,
)


def _counts(rows: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=list(KEYS)).T.astype(float)


def test_counts_per_landscape_and_their_ratios() -> None:
    landscape = np.array(["a", "a", "a", "b", "b"])
    types = np.array(["maritime_pine"] * 5, dtype=object)
    cover = np.array([0.8, 0.8, 0.3, 0.8, 0.3])
    height = np.array([5.0, 5.0, 5.0, 5.0, 12.0])  # groups 4, 4, 3, 4, 1
    cover_hat = np.array([0.8, 0.3, 0.3, 0.8, 0.3])
    height_hat = np.array([5.0, 5.0, 5.0, 6.0, np.nan])  # groups 4, 3, 3, 4; the last has no height
    counts = landscape_counts(landscape, types, cover, height, cover_hat, height_hat)
    assert counts.loc["a"].tolist() == [2, 1, 1, 1, 1, 2, 3, 2, 0]
    assert counts.loc["b"].tolist() == [1, 1, 1, 0, 0, 0, 1, 1, 1]
    point = ratios(counts.sum(axis=0).to_numpy())
    assert point.tolist() == pytest.approx([2 / 3, 2 / 2, 1 / 1, 1 / 2, 3 / 4, np.sqrt(1 / 4)])


def test_bootstrap_of_a_tiny_table() -> None:
    a = _counts({"x": [4, 2, 2, 2, 1, 2, 10, 6, 10], "y": [2, 2, 3, 2, 2, 2, 10, 8, 40], "z": [4, 1, 1, 4, 2, 2, 10, 5, 20]})
    b = _counts({"x": [4, 3, 3, 2, 1, 2, 10, 7, 10], "y": [2, 2, 2, 2, 2, 2, 10, 9, 40], "z": [4, 2, 2, 4, 3, 3, 10, 6, 20],
                 "w": [1, 1, 1, 1, 1, 1, 1, 1, 1]})  # w is not in a: left out
    t = bootstrap_table({"a": a, "b": b}, against="a", draws=500, seed=2027)
    assert t["landscapes"].tolist() == [3, 3]
    assert t.loc["a", "g4 found"].startswith(f"{5 / 10:.3f} [")
    assert t.loc["b", "g4 found"].startswith(f"{7 / 10:.3f} [")
    assert t.loc["b", "g4 found - a"].startswith(f"{7 / 10 - 5 / 10:+.3f} [")
    assert pd.isna(t.loc["a", "g4 found - a"])  # no difference of the row with itself
    for name in NAMES:
        value, interval = t.loc["b", name].split(" [")
        lo, hi = (float(v) for v in interval.rstrip("]").split(", "))
        assert lo <= float(value) <= hi, name
    # the same draws: the table repeats; a row identical to the reference differs by exactly zero
    assert t.equals(bootstrap_table({"a": a, "b": b}, against="a", draws=500, seed=2027))
    same = bootstrap_table({"a": a, "copy": a.copy()}, against="a", draws=200)
    assert same.loc["copy", "agreement - a"] == "+0.000 [+0.000, +0.000]"


def test_pairs_are_first_minus_second_on_the_same_draws() -> None:
    a = _counts({"x": [4, 2, 2, 2, 1, 2, 10, 6, 10], "y": [2, 2, 3, 2, 2, 2, 10, 8, 40], "z": [4, 1, 1, 4, 2, 2, 10, 5, 20]})
    b = _counts({"x": [4, 3, 3, 2, 1, 2, 10, 7, 10], "y": [2, 2, 2, 2, 2, 2, 10, 9, 40], "z": [4, 2, 2, 4, 3, 3, 10, 6, 20]})
    pairs = pair_table({"a": a, "b": b}, [("b", "a"), ("b", "absent")], draws=300)
    assert list(pairs.index) == ["b  vs  a"]  # a pair with a row that is not there is left out
    assert list(pairs.columns) == ["landscapes", *NAMES]
    full = bootstrap_table({"a": a, "b": b}, against="a", draws=300)
    assert pairs.loc["b  vs  a", "g4 found"] == full.loc["b", "g4 found - a"]
    assert pair_table({"a": a}, [], draws=100).empty


def test_landscapes_that_do_not_vary_give_an_interval_of_no_width() -> None:
    line = [2, 1, 1, 2, 1, 2, 10, 5, 10]
    a = _counts({name: line for name in ("p", "q", "r", "s")})
    t = bootstrap_table({"a": a}, against="a", draws=100)
    assert t.loc["a", "agreement"] == "0.500 [0.500, 0.500]"


def test_rows_that_share_no_landscape_are_refused() -> None:
    a = _counts({"x": [1] * 9})
    b = _counts({"y": [1] * 9})
    with pytest.raises(DataError, match="no landscape"):
        bootstrap_table({"a": a, "b": b}, against="a")
