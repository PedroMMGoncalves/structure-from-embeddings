"""The tables of the battery from saved predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.hazard_heads.base import HeadBase, holdout_landscapes
from structure_from_embeddings.experiments.hazard_heads.measures import head_measures, margin
from structure_from_embeddings.experiments.hazard_heads.report import battery_table, confirm_table
from structure_from_embeddings.experiments.hazard_heads.variants import load_catalogue

from .synthetic import RESERVE, fake_hat, make_work


def test_the_battery_table_has_the_rows_of_the_variants_fitted(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    catalogue = load_catalogue(work / "variants.yaml")
    with pytest.raises(DataError, match="fit the reference"):
        battery_table(work, catalogue, log=lambda _: None)
    fake_hat(work, "reserve_hat_2.parquet", 0.0, 1)
    fake_hat(work, "hat_mlp.parquet", -1.0, 2)
    low = pd.read_parquet(work / "hat_mlp.parquet").assign(p_closed_low=0.4)[["p_closed_low"]]
    low.to_parquet(work / "hat_quick_low.parquet")
    table, read = battery_table(work, catalogue, log=lambda _: None)
    assert [p.name for p in read] == ["reserve_hat_2.parquet", "hat_quick_low.parquet", "hat_mlp.parquet"]
    assert list(table.index) == [
        "reference (embeddings, 200 trees)",
        "quick_low: closed and low when probability >= 0.5",
        "quick_low: closed and low when probability >= 0.3",
        "quick_low: closed and low when probability >= 0.2",
        "mlp",
        "reference + smoothed 3x3",
        table.index[6],
        "mlp + smoothed 3x3",
        table.index[8],
        "mean of reference and mlp",
    ]
    assert table.index[6].startswith("reference + height cut chosen in training folds (mean +")
    base = HeadBase(work)
    n = base.n_panel
    hat = pd.read_parquet(work / "hat_mlp.parquet")
    c, h = hat["cover_hat"].to_numpy(), hat["height_hat"].to_numpy()
    expected = head_measures(base.meta["type"].to_numpy(dtype=object)[:n], base.cover[:n], base.height[:n],
                             base.forest[:n], c, h, margin(c, h))
    assert table.loc["mlp"].to_dict() == pytest.approx(expected, nan_ok=True)


def test_the_confirmation_table_averages_its_runs(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    catalogue = load_catalogue(work / "variants.yaml")
    meta = pd.read_parquet(work / "c_meta.parquet")
    kept = meta["landscape"].isin(holdout_landscapes(RESERVE, 1)) & meta["type"].notna()
    index = np.flatnonzero(kept)
    pd.DataFrame({"cover_hat": meta["cover"].to_numpy()[index], "height_hat": meta["height"].to_numpy()[index]},
                 index=index).to_parquet(work / "confirm_c_quick.parquet")
    table, _read = confirm_table(work, catalogue, log=lambda _: None)
    assert list(table.index) == ["quick"]
    assert table.loc["quick", "agreement"] == 1.0  # the LiDAR values themselves
    assert table.loc["quick", "cells"] == len(index)


def test_the_comparison_averages_seeds_and_pairs_rows(tmp_path: Path) -> None:
    from structure_from_embeddings.experiments.hazard_heads.report import compare_tables

    work = make_work(tmp_path)
    text = (work / "variants.yaml").read_text(encoding="utf-8")
    text += ("compare:\n  rows:\n    one seed: [quick]\n    two seeds: [quick, quick_low]\n    network: [mlp]\n"
             "    absent: [quick_four]\n  pairs:\n    - [two seeds, one seed]\n    - [network, absent]\n")
    (work / "variants.yaml").write_text(text, encoding="utf-8")
    catalogue = load_catalogue(work / "variants.yaml")
    fake_hat(work, "hat_quick.parquet", 0.0, 1)
    fake_hat(work, "hat_quick_low.parquet", 0.0, 1)  # the same predictions: the seed mean equals each seed
    fake_hat(work, "hat_mlp.parquet", -1.0, 2)
    lines: list[str] = []
    table, pairs, read = compare_tables(work, catalogue, draws=200, log=lines.append)
    assert list(table.index) == ["one seed", "two seeds", "network"]
    assert "absent: skipped, hat_quick_four.parquet missing" in lines
    assert table.loc["one seed"].to_dict() == pytest.approx(table.loc["two seeds"].to_dict(), nan_ok=True)
    assert list(pairs.index) == ["two seeds  vs  one seed"]  # the pair with a missing row is left out
    assert pairs.loc["two seeds  vs  one seed", "agreement"] == "+0.000 [+0.000, +0.000]"
    assert [p.name for p in read][1:] == ["hat_quick.parquet", "hat_quick.parquet", "hat_quick_low.parquet",
                                          "hat_mlp.parquet"]
