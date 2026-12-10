"""The transfer test: the regions scored are never trained on, the diagnostic base bn_ and the table by region."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.experiments.hazard_heads.base import HeadBase
from structure_from_embeddings.experiments.hazard_heads.network import check_transfer
from structure_from_embeddings.experiments.hazard_heads.transfer import (
    prepare_nav,
    structure_measures,
    transfer_table,
)
from structure_from_embeddings.experiments.hazard_heads.variants import load_catalogue

from .synthetic import TRANSFER, make_transfer, make_work


def test_transfer_regions_absent_from_training(tmp_path: Path) -> None:
    work = make_transfer(make_work(tmp_path))
    prepare_nav(work, log=lambda _: None)  # bn_: b_ and the Navarra cells of t_
    catalogue = load_catalogue(work / "variants.yaml")
    other = HeadBase(work, "t_", folders=())
    portugal = HeadBase(work, "c_", folders=())
    check_transfer(portugal, np.ones(len(portugal.meta), bool), other, catalogue.spec("x_quick"))  # disjoint: allowed
    nav = HeadBase(work, "bn_", folders=())
    every = np.ones(len(nav.meta), bool)
    with pytest.raises(ConfigError, match=r"holds 2 landscapes of the transfer base t_ \(nav0, nav1\)"):
        check_transfer(nav, every, other, catalogue.spec("x_nav"))
    check_transfer(nav, every, other, catalogue.spec("x_nav_diagnostic"))  # marked diagnostic: allowed
    check_transfer(nav, ~nav.meta["landscape"].isin(TRANSFER["Navarra"]).to_numpy(), other, catalogue.spec("x_nav"))
    # the shipped runs: no transfer trains on a base built from the transfer regions unless diagnostic
    shipped = load_catalogue()
    for name, spec in shipped.transfer.items():
        assert spec.get("base", "b_") in ("b_", "c_") or spec.get("diagnostic"), name


def test_a_refused_transfer_never_fits(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from structure_from_embeddings.experiments.hazard_heads.network import fit_network

    work = make_transfer(make_work(tmp_path))
    prepare_nav(work, log=lambda _: None)
    catalogue = load_catalogue(work / "variants.yaml")
    with pytest.raises(ConfigError, match="mark the run diagnostic"):
        fit_network(work, "x_nav", catalogue.spec("x_nav"), log=lambda _: None)
    assert not (work / "transfer_x_nav.parquet").exists()


def test_the_diagnostic_base_adds_the_navarra_cells_to_b(tmp_path: Path) -> None:
    work = make_transfer(make_work(tmp_path))
    prepare_nav(work, log=lambda _: None)
    b, bn = pd.read_parquet(work / "b_meta.parquet"), pd.read_parquet(work / "bn_meta.parquet")
    t = pd.read_parquet(work / "t_meta.parquet")
    navarra = (t["region"] == "Navarra").to_numpy()
    assert list(bn.columns) == list(b.columns)
    assert len(bn) == len(b) + int(navarra.sum())
    added = bn.iloc[len(b):]
    assert set(added["landscape"]) == set(TRANSFER["Navarra"])
    assert not added["panel"].any() and added["type"].isna().all() and added["fire_count"].isna().all()
    for key in ("emb", "ctx", "traj"):
        joined = np.load(work / f"bn_{key}.npy")
        assert np.array_equal(joined[: len(b)], np.load(work / f"b_{key}.npy"))
        assert np.array_equal(joined[len(b):], np.load(work / f"t_{key}.npy")[navarra])
    base = HeadBase(work, "bn_", folders=())
    assert (base.fold[len(b):] == -1).all() and base.n_panel == int(b["panel"].sum())  # the panel folds are unchanged


def test_structure_measures_on_a_hand_case() -> None:
    cover = np.array([0.8, 0.8, 0.3, 0.3])
    height = np.array([5.0, 12.0, 5.0, 12.0])  # closed-low, closed-tall, open-low, open-tall
    cover_hat = np.array([0.8, 0.7, 0.3, 0.6])
    height_hat = np.array([6.0, 6.0, 5.0, 12.0])  # closed-low, closed-low, open-low, closed-tall
    row = structure_measures(cover, height, cover_hat, height_hat)
    assert row["shape agreement"] == 0.5
    assert row["closed-low share"] == 0.25
    assert (row["closed-low found"], row["closed-low precision"]) == (1.0, 0.5)
    assert row["height bias"] == pytest.approx((1.0 - 6.0) / 4)


def test_the_transfer_table_reports_by_region_and_labels_diagnostic_runs(tmp_path: Path) -> None:
    work = make_transfer(make_work(tmp_path))
    catalogue = load_catalogue(work / "variants.yaml")
    t = pd.read_parquet(work / "t_meta.parquet")
    exact = pd.DataFrame({"cover_hat": t["cover"], "height_hat": t["height"]})
    exact.to_parquet(work / "transfer_x_quick.parquet")
    exact.to_parquet(work / "transfer_x_nav_diagnostic.parquet")
    table, read = transfer_table(work, catalogue, log=lambda _: None)
    assert ("x_quick", "Navarra") in table.index and ("x_quick", "all") in table.index
    assert table.loc[("x_quick", "all"), "shape agreement"] == 1.0
    assert table.loc[("x_quick", "Spain"), "landscapes"] == 1
    assert ("x_nav_diagnostic (diagnostic: trained on transfer landscapes)", "Navarra") in table.index
    assert [p.name for p in read] == ["t_meta.parquet", "transfer_x_quick.parquet", "transfer_x_nav_diagnostic.parquet"]
