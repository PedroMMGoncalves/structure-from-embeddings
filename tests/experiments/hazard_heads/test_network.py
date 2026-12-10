"""The parts of the network head that run without a fit: the cells of a variant and the standardisation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.experiments.hazard_heads import network
from structure_from_embeddings.experiments.hazard_heads.base import HeadBase, holdout_landscapes

from .synthetic import RESERVE, make_work


def test_a_confirmation_trains_once_without_its_held_out_landscapes(tmp_path: Path) -> None:
    base = HeadBase(make_work(tmp_path), "c_")
    used, folds, hat = network.training_rows(base, {"kind": "mlp", "holdout": 1}, log=lambda _: None)
    kept_out = holdout_landscapes(RESERVE, 1)
    out = base.meta["landscape"].isin(kept_out).to_numpy()
    assert folds == [-2]
    assert not used[out].any() and used[~out].all()
    assert hat is not None
    assert set(base.meta["landscape"].iloc[hat.index]) == set(kept_out)
    assert base.meta["type"].iloc[hat.index].notna().all()
    used, folds, hat = network.training_rows(base, {"kind": "mlp", "reserve": 2}, log=lambda _: None)
    assert folds == [0, 1, 2, 3, 4] and hat is None
    assert base.meta.loc[used & ~base.panel, "landscape"].nunique() == 2


def test_the_standardisation_in_pieces_equals_the_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(network, "PIECE", 300)  # several pieces of a small matrix
    rng = np.random.default_rng(0)
    values = rng.normal(5.0, 2.0, (1000, 4)).astype(np.float32)
    values[3, 1] = np.nan
    values[10, 2] = 1e6  # about 31.6 spreads out (the most one value of 1000 can be): clipped to 30 in 16 bits
    rows = np.arange(1000)

    def read(r: np.ndarray) -> np.ndarray:
        return values[r].copy()

    x, mean, std = network.standardise(torch, read, rows, half=False)
    finite = np.where(np.isfinite(values), values, 0.0).astype(np.float64)
    count = np.isfinite(values).sum(axis=0)
    expected_mean = finite.sum(axis=0) / count
    expected_std = np.sqrt((finite**2).sum(axis=0) / count - expected_mean**2)
    assert mean.numpy().ravel() == pytest.approx(expected_mean, rel=1e-6)
    assert std.numpy().ravel() == pytest.approx(expected_std, rel=1e-5)
    assert x.dtype == torch.float32 and float(x[3, 1]) == 0.0
    whole = np.nan_to_num((values - expected_mean) / expected_std, nan=0.0)
    assert x.numpy() == pytest.approx(whole, abs=1e-5)
    half, mean_h, _ = network.standardise(torch, read, rows, half=True)
    assert half.dtype == torch.float16 and float(half[10, 2]) == 30.0
    assert mean_h.numpy() == pytest.approx(mean.numpy())
    assert half.float().numpy() == pytest.approx(np.clip(whole, -30, 30), abs=2e-2)
