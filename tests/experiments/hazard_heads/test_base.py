"""Folds of the panel, the fixed order of the reserve, the hold-out and the base of cells."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.landscapes import load_registry
from structure_from_embeddings.experiments.hazard_heads.base import (
    HeadBase,
    first_reserve,
    holdout_landscapes,
    panel_folds,
    reserve_order,
    save_array,
    write_frame,
)

from .synthetic import PANEL, RESERVE, make_work

ROOT = Path(__file__).resolve().parents[3]
# the folds of the 25 panel landscapes in the scratch battery (sorted names, seed 2027, k % 5)
REFERENCE_FOLDS = {
    "alvao": 0, "grandola": 1, "malcata": 2, "arga": 3, "comporta": 4, "macao": 0, "caramulo": 1, "pedrogao": 2,
    "aire": 3, "lousa": 4, "barroso": 0, "montesinho": 1, "sintra": 2, "serta": 3, "caldeirao": 4, "geres": 0,
    "odemira": 1, "leiria": 2, "arrabida": 3, "monchique": 4, "quiaios": 0, "montemor": 1, "estrela": 2,
    "mertola": 3, "saomamede": 4,
}


def _scratch_rule(names: list[str]) -> dict[str, int]:
    """The rule of the scratch battery, written out."""
    names = sorted(names)
    order = np.random.default_rng(2027).permutation(len(names))
    return {names[i]: k % 5 for k, i in enumerate(order)}


def test_fold_assignment_matches_reference() -> None:
    names = list(load_registry(ROOT / "configs" / "landscapes.yaml"))
    assert len(names) == 25
    folds = panel_folds(names)
    assert folds == _scratch_rule(names) == REFERENCE_FOLDS
    assert panel_folds(reversed(names)) == folds  # the order the names come in does not matter
    assert sorted(np.bincount(list(folds.values()))) == [5, 5, 5, 5, 5]


def test_holdout_is_the_last_of_the_fixed_order() -> None:
    pool = [f"pt_{i:03d}" for i in range(485)]
    order = [sorted(pool)[i] for i in np.random.default_rng(2027).permutation(485)]
    assert reserve_order(reversed(pool)) == order
    assert holdout_landscapes(pool, 100) == order[-100:]
    assert first_reserve(pool, 150) == order[:150]
    assert first_reserve(pool, 0) == first_reserve(pool, None) == order
    assert not set(holdout_landscapes(pool, 100)) & set(first_reserve(pool, 385))
    with pytest.raises(ConfigError):
        holdout_landscapes(pool, 0)
    with pytest.raises(ConfigError):
        holdout_landscapes(pool, 485)


def test_the_base_reads_folds_targets_and_blocks(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    base = HeadBase(work)
    assert base.n_panel == 36 * len(PANEL)
    assert base.reserve_pool() == RESERVE
    fold_of = panel_folds(PANEL)
    assert base.fold[: base.n_panel].tolist() == [fold_of[n] for n in base.meta["landscape"][: base.n_panel]]
    assert (base.fold[base.n_panel:] == -1).all()  # the reserve is always trained on
    assert not base.forest[base.n_panel:].any()
    parts = base.columns(["emb", "type", "fire", "terrain", "ctx"])
    rows = np.array([5, 1, 3])
    block = base.matrix(parts, rows)
    assert block.shape == (3, 6 + 6 + 4 + 4 + 6) and block.dtype == np.float64
    emb = np.load(work / "b_emb.npy")
    assert np.array_equal(block[:, :6], emb[[1, 3, 5]])  # rows sorted
    weights = base.weights(None)
    assert set(np.unique(weights)) <= {1.0, 8.0}
    assert (weights[base.closed_low] == 8.0).all()
    balanced = base.weights("balanced")
    totals = [balanced[base.finite & (base.klass == j)].sum() for j in range(4)]
    assert totals == pytest.approx([base.finite.sum() / 4] * 4)
    boundary = base.weights("boundary")
    assert set(np.unique(boundary)) <= {1.0, 4.0, 8.0}


def test_a_missing_base_or_block_is_a_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="prepare"):
        HeadBase(tmp_path)
    base = HeadBase(make_work(tmp_path))
    with pytest.raises(DataError, match="b_traj.npy"):
        base.columns(["traj"])


def test_files_are_written_whole_through_a_part(tmp_path: Path) -> None:
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert np.array_equal(np.load(save_array(tmp_path / "a.npy", array)), array)
    frame = pd.DataFrame({"x": [1.0, 2.0]}, index=[5, 7])
    assert pd.read_parquet(write_frame(frame, tmp_path / "f.parquet")).index.tolist() == [5, 7]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.npy", "f.parquet"]  # no part left behind


def test_one_embedding_product_trajpast_and_an_unknown_block(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    wide = np.random.default_rng(0).normal(size=(len(pd.read_parquet(work / "b_meta.parquet")), 192)).astype(np.float32)
    np.save(work / "b_emb.npy", wide)
    np.save(work / "b_trajpast.npy", wide[:, :5])
    base = HeadBase(work, folders=())
    rows = np.array([2, 7])
    ae, te, past = (reader(rows) for reader in base.columns(["ae", "te", "trajpast"]))
    assert np.array_equal(ae, wide[rows, :64]) and np.array_equal(te, wide[rows, 64:]) and past.shape == (2, 5)
    with pytest.raises(ConfigError, match="unknown predictor block 'soil'"):
        base.columns(["emb", "soil"])


def test_a_base_file_is_found_in_an_extra_folder(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    extra = tmp_path / "extra"
    extra.mkdir()
    (work / "b_ctx.npy").replace(extra / "b_ctx.npy")
    (work / "b_meta.parquet").replace(extra / "b_meta.parquet")
    with pytest.raises(DataError):
        HeadBase(work, folders=())
    base = HeadBase(work, folders=(extra,))
    assert base.file("b_ctx.npy") == extra / "b_ctx.npy" and base.file("b_emb.npy") == work / "b_emb.npy"
    assert base.columns(["ctx"])[0](np.array([0])).shape == (1, 6)
