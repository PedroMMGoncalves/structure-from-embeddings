"""The yearly trajectory of a cell: trend, spread and change since the earliest year."""

from __future__ import annotations

import numpy as np
import pytest

from structure_from_embeddings.experiments.hazard_heads.prepare_extra import trajectory_block


def test_the_trajectory_of_a_cell() -> None:
    years = [2017, 2018, 2019, 2020]
    cube = np.array([[[1.0, 5.0]], [[2.0, np.nan]], [[3.0, np.nan]], [[4.0, 6.0]]], dtype=np.float32)
    block = trajectory_block(cube, years, cube[-1])
    slope, spread, change = block[0, :2], block[0, 2:4], block[0, 4:]
    assert slope[0] == pytest.approx(1.0)
    assert spread[0] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0]))
    assert change[0] == pytest.approx(3.0)
    assert np.isnan(slope[1]) and np.isnan(spread[1]) and np.isnan(change[1])  # two years only


def test_years_after_the_survey_never_enter_the_trajectory_up_to_the_survey(tmp_path, monkeypatch) -> None:
    import pandas as pd

    from structure_from_embeddings.data import embedding_product
    from structure_from_embeddings.experiments.hazard_heads.prepare_extra import YEARS, prepare_traj
    from structure_from_embeddings.experiments.hazard_heads.roots import HeadRoots

    from .synthetic import make_work

    work = make_work(tmp_path / "work")
    meta = pd.read_parquet(work / "b_meta.parquet")
    emb = np.load(work / "b_emb.npy")
    flight = 2022
    yearly = tmp_path / "yearly"
    for name in meta["landscape"].unique():
        (yearly / name).mkdir(parents=True)
        for year in YEARS:
            if year != flight:
                (yearly / name / f"embeddings_10m_{year}.npz").write_bytes(b"")
    roots = HeadRoots(data=(tmp_path,), reference=tmp_path, yearly=(yearly,))
    after = {"value": 1000.0}

    def fake_grid(path, rows, cols, cell_m):
        year = int(path.stem.rsplit("_", 1)[1])
        value = after["value"] if year > flight else (year - 2017) * 0.1
        return pd.DataFrame(np.full((len(rows), emb.shape[1]), value) + rows[:, None] * 0.01)

    monkeypatch.setattr(embedding_product, "kept_embedding_table", fake_grid)
    past = np.load(prepare_traj(work, roots, "b_", log=lambda _: None, past_only=True))
    every = np.load(prepare_traj(work, roots, "b_", log=lambda _: None))
    assert past.shape == every.shape == (len(meta), 3 * emb.shape[1]) and np.isfinite(past).all()
    first = np.flatnonzero(meta["landscape"] == meta["landscape"].iloc[0])
    years = [y for y in YEARS if y <= flight]
    rows = meta["row"].to_numpy()[first]
    cube = np.stack([emb[first] if y == flight else np.full((len(first), emb.shape[1]), (y - 2017) * 0.1)
                     + rows[:, None] * 0.01 for y in years]).astype(np.float32)
    assert np.array_equal(past[first], trajectory_block(cube, years, emb[first]).astype(np.float32))  # as stored
    assert not np.allclose(every[first], past[first])  # the trajectory of every year takes 2023 to 2025 in
    after["value"] = -50.0
    (work / "b_trajpast.npy").unlink()
    assert np.array_equal(np.load(prepare_traj(work, roots, "b_", log=lambda _: None, past_only=True)), past)
