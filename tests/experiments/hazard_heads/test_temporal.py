"""The temporal head of #103 (synthetic data only): years after the flight never reach it, the reader orders the
years relative to the flight, a missing year is masked, the sequences are prepared without later years."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.hazard_heads import temporal as T

torch = pytest.importorskip("torch")

NY, D = T.NY, T.D
N_CTX = 10


def _net():
    torch.manual_seed(0)
    net = T.make_net(N_CTX, {"d": 32, "heads": 4, "layers": 2, "ff": 64})
    return net.eval()


def _out(net, seq, mask, flight, ctx):
    x, valid = T.relative(seq, mask, flight)
    with torch.no_grad():
        return net(torch.nan_to_num(torch.from_numpy(x.astype(np.float32))), torch.from_numpy(valid), torch.from_numpy(ctx))


def _cells(n=6, seed=1):
    rng = np.random.default_rng(seed)
    flight_years = [2024, 2025, 2024, 2021, 2024, 2025][:n]
    seq = np.empty((n, NY, D), np.float32)
    mask = np.empty((n, NY), bool)
    flight = np.empty(n, int)
    for i, fy in enumerate(flight_years):
        values = rng.normal(size=(NY, D)).astype(np.float32)
        s, m, f = T.landscape_sequence(values[T.YEARS.index(fy)][None], lambda y, v=values: v[T.YEARS.index(y)][None],
                                       fy, [y for y in T.YEARS if y != fy])
        seq[i], mask[i], flight[i] = s[0], m[0], f
    return seq.astype(np.float16), mask, flight, rng.normal(size=(n, N_CTX)).astype(np.float32)


def test_years_after_flight_are_masked():
    seq, mask, flight, ctx = _cells()
    after = np.arange(NY)[None, :] > flight[:, None]
    assert after.any() and not mask[after].any()          # prepared: a year after the flight is never usable
    net = _net()
    ref = _out(net, seq, mask, flight, ctx)
    changed = seq.copy()
    changed[after] = 1000.0                                # a value placed after the flight year ...
    assert torch.equal(ref, _out(net, changed, mask, flight, ctx))
    forced = mask.copy()
    forced[after] = True                                   # ... even if a mask were wrong, the reader never takes it
    assert torch.equal(ref, _out(net, changed, forced, flight, ctx))
    past = seq.copy()                                      # control: a year before the flight does reach the head
    past[:, 0] += 3.0
    assert not torch.allclose(ref, _out(net, past, mask, flight, ctx))


def test_sequence_reader_orders_years_relative_to_flight():
    n = 3
    seq = np.repeat(np.array(T.YEARS, np.float16)[None, :, None], n, axis=0).repeat(4, axis=2)   # value = calendar year
    mask = np.ones((n, NY), bool)
    flight = np.array([7, 8, 4])                           # 2024, 2025, 2021
    x, valid = T.relative(seq, mask, flight)
    assert x[0, :, 0].tolist() == [2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 0]
    assert valid[0].tolist() == [True] * 8 + [False]
    assert x[1, :, 0].tolist() == [2025 - p for p in range(NY)] and valid[1].all()
    assert x[2, :5, 0].tolist() == [2021, 2020, 2019, 2018, 2017]
    assert valid[2].tolist() == [True] * 5 + [False] * 4 and (x[2, 5:] == 0).all()   # 2022..2025 never read
    unknown = T.relative(seq[:1], mask[:1], np.array([-1]))
    assert not unknown[1].any()                            # flight year unknown: no year usable


def test_missing_year_is_masked_not_interpolated():
    rng = np.random.default_rng(3)
    n = 4
    values = {y: rng.normal(size=(n, D)).astype(np.float32) for y in T.YEARS}
    have = [y for y in T.YEARS if y not in (2020, 2024)]   # 2020 missing (missing_2020.txt), 2024 the flight year
    seq, mask, f = T.landscape_sequence(values[2024], values.__getitem__, 2024, have)
    j = T.YEARS.index(2020)
    assert f == T.YEARS.index(2024)
    assert np.isnan(seq[:, j]).all() and not mask[:, j].any()      # not filled from 2019 and 2021
    assert mask[:, :j].all() and mask[:, j + 1: f + 1].all() and not mask[:, f + 1:].any()
    flight = np.full(n, f)
    x, valid = T.relative(seq.astype(np.float16), mask, flight)
    assert not valid[:, f - j].any() and valid[:, :f - j].all()
    net, ctx = _net(), rng.normal(size=(n, N_CTX)).astype(np.float32)
    ref = _out(net, seq.astype(np.float16), mask, flight, ctx)
    filled = seq.copy()
    filled[:, j] = (seq[:, j - 1] + seq[:, j + 1]) / 2       # an interpolated value would not change anything either
    assert torch.equal(ref, _out(net, filled.astype(np.float16), mask, flight, ctx))


def test_a_confirmation_of_the_temporal_head_scores_the_held_out_random_landscapes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.experiments.hazard_heads.base import HeadBase, holdout_landscapes
    from structure_from_embeddings.experiments.hazard_heads.targeted import concat_bases

    from . import synthetic

    monkeypatch.setattr(synthetic, "SIDE", 30)  # 900 cells a landscape: more training rows than one batch of 8192
    work = synthetic.make_work(tmp_path / "work")
    tg, emb = synthetic.cells(["t001", "t002"], 7, False)
    tg[list(pd.read_parquet(work / "c_meta.parquet").columns)].to_parquet(work / "tg_meta.parquet", index=False)
    np.save(work / "tg_emb.npy", emb)
    np.save(work / "tg_ctx.npy", emb[:, ::-1].copy())
    rng = np.random.default_rng(0)
    for prefix in ("c_", "tg_"):
        n = len(pd.read_parquet(work / f"{prefix}meta.parquet"))
        np.save(work / f"{prefix}seq.npy", rng.normal(size=(n, NY, D)).astype(np.float16))
        np.save(work / f"{prefix}seqmask.npy", np.ones((n, NY), bool))
        np.save(work / f"{prefix}seqflight.npy", np.full(n, 7, np.int8))
    concat_bases(work, "c_", "tg_", "ct_", log=lambda _: None)
    spec = {"kind": "temporal", "base": "ct_", "x": ["emb", "type", "ctx", "fire", "terrain"], "d": 16, "heads": 2,
            "layers": 1, "ff": 32, "buffer_rows": 4096, "chunk": 2048, "epochs": 1, "holdout": 1}
    lines: list[str] = []
    path = T.fit_temporal(work, "ct_quick", spec, lines.append)
    assert path == work / "confirm_ct_quick.parquet" and (work / "confirm_ct_quick.json").is_file()
    assert not (work / "hat_ct_quick.parquet").exists()
    hat = pd.read_parquet(path)
    base = HeadBase(work, "ct_", folders=())
    kept = holdout_landscapes(synthetic.RESERVE, 1)
    expected = np.flatnonzero(base.meta["landscape"].isin(kept).to_numpy() & base.meta["type"].notna().to_numpy())
    assert np.array_equal(hat.index.to_numpy(), expected) and np.isfinite(hat.to_numpy()).all()
    assert any("confirmation on 1 reserve landscapes" in line for line in lines)
    assert sum("epoch 0" in line for line in lines) == 1  # one model, no panel fold left out


def test_prepared_sequences_never_use_a_year_after_the_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.base.errors import DataError
    from structure_from_embeddings.data import embedding_product
    from structure_from_embeddings.experiments.hazard_heads.roots import HeadRoots

    from .synthetic import make_work

    work = make_work(tmp_path / "work")
    meta = pd.read_parquet(work / "b_meta.parquet")
    wide = np.random.default_rng(0).normal(size=(len(meta), D)).astype(np.float32)
    np.save(work / "b_emb.npy", wide)
    yearly = tmp_path / "yearly"
    names = list(meta["landscape"].unique())
    for i, name in enumerate(names):
        flight = 2024 if i % 2 == 0 else 2021
        (yearly / name).mkdir(parents=True)
        for year in T.YEARS:
            if year == 2019:
                (yearly / name / f"missing_{year}.txt").write_text("not served", encoding="utf-8")
            elif year != flight:
                (yearly / name / f"embeddings_10m_{year}.npz").write_bytes(b"")
    monkeypatch.setattr(embedding_product, "kept_embedding_table",
                        lambda path, rows, cols, cell_m: pd.DataFrame(np.full((len(rows), D), float(path.stem[-4:]))))
    roots = HeadRoots(data=(tmp_path,), reference=tmp_path, yearly=(yearly,))
    T.prepare_seq(work, roots, "b_", workers=1, floor_gb=0.0, log=lambda _: None)
    seq, mask, flight = (np.load(work / f"b_{k}.npy") for k in ("seq", "seqmask", "seqflight"))
    assert seq.shape == (len(meta), NY, D) and seq.dtype == np.float16
    rows = meta["landscape"].map({n: i for i, n in enumerate(names)}).to_numpy()
    expected = np.where(rows % 2 == 0, T.YEARS.index(2024), T.YEARS.index(2021))
    assert np.array_equal(flight, expected)
    after = np.arange(NY)[None, :] > flight[:, None]
    assert not mask[after].any() and not mask[:, T.YEARS.index(2019)].any()  # later and missing years unusable
    assert mask[~after & (np.arange(NY)[None, :] != T.YEARS.index(2019))].all()
    at = (np.arange(len(meta)), flight)
    assert np.array_equal(seq[at], wide.astype(np.float16))  # the flight year: the embeddings of the base
    with pytest.raises(DataError, match="nothing is overwritten"):
        T.prepare_seq(work, roots, "b_", workers=1, floor_gb=0.0, log=lambda _: None)
