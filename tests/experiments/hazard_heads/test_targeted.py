"""The targeted landscapes of #104 as training cells: which enter, the joined base bt_ and the shares."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.hazard_heads.base import HeadBase
from structure_from_embeddings.experiments.hazard_heads.roots import HeadRoots
from structure_from_embeddings.experiments.hazard_heads.targeted import (
    built_targeted,
    concat_bases,
    shares_row,
    targeted_shares,
)

from .synthetic import RESERVE, cells, make_work


def _targeted(work: Path) -> pd.DataFrame:
    """A base tg_ of two targeted landscapes, columns as b_."""
    meta, emb = cells(["t001", "t002"], 7, False)
    b = pd.read_parquet(work / "b_meta.parquet")
    meta[list(b.columns)].to_parquet(work / "tg_meta.parquet", index=False)
    np.save(work / "tg_emb.npy", emb)
    np.save(work / "tg_ctx.npy", emb[:, ::-1].copy())
    return meta


def test_bt_is_b_followed_by_the_targeted_cells(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    tg = _targeted(work)
    lines: list[str] = []
    concat_bases(work, log=lines.append)
    b, bt = pd.read_parquet(work / "b_meta.parquet"), pd.read_parquet(work / "bt_meta.parquet")
    assert len(bt) == len(b) + len(tg) and list(bt["landscape"].iloc[len(b):].unique()) == ["t001", "t002"]
    for key in ("emb", "ctx"):
        joined = np.load(work / f"bt_{key}.npy")
        assert np.array_equal(joined, np.vstack([np.load(work / f"b_{key}.npy"), np.load(work / f"tg_{key}.npy")]))
    assert "bt_traj: b_traj.npy missing, not written" in lines
    base = HeadBase(work, "bt_", folders=())
    assert base.n_panel == int(b["panel"].sum()) and (base.fold[len(b):] == -1).all()  # the panel folds unchanged
    with pytest.raises(DataError, match="share landscapes"):
        concat_bases(work, second="b_")


def _sequences(work: Path, prefix: str, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    np.save(work / f"{prefix}seq.npy", rng.normal(size=(n, 9, 4)).astype(np.float16))
    np.save(work / f"{prefix}seqmask.npy", rng.random((n, 9)) > 0.3)
    np.save(work / f"{prefix}seqflight.npy", rng.integers(-1, 9, n).astype(np.int8))


def test_ct_keeps_the_type_and_shape_of_the_yearly_sequences(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    tg = _targeted(work)
    c = pd.read_parquet(work / "c_meta.parquet")
    _sequences(work, "c_", len(c), 1)
    _sequences(work, "tg_", len(tg), 2)
    concat_bases(work, "c_", "tg_", "ct_", log=lambda _: None)
    for key, dtype, shape in (("seq", np.float16, (9, 4)), ("seqmask", np.bool_, (9,)), ("seqflight", np.int8, ())):
        joined = np.load(work / f"ct_{key}.npy")
        assert joined.dtype == dtype and joined.shape == (len(c) + len(tg), *shape)
        assert np.array_equal(joined, np.concatenate([np.load(work / f"c_{key}.npy"), np.load(work / f"tg_{key}.npy")]))
    np.save(work / "tg_seqflight.npy", np.zeros(len(tg), np.int16))
    with pytest.raises(DataError, match="types int8 and int16 differ"):
        concat_bases(work, "c_", "tg_", "ct_", log=lambda _: None)


def test_targeted_landscapes_are_never_held_out_nor_in_a_reserve_subset(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    _targeted(work)
    concat_bases(work, "c_", "tg_", "ct_", log=lambda _: None)
    c, ct = HeadBase(work, "c_", folders=()), HeadBase(work, "ct_", folders=())
    assert ct.reserve_pool() == c.reserve_pool() == RESERVE  # t001 and t002 are training cells only
    from structure_from_embeddings.experiments.hazard_heads.network import training_rows

    used_c, _, hat_c = training_rows(c, {"holdout": 1}, log=lambda _: None)
    used_ct, folds, hat_ct = training_rows(ct, {"holdout": 1}, log=lambda _: None)
    assert folds == [-2] and hat_c is not None and hat_ct is not None
    assert list(hat_ct.index) == list(hat_c.index)  # the same held-out cells, at the same rows
    targeted = ct.meta["landscape"].isin(["t001", "t002"]).to_numpy()
    assert used_ct[targeted].all() and np.array_equal(used_ct[~targeted], used_c)
    used_r, _, _ = training_rows(ct, {"reserve": 2}, log=lambda _: None)
    assert not used_r[targeted].any()  # a nested subset holds random reserve landscapes only


def test_a_late_reserve_landscape_is_trained_on_but_never_in_the_fixed_order(tmp_path: Path) -> None:
    from structure_from_embeddings.experiments.hazard_heads.base import (
        first_reserve,
        holdout_landscapes,
    )
    from structure_from_embeddings.experiments.hazard_heads.network import training_rows

    work = make_work(tmp_path)
    late = RESERVE[1]
    early = [n for n in RESERVE if n != late]
    base = HeadBase(work, "c_", folders=(), late=[late])
    assert base.reserve_pool() == early  # the order is drawn from the reserve without it
    used, _, hat = training_rows(base, {"holdout": 1}, log=lambda _: None)
    is_late = base.meta["landscape"].eq(late).to_numpy()
    assert hat is not None and not base.meta.loc[hat.index, "landscape"].eq(late).any()
    assert set(base.meta.loc[hat.index, "landscape"]) == set(holdout_landscapes(early, 1))
    assert used[is_late].all()  # a full-reserve run trains on it
    nested, _, _ = training_rows(base, {"reserve": 2}, log=lambda _: None)
    assert not nested[is_late].any() and set(base.meta.loc[nested & ~base.panel, "landscape"]) == set(
        first_reserve(early, 2))


def test_the_shares_compare_the_targeted_cells_with_the_random_reserve(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    _targeted(work)
    table = targeted_shares(work, log=lambda _: None)
    assert list(table.index) == ["random reserve (c_, not panel)", "targeted (tg_)"]
    hand = pd.DataFrame({"landscape": ["a", "a", "b", "b"], "cover": [0.9, 0.9, 0.2, 0.9],
                         "height": [5.0, 5.0, 5.0, 12.0], "type": ["eucalypt", "cork_oak", None, "eucalypt"]})
    row = shares_row(hand)
    assert (row["closed and low"], row["group 4"], row["forest"]) == (0.5, 0.25, 0.75)
    assert row["group 4 per landscape"] == 0.5


def test_a_targeted_landscape_enters_with_its_tables_only(tmp_path: Path) -> None:
    registry = tmp_path / "targeted.yaml"
    registry.write_text("landscapes:\n"
                        "  t001: {label: T1, year: 2024, bbox: [-8.3, 40.5, -8.25, 40.55], pool: true}\n"
                        "  t002: {label: T2, year: 2024, bbox: [-7.8, 39.8, -7.75, 39.85], pool: true}\n"
                        "  t003: {label: T3, year: 2024, bbox: [-7.7, 39.8, -7.65, 39.85], pool: true}\n",
                        encoding="utf-8")
    data, reference = tmp_path / "data", tmp_path / "reference"
    for name in ("t001", "t002"):  # t003 is not built
        (data / name).mkdir(parents=True)
        (data / name / "table_40m.csv").write_text("cell_id\n", encoding="utf-8")
    (reference / "t001").mkdir(parents=True)
    for table in ("reference_40m.parquet", "burned_40m.csv"):
        (reference / "t001" / table).write_bytes(b"")
    roots = HeadRoots(data=(data,), reference=reference, yearly=())
    lines: list[str] = []
    assert list(built_targeted(roots, registry, log=lines.append)) == ["t001"]
    assert lines == ["built but without reference or burned table, left out: t002"]
    assert list(built_targeted(roots, registry, need_tables=False, log=lines.append)) == ["t001", "t002"]


def test_the_burned_tables_of_the_targeted_landscapes_go_to_the_reference_root(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.data import burned
    from structure_from_embeddings.experiments.hazard_heads.targeted import prepare_targeted_burned

    registry = tmp_path / "targeted.yaml"
    registry.write_text("landscapes:\n" + "".join(
        f"  {n}: {{label: {n}, year: 2024, bbox: [-8.{i}5, 40.5, -8.{i}, 40.55], pool: true}}\n"
        for i, n in enumerate(("t001", "t002", "t003"), 1)), encoding="utf-8")
    data, reference = tmp_path / "data", tmp_path / "reference"
    for name in ("t001", "t002", "t003"):
        (data / name).mkdir(parents=True)
        (data / name / "table_40m.csv").write_text("cell_id\n", encoding="utf-8")
    (reference / "t003").mkdir(parents=True)
    (reference / "t003" / "burned_40m.csv").write_text("cell_id\n", encoding="utf-8")  # built before: kept
    loaded: list[Path] = []

    def fake_build(landscape_dir: Path, layers: dict, destination: Path | None = None) -> Path:
        if landscape_dir.name == "t001":
            raise DataError("grid in EPSG:25830")
        assert destination == reference / landscape_dir.name and layers == {"2018": "polygons"}
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "burned_40m.csv").write_text("cell_id\n", encoding="utf-8")
        return destination / "burned_40m.csv"

    monkeypatch.setattr(burned, "build_burned", fake_build)
    monkeypatch.setattr(burned, "load_layers", lambda folder: loaded.append(folder) or {"2018": "polygons"})
    roots = HeadRoots(data=(data,), reference=reference, yearly=())
    lines: list[str] = []
    assert prepare_targeted_burned(roots, tmp_path / "icnf", registry, log=lines.append) == ["t001"]
    assert loaded == [tmp_path / "icnf"]  # the layers read once
    assert (reference / "t002" / "burned_40m.csv").is_file() and not (data / "t002" / "burned_40m.csv").exists()
    assert any(line.startswith("t001: failed (DataError") for line in lines)
