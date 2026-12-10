"""The baselines of the hazard heads: the join onto a base and the lanes of the table builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.experiments.hazard_heads import baselines
from structure_from_embeddings.experiments.hazard_heads.base import BASELINE_SLICES, HeadBase
from structure_from_embeddings.experiments.hazard_heads.prepare import neighbourhood
from structure_from_embeddings.experiments.hazard_heads.roots import HeadRoots
from structure_from_embeddings.experiments.hazard_heads.variants import load_catalogue

from .synthetic import PANEL, RESERVE, make_work


def _registries(tmp_path: Path) -> Path:
    """Registries of the synthetic landscapes, and a variants file that names them."""
    for name, names in (("panel", PANEL), ("reserve", RESERVE)):
        lines = ["landscapes:"] + [f"  {n}: {{label: {n}, year: 2020, bbox: [{i}.0, 40.0, {i}.1, 40.1]}}"
                                   for i, n in enumerate(names)]
        (tmp_path / f"{name}.yaml").write_text("\n".join(lines), encoding="utf-8")
    work = tmp_path / "work"
    text = (work / "variants.yaml").read_text(encoding="utf-8").replace(
        "registries: {panel: configs/landscapes.yaml, reserve: [configs/landscapes_pool.yaml]}",
        f"registries: {{panel: {(tmp_path / 'panel.yaml').as_posix()}, reserve: [{(tmp_path / 'reserve.yaml').as_posix()}]}}")
    (work / "variants.yaml").write_text(text, encoding="utf-8")
    return work / "variants.yaml"


def test_the_join_aligns_the_baselines_by_cell_and_name(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    catalogue = load_catalogue(_registries(tmp_path))
    reference, data = tmp_path / "reference", tmp_path / "data"
    data.mkdir()
    columns = baselines.baseline_columns()
    assert len(columns) == 41 and columns[-2:] == ["chm2020_mean", "chm2020_max"]
    meta = pd.read_parquet(work / "b_meta.parquet")
    rng = np.random.default_rng(0)
    for name in [*PANEL, *RESERVE[:3]]:  # the last reserve landscape has no baselines table
        cells = meta.loc[meta["landscape"] == name, "cell_id"].to_numpy()
        table = pd.DataFrame(rng.normal(size=(len(cells), 41)), columns=columns)
        table.insert(0, "cell_id", cells)
        table = table.iloc[::-1].drop(index=table.index[0])  # rows in another order, one cell missing
        table = table[["cell_id", *columns[::-1]]]  # columns in another order: taken by name
        (reference / name).mkdir(parents=True)
        table.to_csv(reference / name / "baselines_40m.csv", index=False)
    lines: list[str] = []
    path = baselines.join_baselines(work, HeadRoots(data=(data,), reference=reference, yearly=()), catalogue, "b_",
                                    log=lines.append)
    store = np.load(path)
    assert store.shape == (len(meta), 80) and store.dtype == np.float32
    assert "landscapes without baselines: 1 r3" in lines[0]
    first = pd.read_csv(reference / PANEL[0] / "baselines_40m.csv").set_index("cell_id")
    rows = np.flatnonzero(meta["landscape"] == PANEL[0])
    expected = first.reindex(meta.loc[rows, "cell_id"])[columns].to_numpy(np.float32)
    assert np.array_equal(store[rows, :41], expected, equal_nan=True)
    assert np.isnan(store[rows[0], :41]).all()  # the cell missing from its table
    part = meta.iloc[rows]
    assert np.array_equal(store[rows, 41:], neighbourhood(store[rows, :39], part["row"].to_numpy(),
                                                          part["col"].to_numpy()), equal_nan=True)
    assert np.isnan(store[meta["landscape"] == "r3"]).all()
    base = HeadBase(work, folders=())
    readers = base.columns(["s2", "chm", "s2ctx"])
    picked = np.array([rows[1], rows[2]])
    for reader, cut in zip(readers, BASELINE_SLICES.values(), strict=True):
        assert np.array_equal(reader(picked), store[picked, cut], equal_nan=True)


def test_the_builder_lanes_skip_built_tables_and_go_on_after_a_failure(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.data import baselines as data_baselines

    work = make_work(tmp_path / "work")
    catalogue = load_catalogue(_registries(tmp_path))
    data = tmp_path / "data"
    for name in RESERVE:
        (data / name).mkdir(parents=True)
        (data / name / "table_40m.csv").write_text("cell_id\n", encoding="utf-8")
    (data / RESERVE[2] / "baselines_40m.csv").write_text("cell_id\n", encoding="utf-8")  # built before
    built: list[str] = []

    def fake(landscape: object, root: Path, *, height_map_cache: Path | None = None, log: object = None) -> Path:
        name = landscape.name  # type: ignore[attr-defined]
        if name == RESERVE[0]:
            raise OSError("the catalogue did not answer")
        assert root == data and height_map_cache == tmp_path / "cache"
        built.append(name)
        return root / name / "baselines_40m.csv"

    monkeypatch.setattr(data_baselines, "build_baselines", fake)
    roots = HeadRoots(data=(data,), reference=data, yearly=())
    lines: list[str] = []
    failed = baselines.build_baseline_tables(work, roots, catalogue, lane=0, lanes=1,
                                             height_map_cache=tmp_path / "cache", log=lines.append)
    assert failed == [RESERVE[0]] and built == [RESERVE[1], RESERVE[3]]
    assert any("FAILED OSError" in line for line in lines)
    built.clear()
    order = baselines.build_order(work)
    assert order == RESERVE
    baselines.build_baseline_tables(work, roots, catalogue, lane=1, lanes=2, height_map_cache=tmp_path / "cache",
                                    log=lambda _: None)
    assert built == [RESERVE[1], RESERVE[3]]  # every second landscape from the second
    (work / baselines.STOP_FILE).write_text("", encoding="utf-8")
    built.clear()
    baselines.build_baseline_tables(work, roots, catalogue, height_map_cache=tmp_path / "cache", log=lambda _: None)
    assert built == []
