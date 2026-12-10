"""The tree heads on a tiny synthetic base, with torch missing: they run, and a network variant says what is missing."""

from __future__ import annotations

import importlib.abc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import MissingDependencyError
from structure_from_embeddings.experiments.hazard_heads.base import HeadBase
from structure_from_embeddings.experiments.hazard_heads.variants import load_catalogue
from structure_from_embeddings.experiments.hazard_heads.work import fit_variant

from .synthetic import make_work


class HiddenTorch(importlib.abc.MetaPathFinder):
    """An import finder for which torch is not installed."""

    def find_spec(self, name: str, path: object, target: object = None) -> None:
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"No module named {name!r}")


def hide_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import torch`` fail as if torch were not installed, until the test ends."""
    monkeypatch.setattr(sys, "meta_path", [HiddenTorch(), *sys.meta_path])
    for name in [m for m in sys.modules if m == "torch" or m.startswith("torch.")]:
        monkeypatch.delitem(sys.modules, name)


def test_tree_variants_run_without_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hide_torch(monkeypatch)
    with pytest.raises(ImportError):
        import torch  # noqa: F401
    work = make_work(tmp_path)
    catalogue = load_catalogue(work / "variants.yaml")
    base = HeadBase(work)
    held = base.forest[: base.n_panel]
    columns = {"quick": ["height_hat", "cover_hat"], "quick_context": ["height_hat", "cover_hat"],
               "quick_low": ["p_closed_low"], "quick_four": ["p_open_tall", "p_closed_tall", "p_closed_low", "p_open_low"]}
    for name, expected in columns.items():
        path = fit_variant(work, name, catalogue, log=lambda _: None)
        assert path == work / f"hat_{name}.parquet"
        hat = pd.read_parquet(path)
        assert list(hat.columns) == expected
        assert len(hat) == base.n_panel
        values = hat.to_numpy()
        assert np.isfinite(values[held]).all() and np.isnan(values[~held]).all(), name
        record = json.loads((work / f"hat_{name}.json").read_text(encoding="utf-8"))
        assert record["spec"] == catalogue.spec(name)
        assert set(record["trees"]) == {f"{k} {key}" for k in range(5) for key in catalogue.spec(name)["fits"]}
    four = pd.read_parquet(work / "hat_quick_four.parquet").to_numpy()[held]
    assert four.sum(axis=1) == pytest.approx(np.ones(int(held.sum())))
    with pytest.raises(MissingDependencyError, match=r"structure-from-embeddings\[nn\]"):
        fit_variant(work, "mlp", catalogue, log=lambda _: None)


def test_the_reference_trains_on_the_panel_and_the_first_reserve_landscapes(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    catalogue = load_catalogue(work / "variants.yaml")
    lines: list[str] = []
    path = fit_variant(work, "reference", catalogue, log=lines.append)
    assert path == work / "reserve_hat_2.parquet"
    hat = pd.read_parquet(path)
    meta = pd.read_parquet(work / "meta.parquet")
    forest = meta["type"].notna().to_numpy()
    assert list(hat.columns) == ["cover_hat", "height_hat"] and len(hat) == len(meta)
    assert np.isfinite(hat.to_numpy()[forest]).all() and np.isnan(hat.to_numpy()[~forest]).all()
    assert lines[0].startswith("2 reserve landscapes, 72 cells")
    result = json.loads((work / "results_reserve_2.json").read_text(encoding="utf-8"))
    assert result["reserve landscapes"] == 2
    assert 0.0 <= result["agreement"] <= 1.0


def test_a_derived_variant_is_not_fitted(tmp_path: Path) -> None:
    work = make_work(tmp_path)
    (work / "v.yaml").write_text((work / "variants.yaml").read_text(encoding="utf-8")
                                 + "  # appended\n", encoding="utf-8")
    text = (work / "variants.yaml").read_text(encoding="utf-8").replace("  mlp: {kind: mlp}", "  mlp: {kind: mlp}\n  top: {kind: derived}")
    (work / "v.yaml").write_text(text, encoding="utf-8")
    assert fit_variant(work, "top", load_catalogue(work / "v.yaml"), log=lambda _: None) is None
