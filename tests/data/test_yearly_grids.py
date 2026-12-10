"""The yearly 10 m embeddings kept beside the flight year, with fake readers: missing years, failures, the stop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data import embedding_product, embeddings
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.yearly_grids import keep_yearly_embeddings
from structure_from_embeddings.geo import grid as geo_grid

ALPHA = Landscape(name="alpha", label="Alpha", year=2024, bbox=(-8.0, 40.0, -7.9, 40.1))


@pytest.fixture
def fake_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[int]]:
    root = tmp_path / "data"
    (root / "alpha").mkdir(parents=True)
    (root / "alpha" / "embeddings_10m.npz").write_bytes(b"")
    grid = np.zeros((2, 4, 5), np.float32)
    calls: dict[str, list[int]] = {"read": [], "saved": []}
    monkeypatch.setattr(embedding_product, "read_embeddings",
                        lambda path: (grid, grid, {"left": 0.0, "top": 0.0, "year": 2024}) if path.is_file() else None)
    monkeypatch.setattr(geo_grid, "embedding_grid", lambda left, top, rows, cols, pixel: (None, rows, cols, None, 1))

    def read_year(ls: Landscape, year: int, bounds: object, transform: object, height: int, width: int,
                  retries: int, log: object) -> tuple[np.ndarray, np.ndarray]:
        assert retries == 2  # the retries of the reserve's runs
        calls["read"].append(year)
        if year == 2019:
            raise DataError("no tile for 2019")
        if year == 2020:
            raise OSError("connection reset")
        return grid, grid

    def save(path: Path, ae: np.ndarray, te: np.ndarray, *, left: float, top: float, year: int) -> Path:
        calls["saved"].append(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(embeddings, "read_year", read_year)
    monkeypatch.setattr(embedding_product, "save_embeddings", save)
    return calls


def test_every_other_year_is_kept_and_a_missing_year_is_recorded(tmp_path: Path, fake_source: dict) -> None:
    out = tmp_path / "yearly"
    lines: list[str] = []
    beta = Landscape(name="beta", label="Beta", year=2024, bbox=(-8.0, 41.0, -7.9, 41.1))  # nothing kept: skipped
    written = keep_yearly_embeddings([ALPHA, beta], [tmp_path / "data"], out, min_free_gb=0.0, log=lines.append)
    assert fake_source["saved"] == [2017, 2018, 2021, 2022, 2023, 2025] and written == 6
    assert (out / "alpha" / "missing_2019.txt").read_text(encoding="utf-8") == "no tile for 2019"
    assert not (out / "alpha" / "embeddings_10m_2020.npz").exists()  # failed: tried again on the next run
    assert any("2020: failed (OSError" in line for line in lines) and lines[-1] == "end"
    assert "end" in (out / "status.txt").read_text(encoding="utf-8")
    fake_source["read"].clear()
    keep_yearly_embeddings([ALPHA], [tmp_path / "data"], out, min_free_gb=0.0, log=lambda _: None)
    assert fake_source["read"] == [2020]  # a rerun asks only for the year that failed


def test_a_stop_file_ends_the_run(tmp_path: Path, fake_source: dict) -> None:
    out = tmp_path / "yearly"
    out.mkdir()
    (out / "STOP").write_text("", encoding="utf-8")
    lines: list[str] = []
    assert keep_yearly_embeddings([ALPHA], [tmp_path / "data"], out, min_free_gb=0.0, log=lines.append) == 0
    assert lines == ["stopped by STOP file"] and fake_source["read"] == []
