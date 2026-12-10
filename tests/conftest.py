"""Shared synthetic data: small landscapes with a known linear signal."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.lidar.layers import LAYER_NAMES


def pytest_configure(config: pytest.Config) -> None:
    """Keep the tests away from the user's own configuration, credentials, project and scratch folder."""
    os.environ["SFE_CONFIG_DIR"] = tempfile.mkdtemp(prefix="sfe-test-config-")
    os.environ["SFE_ACCOUNTS"] = str(Path(tempfile.mkdtemp(prefix="sfe-test-accounts-")) / "accounts.ini")
    for name in ("FUELGEOFM_CONFIG_DIR", "FUELGEOFM_PROJECT", "DGT_CDD_USERNAME", "DGT_CDD_PASSWORD",
                 "SFE_PROJECT", "JOBLIB_TEMP_FOLDER", "SFE_SECRET"):
        os.environ.pop(name, None)
    for name in [name for name in os.environ if name.startswith("SFE_") and name.endswith(("_USER", "_PASSWORD"))]:
        os.environ.pop(name, None)


@pytest.fixture(autouse=True)
def _free_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disk with 10 TB free, so that no test depends on the free space of the machine it runs on; the
    tests of the disk reserve give their own usage."""
    total = int(10e12)
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(total=total, used=0, free=total))


N_SIDE = 60  # 60 x 60 cells of 40 m = 2.4 km, i.e. nine 1 km blocks


def synthetic_table(name: str, seed: int, offset_m: float = 0.0) -> pd.DataFrame:
    """A landscape table whose height and cover are linear in two embedding columns."""
    rng = np.random.default_rng(seed)
    row, col = (a.ravel() for a in np.mgrid[0:N_SIDE, 0:N_SIDE])
    n = row.size
    signal = np.sin(row / 9.0) + np.cos(col / 7.0)  # smooth in space, like real vegetation
    openness = np.clip(0.5 + 0.25 * signal + rng.normal(0, 0.03, n), 0.02, 0.98)
    cover = 1.0 - openness
    height = 2.0 + 20.0 * cover + rng.normal(0, 0.5, n)
    first_total = 4000
    first_above = np.round(cover * first_total).astype(int)
    table = pd.DataFrame(
        {
            "cell_id": [f"{name}:r{r}:c{c}" for r, c in zip(row, col, strict=True)],
            "landscape": name,
            "row": row,
            "col": col,
            "x_center": offset_m + (col + 0.5) * 40.0,
            "y_center": 100_000.0 - (row + 0.5) * 40.0,
            "height_p95": height,
            "cover_chm_2m": cover,
            "valid_fraction": 1.0,
        }
    )
    shrub = np.round(600 * openness).astype(int)
    counts = {
        "0_0p5": np.full(n, 3000),
        "0p5_2": shrub,
        "2_4": np.round(first_above * 0.2).astype(int),
        "4_8": np.round(first_above * 0.3).astype(int),
        "8_16": np.round(first_above * 0.4).astype(int),
        "16_plus": np.round(first_above * 0.1).astype(int),
    }
    for layer in LAYER_NAMES:
        table[f"n_all_{layer}"] = counts[layer]
    table["n_first_0_0p5"] = first_total - first_above
    table["n_first_0p5_2"] = 0
    for layer, share in zip(LAYER_NAMES[2:], (0.2, 0.3, 0.4, 0.1), strict=True):
        table[f"n_first_{layer}"] = np.round(first_above * share).astype(int)
    embeddings = rng.normal(0, 1, (n, 6))
    embeddings[:, 0] = cover + rng.normal(0, 0.02, n)
    embeddings[:, 1] = height / 20.0 + rng.normal(0, 0.02, n)
    for i in range(3):
        table[f"ae_{i:02d}"] = embeddings[:, i]
    for i in range(3):
        table[f"te_{i:03d}"] = embeddings[:, 3 + i]
    return table


@pytest.fixture(scope="session")
def landscapes() -> list[Landscape]:
    return [
        Landscape("north", "North", 2024, (-8.1, 41.0, -8.0, 41.1)),
        Landscape("centre", "Centre", 2024, (-8.1, 40.0, -8.0, 40.1)),
        Landscape("south", "South", 2024, (-8.1, 38.0, -8.0, 38.1)),
    ]


@pytest.fixture(scope="session")
def data_root(tmp_path_factory, landscapes) -> Path:
    root = tmp_path_factory.mktemp("data")
    for i, landscape in enumerate(landscapes):
        folder = root / landscape.name
        folder.mkdir()
        synthetic_table(landscape.name, seed=i, offset_m=50_000.0 * i).to_csv(
            folder / "table_40m.csv", index=False
        )
    return root


@pytest.fixture(scope="session")
def data(landscapes, data_root) -> pd.DataFrame:
    from structure_from_embeddings.data.loading import load_landscapes

    return load_landscapes(landscapes, data_root, n_types=3)
