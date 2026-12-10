"""Fixtures of the figure tests: a terrain model on a small cell grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

N_CELLS = 10  # 10 x 10 cells of 40 m: a 400 m square
PIXELS = N_CELLS * 20  # 2 m pixels


def write_terrain(directory: Path, left: float = 500_000.0, top: float = 4_500_000.0) -> Path:
    """A 2 m terrain model (a tilted, rippled surface) of N_CELLS x N_CELLS cells in ``directory/mdt_2m.tif``."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    rows, cols = np.mgrid[0:PIXELS, 0:PIXELS]
    surface = (300.0 + 0.2 * rows + 5.0 * np.sin(cols / 15.0)).astype("float32")
    surface[:3, :3] = -9999.0  # nodata in a corner
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "mdt_2m.tif"
    with rasterio.open(path, "w", driver="GTiff", height=PIXELS, width=PIXELS, count=1, dtype="float32",
                       crs="EPSG:3763", transform=from_origin(left, top, 2.0, 2.0), nodata=-9999.0) as dst:
        dst.write(surface, 1)
    return path


@pytest.fixture
def terrain_folder(tmp_path) -> Path:
    """A landscape folder holding a terrain model."""
    folder = tmp_path / "data" / "north"
    write_terrain(folder)
    return folder
