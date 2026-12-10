"""External baselines on the analysis grid.

Two things a reader will ask the embeddings to beat:

- **Sentinel-2 itself.** For the flight year, the least cloudy scenes are
  read from the public Earth Search catalogue, cloud-masked with the scene
  classification, and summarised per pixel as the median, 10th and 90th
  percentile of ten bands and three indices. Column names ``s2_<band>_<stat>``.
- **A public canopy-height map.** The ETH global canopy height for 2020
  (Lang et al. 2023, 10 m), as the mean and maximum of the 16 pixels of each
  cell: ``chm2020_mean`` and ``chm2020_max``. Its year differs from the LiDAR
  flight year, which must be stated beside any score.

Both are written to ``<data_root>/<name>/baselines_40m.csv``, keyed by
``cell_id``, so the main table does not have to be rebuilt.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..base.errors import DataError
from ..catalog.height_map import height_map_grid
from ..catalog.sentinel2 import sentinel2_columns, sentinel2_grid
from ..geo.grid import CELL_SIZE_M, cell_maximum, cell_means, embedding_grid
from ..geo.rasters import read_grid
from .landscapes import Landscape
from .tables import TABLES, require_table, write_table

BASELINE_TABLE = "baselines_40m.csv"
HEIGHT_MAP_COLUMNS = ("chm2020_mean", "chm2020_max")


def build_baselines(
    landscape: Landscape,
    data_root: str | Path,
    *,
    height_map_cache: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Build ``baselines_40m.csv`` for a landscape whose main table exists."""
    from rasterio.warp import transform_bounds  # noqa: PLC0415

    directory = landscape.directory(data_root)
    table = require_table(landscape, data_root, "main")
    cells = pd.read_csv(table, usecols=["cell_id", "row", "col"])
    left, top, n_rows, n_cols = read_grid(directory)
    transform, height, width, bounds, factor = embedding_grid(left, top, n_rows, n_cols, CELL_SIZE_M)
    bbox = transform_bounds(landscape.crs, "EPSG:4326", *bounds)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()

    s2 = cell_means(
        sentinel2_grid(bbox, landscape.year, transform, height, width, crs=landscape.crs, log=log),
        rows,
        cols,
        factor,
    )
    cache = Path(height_map_cache) if height_map_cache else Path(data_root) / "raw" / "eth_chm"
    chm = height_map_grid(bbox, transform, height, width, cache, crs=landscape.crs, log=log)
    out = pd.DataFrame(s2, columns=sentinel2_columns())
    out.insert(0, "cell_id", cells["cell_id"].to_numpy())
    out["chm2020_mean"] = cell_means(chm, rows, cols, factor)[:, 0]
    out["chm2020_max"] = cell_maximum(chm[0], rows, cols, factor)
    destination = directory / BASELINE_TABLE
    write_table(out, destination)
    log(f"{landscape.name}: wrote {destination} ({len(out)} rows, {out.shape[1]} columns)")
    return destination


def add_baselines(data: pd.DataFrame, landscape_dirs: dict[str, Path]) -> pd.DataFrame:
    """Join the baseline columns onto a multi-landscape table by ``cell_id``."""
    frames = []
    for name, directory in landscape_dirs.items():
        path = Path(directory) / BASELINE_TABLE
        if not path.is_file():
            raise DataError(f"{name}: {path} not found; run `sfe {TABLES['baselines'].command}` first")
        frames.append(pd.read_csv(path))
    return data.merge(pd.concat(frames, ignore_index=True), on="cell_id", how="left", validate="one_to_one")


__all__ = ["BASELINE_TABLE", "HEIGHT_MAP_COLUMNS", "add_baselines", "build_baselines"]
