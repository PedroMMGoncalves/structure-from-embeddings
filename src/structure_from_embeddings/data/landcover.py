"""Reference predictors: the official land-cover map (COS) and terrain.

These are the baseline the embeddings are compared against. For each cell:

- ``cos_<code>``: fraction of the cell in each COS level-4 class, from the
  polygons rasterised on the 10 m grid aligned with the cells;
- ``ter_elevation``, ``ter_slope``, ``ter_northness``, ``ter_eastness``: cell
  means from the 2 m terrain model.

``cos_class_grid`` rasterises the COS classes on the 10 m pixels of any cell
grid; the fractions per cell and the dominant class are read from it
(``dominant_classes`` gives the dominant class of every cell of a grid in the
COS CRS). The COS GeoPackage is at ``default_cos_path(data_root)`` unless
another is given.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..base.constants import PT_TM06
from ..base.errors import ConfigError, DataError
from ..geo.grid import CELL_SIZE_M, grid_shape
from .tables import write_table

COS_LAYER = "cos2025v1"
COS_CRS = PT_TM06  # COS is published in PT-TM06; data reference skips other grids
COS_CODE_FIELD = "cos25v1_n4_c"
COS_LABEL_FIELD = "cos25v1_n4_l"
COS_PIXEL_M = 10.0
TERRAIN_COLUMNS = ("ter_elevation", "ter_slope", "ter_northness", "ter_eastness")


def default_cos_path(data_root: str | Path) -> Path:
    """The COS 2025 GeoPackage under the data root: ``<data_root>/raw/cos/cos2025v1.gpkg``."""
    return Path(data_root) / "raw" / "cos" / "cos2025v1.gpkg"


def class_fractions(class_grid: np.ndarray, n_classes: int, factor: int) -> np.ndarray:
    """Fractions of each class per block of ``factor x factor`` pixels.

    ``class_grid`` holds integers 1..n_classes, 0 meaning no class. Returns
    ``(n_rows, n_cols, n_classes)``.
    """
    n_rows, n_cols = class_grid.shape[0] // factor, class_grid.shape[1] // factor
    blocks = class_grid[: n_rows * factor, : n_cols * factor]
    blocks = blocks.reshape(n_rows, factor, n_cols, factor).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(n_rows, n_cols, factor * factor)
    return np.stack([(blocks == k).mean(axis=2) for k in range(1, n_classes + 1)], axis=2)


def cos_class_grid(
    cos_path: str | Path,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    cell_m: float,
) -> tuple[np.ndarray, list[str], int]:
    """The COS classes on the 10 m pixels of a cell grid: ``(grid, codes, factor)``.

    The polygons inside the grid bounds are rasterised in file order on
    ``factor x factor`` pixels per cell; a pixel holds ``i + 1`` for
    ``codes[i]`` (codes in sorted order) and 0 where no polygon covers it.
    """
    import pyogrio  # noqa: PLC0415
    from rasterio.features import rasterize  # noqa: PLC0415
    from rasterio.transform import Affine  # noqa: PLC0415

    cos_path = Path(cos_path)
    if not cos_path.is_file():
        raise DataError(f"land-cover file not found: {cos_path}")
    bounds = (left, top - n_rows * cell_m, left + n_cols * cell_m, top)
    polygons = pyogrio.read_dataframe(
        cos_path, layer=COS_LAYER, bbox=bounds, columns=[COS_CODE_FIELD, COS_LABEL_FIELD]
    )
    if polygons.empty:
        raise DataError(f"no land-cover polygon intersects the landscape in {cos_path}")
    codes = sorted(set(polygons[COS_CODE_FIELD]))
    index = {code: i + 1 for i, code in enumerate(codes)}
    factor = round(cell_m / COS_PIXEL_M)
    shapes = (
        (geometry, index[code])
        for geometry, code in zip(polygons.geometry, polygons[COS_CODE_FIELD], strict=True)
    )
    grid = rasterize(
        shapes,
        out_shape=(n_rows * factor, n_cols * factor),
        transform=Affine(COS_PIXEL_M, 0.0, left, 0.0, -COS_PIXEL_M, top),
        fill=0,
        dtype="int32",
    )
    return grid, codes, factor


def cos_crs(cos_path: str | Path) -> str:
    """The CRS of the COS layer, read from the GeoPackage header without reading any polygon."""
    import pyogrio  # noqa: PLC0415

    cos_path = Path(cos_path)
    if not cos_path.is_file():
        raise DataError(f"land-cover file not found: {cos_path}")
    return str(pyogrio.read_info(cos_path, layer=COS_LAYER)["crs"])


def same_crs(first: str, second: str) -> bool:
    """Whether two CRS strings (``EPSG:3763``, WKT, PROJ) name the same CRS.

    An empty or unreadable string names no CRS, so it is never the same as another.
    """
    from rasterio.crs import CRS  # noqa: PLC0415
    from rasterio.errors import CRSError  # noqa: PLC0415

    try:
        return bool(CRS.from_user_input(first) == CRS.from_user_input(second))
    except CRSError:
        return False


def dominant_classes(
    cos_path: str | Path,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    cell_m: float,
    crs: str,
) -> np.ndarray:
    """The dominant COS level-4 code of each cell of a grid, ``""`` where no pixel has a class.

    The grid must be in the CRS of the GeoPackage (a ConfigError otherwise,
    before any polygon is read: nothing is reprojected). The classes are those
    of ``cos_class_grid`` (10 m pixel centres, polygons in file order); the
    dominant one covers most pixels of the cell, ties going to the first code
    in sorted order, as the ``cos_n4`` of ``build_reference``. Returns an
    ``(n_rows, n_cols)`` array of strings.
    """
    found = cos_crs(cos_path)
    if not same_crs(crs, found):
        where = f"is in {crs}" if crs else "has no CRS"
        raise ConfigError(f"the grid {where}; the COS map {Path(cos_path)} is in {found}")
    grid, codes, factor = cos_class_grid(cos_path, left=left, top=top, n_rows=n_rows, n_cols=n_cols,
                                         cell_m=cell_m)
    fractions = class_fractions(grid, len(codes), factor)
    names = np.array(codes, dtype=object)
    return np.where(fractions.max(axis=2) > 0, names[fractions.argmax(axis=2)], "").astype(object)


def cos_fractions(
    cos_path: str | Path,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    cell_m: float = CELL_SIZE_M,
) -> pd.DataFrame:
    """COS class fractions for the given cells, one ``cos_<code>`` column per class."""
    grid, codes, factor = cos_class_grid(cos_path, left=left, top=top, n_rows=n_rows, n_cols=n_cols,
                                         cell_m=cell_m)
    fractions = class_fractions(grid, len(codes), factor)[rows, cols]
    return pd.DataFrame(fractions, columns=[f"cos_{code}" for code in codes])


def terrain_features(
    dtm: np.ndarray, rows: np.ndarray, cols: np.ndarray, *, pixel_m: float, cell_m: float = CELL_SIZE_M
) -> pd.DataFrame:
    """Mean elevation, slope (degrees), northness and eastness per cell."""
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m, cell_m)
    block = round(cell_m / pixel_m)
    gy, gx = np.gradient(dtm, pixel_m)
    magnitude = np.maximum(np.hypot(gx, gy), 1e-6)
    layers = {
        "ter_elevation": dtm,
        "ter_slope": np.degrees(np.arctan(np.hypot(gx, gy))),
        # rows increase southward: a slope facing north rises toward the south, so gy > 0
        "ter_northness": gy / magnitude,
        "ter_eastness": -gx / magnitude,
    }
    out = {}
    for name, layer in layers.items():
        blocks = layer[: n_rows * block, : n_cols * block].reshape(n_rows, block, n_cols, block)
        out[name] = np.nanmean(blocks, axis=(1, 3))[rows, cols]
    return pd.DataFrame(out)


def add_reference_predictors(
    data: pd.DataFrame, landscape_dirs: dict[str, Path], cos_path: str | Path
) -> pd.DataFrame:
    """Append COS fractions and terrain features to a multi-landscape table.

    A class that does not occur in a landscape has fraction 0 there.
    """
    from ..geo.rasters import read_surfaces  # noqa: PLC0415

    parts = []
    for name, part in data.groupby("landscape", sort=False):
        dtm, _dsm, left, top, pixel_m = read_surfaces(landscape_dirs[str(name)])
        n_rows, n_cols = grid_shape(dtm.shape, pixel_m)
        rows, cols = part["row"].to_numpy(), part["col"].to_numpy()
        cos = cos_fractions(
            cos_path, rows, cols, left=left, top=top, n_rows=n_rows, n_cols=n_cols
        )
        terrain = terrain_features(dtm, rows, cols, pixel_m=pixel_m)
        parts.append(pd.concat([part.reset_index(drop=True), cos, terrain], axis=1))
    out = pd.concat(parts, ignore_index=True)
    cos_cols = [c for c in out.columns if c.startswith("cos_")]
    out[cos_cols] = out[cos_cols].fillna(0.0)
    return out


REFERENCE_TABLE = "reference_40m.parquet"


def build_reference(landscape_dir: Path, cos_path: str | Path, destination: Path | None = None) -> Path:
    """Write ``reference_40m.parquet``: the dominant COS class of each cell and the terrain.

    The table goes into the landscape folder, or into ``destination`` when
    given (a folder kept apart from the built landscapes).

    Columns: ``cell_id``, ``cos_n4`` (level-4 code of the class covering most
    of the cell), ``cos_share`` (its share), and ``TERRAIN_COLUMNS``, stored
    once per landscape. The hazard space test reads the forest type from
    ``cos_n4`` (``experiments.hazard.attach_forest_types``).
    """
    from ..geo.rasters import read_surfaces  # noqa: PLC0415

    cells = pd.read_csv(landscape_dir / "table_40m.csv", usecols=["cell_id", "row", "col"])
    dtm, _dsm, left, top, pixel_m = read_surfaces(landscape_dir)
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    fractions = cos_fractions(cos_path, rows, cols, left=left, top=top, n_rows=n_rows, n_cols=n_cols)
    values = fractions.to_numpy()
    codes = np.array([c.removeprefix("cos_") for c in fractions.columns])
    out = pd.DataFrame({
        "cell_id": cells["cell_id"],
        "cos_n4": np.where(values.max(axis=1) > 0, codes[values.argmax(axis=1)], ""),
        "cos_share": values.max(axis=1),
    })
    out = pd.concat([out, terrain_features(dtm, rows, cols, pixel_m=pixel_m)], axis=1)
    folder = landscape_dir if destination is None else Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REFERENCE_TABLE
    write_table(out, path)
    return path


__all__ = [
    "COS_CRS",
    "REFERENCE_TABLE",
    "TERRAIN_COLUMNS",
    "add_reference_predictors",
    "build_reference",
    "class_fractions",
    "cos_class_grid",
    "cos_crs",
    "cos_fractions",
    "default_cos_path",
    "dominant_classes",
    "same_crs",
    "terrain_features",
]
