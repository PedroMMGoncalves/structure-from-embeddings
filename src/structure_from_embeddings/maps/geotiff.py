"""GeoTIFF writers of the map products.

``write_geotiff`` writes one float32 band per output; ``write_class_raster``
writes any ready grid of classes as an 8-bit raster with its own colour table
and class names, so that GIS software opens it with the intended colours and
a readable legend; ``write_type_raster`` is that raster for the structure
types of a predicted map.

The maps of a study area (``maps.area_map``) are product rasters (SPEC_v1
5.3): tiled in blocks of 512, deflate with a predictor, BigTIFF when needed,
the statistics of each band in its tags and internal overviews (the average
of continuous bands, the nearest class of classes), so that a district-sized
map opens and pans at once. ``write_band_raster`` writes the continuous
bands, ``write_class_raster`` with ``tiled`` the classes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..base.files import atomic_path
from ..base.palette import TYPE_COLOURS, rgb
from ..geo.grid import CELL_SIZE_M
from ..methods.models import CONFIDENCE_COLUMNS, OUTPUT_COLUMNS

if TYPE_CHECKING:
    import pandas as pd
    from rasterio.transform import Affine

BANDS = OUTPUT_COLUMNS
CONFIDENCE_BANDS = CONFIDENCE_COLUMNS
NODATA = -9999.0
TYPE_NODATA = 255
BLOCK_SIZE = 512  # the side of the blocks of a product raster
OVERVIEW_MIN = 256  # overviews are built until the longer side would fall below this many pixels


def overview_factors(width: int, height: int) -> list[int]:
    """The overview levels of a product raster: 2, 4, 8 ... while the longer side keeps ``OVERVIEW_MIN`` pixels."""
    factors, factor = [], 2
    while max(width, height) / factor >= OVERVIEW_MIN:
        factors.append(factor)
        factor *= 2
    return factors


def band_statistics(values: np.ndarray, nodata: float) -> dict[str, str]:
    """The ``STATISTICS_*`` tags GIS software reads for a band, over its cells other than ``nodata``."""
    valid = values[np.isfinite(values) & (values != nodata)].astype(np.float64)
    if not valid.size:
        return {}
    return {"STATISTICS_MINIMUM": repr(float(valid.min())), "STATISTICS_MAXIMUM": repr(float(valid.max())),
            "STATISTICS_MEAN": repr(float(valid.mean())), "STATISTICS_STDDEV": repr(float(valid.std())),
            "STATISTICS_VALID_PERCENT": repr(round(100.0 * valid.size / values.size, 4))}


def _product_options(dtype: str) -> dict[str, object]:
    """The creation options of a product raster: blocks of 512, the predictor of its type, BigTIFF when needed."""
    return {"tiled": True, "blockxsize": BLOCK_SIZE, "blockysize": BLOCK_SIZE, "BIGTIFF": "IF_SAFER",
            "predictor": 3 if dtype.startswith("float") else 2}


def _build_overviews(dataset: Any, resampling: str) -> None:
    """The internal overviews of a raster being written, made with ``resampling`` (``average``, ``nearest``)."""
    from rasterio.enums import Resampling  # noqa: PLC0415

    factors = overview_factors(dataset.width, dataset.height)
    if factors:
        dataset.build_overviews(factors, Resampling[resampling])
        dataset.update_tags(ns="rio_overview", resampling=resampling)


def write_geotiff(
    predictions: pd.DataFrame,
    rows: np.ndarray,
    cols: np.ndarray,
    path: str | Path,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    crs: str,
    cell_m: float = CELL_SIZE_M,
    bands: Sequence[str] = BANDS,
) -> Path:
    """Write one float32 band per output, named in the band descriptions."""
    import rasterio  # noqa: PLC0415
    from rasterio.transform import Affine  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "height": n_rows, "width": n_cols, "count": len(bands),
        "dtype": "float32", "crs": crs, "nodata": NODATA, "compress": "deflate",
        "transform": Affine(cell_m, 0.0, left, 0.0, -cell_m, top),
    }
    with atomic_path(path) as part, rasterio.open(part, "w", **profile) as dst:
        for index, band in enumerate(bands, 1):
            grid = np.full((n_rows, n_cols), NODATA, dtype=np.float32)
            values = predictions[band].to_numpy(dtype=float)
            grid[rows, cols] = np.where(np.isfinite(values), values, NODATA)
            dst.write(grid, index)
            dst.set_band_description(index, band)
    return path


def write_band_raster(
    grids: Mapping[str, np.ndarray],
    path: str | Path,
    *,
    transform: Affine,
    crs: str,
    nodata: float = NODATA,
    tags: Mapping[str, str] | None = None,
) -> Path:
    """Ready float grids, one per band with ``nodata`` where there is no value, as one product raster.

    The bands are named in their descriptions, in the order of ``grids``;
    each carries its statistics, and the overviews average the cells. The
    dataset carries ``tags``.
    """
    import rasterio  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_cols = next(iter(grids.values())).shape
    profile = {
        "driver": "GTiff", "height": n_rows, "width": n_cols, "count": len(grids), "dtype": "float32",
        "crs": crs, "nodata": nodata, "compress": "deflate", "transform": transform, **_product_options("float32"),
    }
    with atomic_path(path) as part, rasterio.open(part, "w", **profile) as dst:
        for index, (band, grid) in enumerate(grids.items(), 1):
            values = np.asarray(grid, dtype=np.float32)
            dst.write(values, index)
            dst.set_band_description(index, band)
            dst.update_tags(index, **band_statistics(values, nodata))
        if tags:
            dst.update_tags(**dict(tags))
        _build_overviews(dst, "average")
    return path


def write_class_raster(
    grid: np.ndarray,
    path: str | Path,
    *,
    transform: Affine,
    crs: str,
    colours: Mapping[int, tuple[int, int, int, int]],
    description: str,
    class_names: Mapping[int, str],
    nodata: int = TYPE_NODATA,
    tags: Mapping[str, str] | None = None,
    tiled: bool = False,
) -> Path:
    """A ready grid of classes as an 8-bit raster with its colour table and class names.

    ``grid`` is uint8 (n_rows, n_cols) with ``nodata`` already where there is
    no class. The colour table is ``colours`` plus a transparent ``nodata``;
    the band carries ``description`` and one tag ``CLASS_<i>`` per class, in
    the order of ``class_names``, and the dataset the tag ``CLASS_NAMES`` and
    any ``tags``. With ``tiled`` it is a product raster (see the module):
    tiled, with the statistics of the band and overviews of the nearest class.
    """
    import rasterio  # noqa: PLC0415

    path = Path(path)
    n_rows, n_cols = grid.shape
    profile = {
        "driver": "GTiff", "height": n_rows, "width": n_cols, "count": 1, "dtype": "uint8",
        "crs": crs, "nodata": nodata, "compress": "deflate", "transform": transform,
        **(_product_options("uint8") if tiled else {}),
    }
    table = dict(colours)
    table[nodata] = (0, 0, 0, 0)
    with atomic_path(path) as part, rasterio.open(part, "w", **profile) as dst:
        dst.write(grid, 1)
        dst.write_colormap(1, table)
        dst.set_band_description(1, description)
        dst.update_tags(1, **{f"CLASS_{i}": name for i, name in class_names.items()},
                        **(band_statistics(grid, nodata) if tiled else {}))
        dst.update_tags(CLASS_NAMES="; ".join(class_names[i] for i in sorted(class_names)), **dict(tags or {}))
        if tiled:
            _build_overviews(dst, "nearest")
    return path


def type_colours(type_names: Mapping[int, str]) -> dict[int, tuple[int, int, int, int]]:
    """The colour of each structure type in its raster, from the type palette."""
    return {i: (*rgb(TYPE_COLOURS[i % len(TYPE_COLOURS)]), 255) for i in sorted(type_names)}


def write_type_raster(
    predictions: pd.DataFrame,
    rows: np.ndarray,
    cols: np.ndarray,
    path: str | Path,
    type_names: dict[int, str],
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    crs: str,
    cell_m: float = CELL_SIZE_M,
    typology: str | None = None,
) -> Path:
    """Structure types as an 8-bit raster with its own colours and class names.

    GIS software draws a GeoTIFF colour table as it is, so this layer opens
    with the intended colours and a readable legend, with no styling step.
    ``typology`` (the id of a model folder's typology) is written as the tag
    ``TYPOLOGY``: the layer names the typology its legend belongs to.
    """
    from rasterio.transform import Affine  # noqa: PLC0415

    grid = np.full((n_rows, n_cols), TYPE_NODATA, dtype=np.uint8)
    values = predictions["stype"].to_numpy(dtype=float)
    valid = np.isfinite(values)
    grid[rows[valid], cols[valid]] = values[valid].astype(np.uint8)
    return write_class_raster(
        grid, path, transform=Affine(cell_m, 0.0, left, 0.0, -cell_m, top), crs=crs, colours=type_colours(type_names),
        description="structure type", class_names=type_names, tags={"TYPOLOGY": typology} if typology else None,
    )


__all__ = [
    "BANDS",
    "BLOCK_SIZE",
    "CONFIDENCE_BANDS",
    "NODATA",
    "OVERVIEW_MIN",
    "TYPE_NODATA",
    "band_statistics",
    "overview_factors",
    "type_colours",
    "write_band_raster",
    "write_class_raster",
    "write_geotiff",
    "write_type_raster",
]
