"""The 2 m terrain and surface rasters of a landscape: writing, mosaicking and reading them.

A built landscape folder holds ``mdt_2m.tif`` (terrain) and ``mds_2m.tif``
(surface) on one grid; the cell grid of the landscape is read from them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..base.errors import DataError
from ..base.files import atomic_path
from .grid import PIXEL_M, grid_shape


def write_band(array: np.ndarray, destination: Path, *, left: float, top: float, crs: str, pixel_m: float = PIXEL_M,
               dtype: str = "float32", nodata: float | None = None) -> None:
    """Write a single-band GeoTIFF through a ``.part`` file: deflate (level 9) with the predictor of its type
    (floating point, or horizontal for integers), in 256 pixel tiles, so a kept product takes little disk."""
    import rasterio  # noqa: PLC0415
    from rasterio.transform import from_origin  # noqa: PLC0415

    profile = {
        "driver": "GTiff", "height": array.shape[0], "width": array.shape[1], "count": 1, "dtype": dtype,
        "crs": crs, "transform": from_origin(left, top, pixel_m, pixel_m), "compress": "deflate", "zlevel": 9,
        "predictor": 3 if np.dtype(dtype).kind == "f" else 2, "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(destination) as part, rasterio.open(part, "w", **profile) as dst:
        dst.write(np.asarray(array).astype(dtype), 1)


def write_raster(array: np.ndarray, destination: Path, *, left: float, top: float, crs: str) -> None:
    """Write a float32 single-band GeoTIFF on the 2 m grid (``write_band``: the values of a plain deflate, about
    a third fewer bytes)."""
    write_band(array, destination, left=left, top=top, crs=crs, nodata=np.nan)


def mosaic(folder: Path, destination: Path, crs: str) -> dict[str, str]:
    """Merge the GeoTIFF tiles of a folder into one float32 raster; return each tile's ``AREA_OR_POINT`` tag.

    A pixel of a tile tagged ``Area`` stands for its area, one tagged
    ``Point`` for the value at its centre; the Portuguese survey publishes
    both kinds. The tag of every tile is returned by file name (empty when a
    tile has none), and the mosaic keeps it when all the tiles agree.
    """
    import rasterio  # noqa: PLC0415
    from rasterio.merge import merge  # noqa: PLC0415

    paths = sorted(folder.glob("*.tif"))
    if not paths:
        raise DataError(f"no GeoTIFF tiles in {folder}")
    sources = [rasterio.open(p) for p in paths]
    try:
        tags = {p.name: str(s.tags().get("AREA_OR_POINT", "")) for p, s in zip(paths, sources, strict=True)}
        array, transform = merge(sources, nodata=np.nan, dtype="float32")
    finally:
        for source in sources:
            source.close()
    write_raster(array[0], destination, left=transform.c, top=transform.f, crs=crs)
    common = set(tags.values())
    if len(common) == 1 and "" not in common:
        with rasterio.open(destination, "r+") as written:
            written.update_tags(AREA_OR_POINT=common.pop())
    return tags


def read_surfaces(directory: Path) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return terrain, surface, left, top and pixel size of a built landscape."""
    import rasterio  # noqa: PLC0415

    with rasterio.open(directory / "mdt_2m.tif") as a, rasterio.open(directory / "mds_2m.tif") as b:
        if a.transform != b.transform or a.shape != b.shape:
            raise DataError("terrain and surface mosaics are not on the same grid")
        return a.read(1), b.read(1), a.transform.c, a.transform.f, a.transform.a


def read_grid(directory: Path) -> tuple[float, float, int, int]:
    """Left, top, rows and columns of a built landscape's cell grid, from the raster headers.

    The grid of `read_surfaces` followed by `grid_shape`, with the same check
    that the terrain and surface mosaics share it, without reading the pixels.
    """
    import rasterio  # noqa: PLC0415

    with rasterio.open(directory / "mdt_2m.tif") as a, rasterio.open(directory / "mds_2m.tif") as b:
        if a.transform != b.transform or a.shape != b.shape:
            raise DataError("terrain and surface mosaics are not on the same grid")
        n_rows, n_cols = grid_shape(a.shape, a.transform.a)
        return a.transform.c, a.transform.f, n_rows, n_cols


def surfaces_exist(directory: Path) -> bool:
    """Whether a landscape folder holds both 2 m mosaics."""
    return (directory / "mdt_2m.tif").exists() and (directory / "mds_2m.tif").exists()


def raster_folder_crs(directory: Path) -> str:
    """The CRS of a built landscape's terrain model, as ``EPSG:<code>``; empty without one."""
    import rasterio  # noqa: PLC0415

    if not (directory / "mdt_2m.tif").is_file():
        return ""
    with rasterio.open(directory / "mdt_2m.tif") as source:
        return str(source.crs)


__all__ = ["mosaic", "raster_folder_crs", "read_grid", "read_surfaces", "surfaces_exist", "write_band", "write_raster"]
