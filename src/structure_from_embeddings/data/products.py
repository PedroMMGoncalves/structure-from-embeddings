"""The products a build keeps, from which the tables of a landscape are made at any cell size (issue #93).

The landscapes are read once and their point clouds released: every build,
of every source, on both paths (``data.build`` and ``data.point_targets``)
and whether its point clouds are kept or released, leaves in the landscape
folder what can be extracted from them (``lidar.extract``):

- ``mdt_2m.tif`` and ``mds_2m.tif``: the 2 m terrain and surface;
- ``first_2m.tif``, ``returns_2m.tif``, ``ground_2m.tif``: the first, all
  and ground returns of every 2 m pixel within -2 to 60 m of the terrain
  (unsigned 16 bit, 32 bit where a pixel holds more);
  ``intensity_2m.tif``: the mean intensity of its first returns, rounded to
  the unit (unsigned 16 bit, 0 where ``first_2m.tif`` is 0);
- ``height_1m.tif``: the highest first return of every 1 m pixel above the
  bilinear terrain, in centimetres above -2 m (unsigned 16 bit, 65535 where
  no first return);
- ``targets/points_10m.npz``: the extraction of every 10 m cell
  (``Extraction.arrays``: the histograms as the parts of the returns,
  ``STORED_KINDS``), with its rules, each array in the smallest type
  that holds it exactly and its bytes shuffled (``pack_arrays``, read back
  by ``unpack_arrays``); ``targets/points_10m.json``: its
  record (bin edges and units, the attributes the survey provides and their
  ranges, the GPS time type, the point formats, the file sizes).

The tables at 10, 20 and 40 m are made from them (``product_cells``): the
canopy height, cover, support and first-return fraction from the rasters on
cells of that size, the layer counts as the sums of the kept histograms
(exactly those of the present counting rule). Products made by another rule
(``products_missing``) give no table: the landscape is built again from its
points.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import DataError
from ..base.files import atomic_path, write_json_atomic
from ..geo.grid import CELL_SIZE_M, PIXEL_M, grid_shape
from ..lidar.extract import HEIGHT_EDGES_M, KINDS, STORED_KINDS, Extraction, PixelProducts
from ..lidar.layers import COUNT_RULES, LAYER_NAMES, SUBCELLS, canopy_height_cells
from ..lidar.surfaces import SURFACE_RULE

POINTS_FILE = "points_10m.npz"  # in targets/: the extraction of the 10 m cells
RECORD_FILE = "points_10m.json"  # in targets/: its record
PRODUCT_RULES = 3  # the version of the kept products; products of another are made again from the points
COUNT_CELL_M = CELL_SIZE_M / SUBCELLS  # 10 m
CELL_SIZES_M = (10.0, 20.0, 40.0)  # the cell sizes a table can be made at
RASTERS = ("mdt_2m.tif", "mds_2m.tif")
PIXEL_RASTERS = ("first_2m.tif", "returns_2m.tif", "ground_2m.tif", "intensity_2m.tif", "height_1m.tif")
HEIGHT_NODATA = 65535  # height_1m.tif: no first return
HEIGHT_OFFSET_M = 2.0  # height_1m.tif holds centimetres above -2 m, the lowest height counted


@dataclass(frozen=True)
class KeptProducts:
    """The kept extraction of a landscape on its 10 m grid, and its rules."""

    extraction: Extraction
    left: float
    top: float
    cell_m: float
    count_rules: int
    surface_rule: str
    product_rules: int

    @property
    def cells_40m(self) -> tuple[int, int]:
        """Rows and columns of the 40 m grid the 10 m cells nest in."""
        return self.extraction.rows // SUBCELLS, self.extraction.cols // SUBCELLS


def points_path(directory: str | Path) -> Path:
    return Path(directory) / "targets" / POINTS_FILE


def _smallest(values: np.ndarray) -> np.ndarray:
    """``values`` in the smallest integer type that holds them exactly (floats of whole numbers too); else as
    they are."""
    if values.size == 0 or values.dtype.kind not in "iuf":
        return values
    if values.dtype.kind == "f" and not (np.isfinite(values).all() and (values == np.round(values)).all()):
        return values
    low, high = values.min(), values.max()
    for kind in ((np.uint8, np.uint16, np.uint32, np.uint64) if low >= 0 else (np.int8, np.int16, np.int32, np.int64)):
        if np.iinfo(kind).min <= low and high <= np.iinfo(kind).max:
            return values.astype(kind)
    return values


def pack_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The arrays as stored: each number in the smallest exact type, its bytes shuffled (the first bytes of all
    values, then the second, ...) so that deflate finds the runs; ``_types`` records how to read them back."""
    packed: dict[str, np.ndarray] = {}
    types = {}
    for name, values in arrays.items():
        original = np.asarray(values)
        small = _smallest(original)
        shuffled = small.dtype.kind in "iuf" and small.dtype.itemsize > 1
        if shuffled:  # contiguous, or np.save would write the transposed view in the order of the values
            planes = np.ascontiguousarray(small).reshape(-1).view(np.uint8).reshape(-1, small.dtype.itemsize)
            packed[name] = np.ascontiguousarray(planes.T)
        else:
            packed[name] = small
        if shuffled or small.dtype != original.dtype:
            types[name] = [small.dtype.str, list(small.shape), original.dtype.str, shuffled]
    packed["_types"] = np.array([json.dumps(types)])
    return packed


def unpack_arrays(stored: Any) -> dict[str, np.ndarray]:
    """The arrays of ``pack_arrays`` (or of an archive written without it) as they were given."""
    types = json.loads(str(stored["_types"][0])) if "_types" in stored.files else {}
    out = {}
    for name in stored.files:
        if name == "_types":
            continue
        values = stored[name]
        if name in types:
            kind, shape, original, shuffled = types[name]
            if shuffled:
                values = np.ascontiguousarray(values.T).view(np.dtype(kind)).reshape(shape)
            values = values.astype(np.dtype(original))
        out[name] = values
    return out


def _count_type(values: np.ndarray) -> str:
    return "uint16" if values.size == 0 or values.max() <= np.iinfo(np.uint16).max else "uint32"


def save_products(directory: str | Path, extraction: Extraction, pixels: PixelProducts, *, left: float, top: float,
                  crs: str, survey: dict[str, Any], returns: dict[str, Any] | None = None) -> dict[str, int]:
    """Write the kept products of a landscape (module docstring); the bytes of each file.

    ``extraction`` covers the 10 m cells of whole 40 m cells from (``left``,
    ``top``), ``pixels`` their 2 m pixels; ``survey`` is what the point
    clouds said of themselves (point formats, GPS time types, extra
    dimensions), for the record; ``returns`` the counts of the returns that
    lost their first (``layers.count_laz_returns``), kept with them so that
    the record of the returns can be written again from the products.
    """
    from ..geo.rasters import write_band  # noqa: PLC0415

    folder = Path(directory)
    if pixels.rows != extraction.rows * round(COUNT_CELL_M / PIXEL_M) or extraction.rows % SUBCELLS:
        raise DataError(f"the kept products of {folder} are not on one grid")
    path = points_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {**extraction.arrays(), "left": np.array([left]), "top": np.array([top]),
              "cell_m": np.array([COUNT_CELL_M]), "subcells": np.array([SUBCELLS]), "rules": np.array([COUNT_RULES]),
              "surface_rule": np.array([SURFACE_RULE]), "product_rules": np.array([PRODUCT_RULES])}
    with atomic_path(path) as part:
        with part.open("wb") as part_file:
            np.savez_compressed(part_file, **pack_arrays(arrays))  # type: ignore[arg-type]
        _check_read_back(part, arrays, folder)  # before it replaces the products on disk
    shape = (pixels.rows, pixels.cols)
    for name, values in (("first_2m.tif", pixels.first), ("returns_2m.tif", pixels.returns),
                         ("ground_2m.tif", pixels.ground)):
        write_band(values.reshape(shape), folder / name, left=left, top=top, crs=crs, dtype=_count_type(values))
        _check_raster(folder / name, values.reshape(shape))
    mean = np.where(pixels.first > 0, np.round(pixels.intensity / np.maximum(pixels.first, 1)), 0)
    write_band(mean.reshape(shape), folder / "intensity_2m.tif", left=left, top=top, crs=crs, dtype="uint16")
    height = pixels.height_1m.reshape(shape[0] * 2, shape[1] * 2)
    centimetres = np.where(np.isfinite(height), np.round((height + HEIGHT_OFFSET_M) * 100.0), HEIGHT_NODATA)
    write_band(centimetres, folder / "height_1m.tif", left=left, top=top, crs=crs, pixel_m=PIXEL_M / 2,
               dtype="uint16", nodata=HEIGHT_NODATA)
    sizes = {name: (folder / name).stat().st_size for name in (*RASTERS, *PIXEL_RASTERS) if (folder / name).is_file()}
    sizes[f"targets/{POINTS_FILE}"] = path.stat().st_size
    stamp = hashlib.sha256(path.read_bytes()).hexdigest()  # the tables made from them name it
    absent = absent_attributes(extraction, survey)
    write_json_atomic(folder / "targets" / RECORD_FILE, {
        "absent": absent,
        "product_rules": PRODUCT_RULES, "count_rules": COUNT_RULES, "surface_rule": SURFACE_RULE,
        "grid": {"left": left, "top": top, "cell_m": COUNT_CELL_M, "rows": extraction.rows, "cols": extraction.cols,
                 "crs": crs},
        "height_edges_m": list(HEIGHT_EDGES_M), "height_units": "m above the bilinear terrain",
        "kinds": list(KINDS), "stored_kinds": list(STORED_KINDS), "attributes": list(extraction.attributes),
        "seen": extraction.seen,
        "intensity": "raw, as the survey stores it: not calibrated across surveys",
        "scan_angle": "absolute, degrees", "survey": survey, "bytes": sizes, "stamp": stamp,
        "returns": returns,
    })
    return sizes


def _check_read_back(path: Path, arrays: dict[str, np.ndarray], folder: Path) -> None:
    """Every array of the extraction read back from ``path`` as it is in memory, and the extraction made of
    them the same: else a DataError, and the caches, blocks and point clouds of the build are kept."""
    with np.load(path) as archive:
        stored = unpack_arrays(archive)
    again = Extraction.from_arrays(stored).arrays()
    for name, values in arrays.items():
        for found in (stored.get(name), again.get(name, values)):
            if found is None or np.shape(found) != np.shape(values) or not np.array_equal(
                    found, values, equal_nan=np.asarray(values).dtype.kind == "f"):
                raise DataError(f"the kept products of {folder} do not read back as they were made ({name}): "
                                "nothing was replaced; build again")


def _check_raster(path: Path, values: np.ndarray) -> None:
    import rasterio  # noqa: PLC0415

    with rasterio.open(path) as source:
        if not np.array_equal(source.read(1), values):
            raise DataError(f"{path} does not read back as it was made: build again")


def absent_attributes(extraction: Extraction, survey: dict[str, Any]) -> list[str]:
    """What the point clouds did not provide (their products are empty, not missing): GPS time, intensity, scan
    angle, return numbers, point source ids, vegetation classes."""
    seen = extraction.seen
    absent = []
    if not survey.get("gps_time") or (seen["gps"][0] is None and seen.get("gps_week", [None])[0] is None):
        absent.append("gps_time")
    for name, key in (("intensity", "intensity"), ("scan_angle", "scan_degrees")):
        low, high = seen[key]
        if low is None or (low == 0 and high == 0):
            absent.append(name)
    if not extraction.return_number.any():
        absent.append("return_numbers")
    if not extraction.sources.size or not (extraction.sources % 65536).any():
        absent.append("point_source_ids")
    if not extraction.histogram("all", ("class_3", "class_4", "class_5")).any():
        absent.append("vegetation_classes")
    return absent


def read_products(directory: str | Path) -> KeptProducts | None:
    """The kept extraction of a landscape folder, or None when it has none."""
    path = points_path(directory)
    if not path.is_file():
        return None
    with np.load(path) as archive:
        stored = unpack_arrays(archive)
    return KeptProducts(Extraction.from_arrays(stored), float(stored["left"][0]), float(stored["top"][0]),
                        float(stored["cell_m"][0]), int(stored["rules"][0]), str(stored["surface_rule"][0]),
                        int(stored["product_rules"][0]))


def product_record(directory: str | Path) -> dict[str, Any] | None:
    """The record of the kept products (``points_10m.json``), or None."""
    path = Path(directory) / "targets" / RECORD_FILE
    found: dict[str, Any] | None = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return found


def products_stamp(directory: str | Path) -> dict[str, Any]:
    """What a table of 10 or 20 m cells is made from: the stamps of the kept products and embeddings of a
    landscape folder, the year of the embeddings and the origin of the grid. A table whose record holds
    another was made from other products (``data.cell_tables``, ``data.tables.read_main_table``)."""
    from .embedding_product import EMBEDDINGS_FILE, embeddings_stamp  # noqa: PLC0415

    record = product_record(directory) or {}
    grid = record.get("grid", {})
    return {"products": record.get("stamp"), "embeddings": embeddings_stamp(Path(directory) / EMBEDDINGS_FILE),
            "left": grid.get("left"), "top": grid.get("top")}


def forget_products(directory: str | Path) -> None:
    """Remove the kept extraction of a landscape folder and its record (its rasters stay). No build calls it:
    the products a build replaces stay until the new ones are written."""
    points_path(directory).unlink(missing_ok=True)
    (Path(directory) / "targets" / RECORD_FILE).unlink(missing_ok=True)


def products_missing(directory: str | Path) -> str | None:
    """Why the kept products of a landscape folder cannot give its tables at another cell size; None when they can."""
    folder = Path(directory)
    record = product_record(folder)
    if not points_path(folder).is_file() or record is None:
        return "no kept products (the landscape was built before they were kept)"
    if not all((folder / name).is_file() for name in (*RASTERS, *PIXEL_RASTERS)):
        return "kept products without their rasters"
    reasons = []
    if record.get("surface_rule") != SURFACE_RULE:
        reasons.append(f"terrain and surface by {record.get('surface_rule')!r}, now {SURFACE_RULE!r}")
    if record.get("count_rules") != COUNT_RULES:
        reasons.append(f"counts by counting rule {record.get('count_rules')}, now {COUNT_RULES}")
    if record.get("product_rules") != PRODUCT_RULES:
        reasons.append(f"products of version {record.get('product_rules')}, now {PRODUCT_RULES}")
    return f"kept products of an earlier rule ({'; '.join(reasons)})" if reasons else None


def check_cell_size(cell_m: float) -> float:
    """``cell_m`` as a float when it is one of ``CELL_SIZES_M``; a ValueError otherwise."""
    if float(cell_m) not in CELL_SIZES_M:
        raise ValueError(f"the cell size is {', '.join(f'{c:g}' for c in CELL_SIZES_M)} m, not {cell_m:g}")
    return float(cell_m)


def coarse_counts(counts: np.ndarray, cell_m: float) -> np.ndarray:
    """``(rows, columns, layers)`` counts of the 10 m cells summed over the cells of ``cell_m``."""
    factor = round(check_cell_size(cell_m) / COUNT_CELL_M)
    rows, cols, layers = counts.shape
    return np.asarray(counts.reshape(rows // factor, factor, cols // factor, factor, layers).sum(axis=(1, 3)))


def product_cells(name: str, dtm: np.ndarray, dsm: np.ndarray, kept: KeptProducts, *, left: float, top: float,
                  pixel_m: float = PIXEL_M, cell_m: float = CELL_SIZE_M, mask: np.ndarray | None = None) -> Any:
    """The cells of a landscape at ``cell_m`` from its kept products, as the columns of the table before the
    embeddings.

    The rasters are cut to the whole 40 m cells of the extraction, so the
    cells of every size nest in them. ``mask``: the 40 m cells kept (the
    cells inside the polygon of a provider landscape); a smaller cell is kept
    when its 40 m cell is.
    """
    cell_m = check_cell_size(cell_m)
    if (abs(kept.left - left) > 1e-6 or abs(kept.top - top) > 1e-6) or dtm.shape != dsm.shape:
        raise DataError(f"{name}: the kept products and rasters are not on one grid")
    n40 = kept.cells_40m
    block = round(CELL_SIZE_M / pixel_m)
    available = grid_shape(dtm.shape, pixel_m)
    if available[0] < n40[0] or available[1] < n40[1]:
        raise DataError(f"{name}: the rasters cover fewer than the {n40[0]} x {n40[1]} cells of the kept products")
    cut = (slice(0, n40[0] * block), slice(0, n40[1] * block))
    cells = canopy_height_cells(name, dtm[cut], dsm[cut], left=left, top=top, pixel_m=pixel_m, cell_m=cell_m)
    factor = round(CELL_SIZE_M / cell_m)
    if mask is not None:
        inside = np.asarray(mask, bool)[cells["row"].to_numpy() // factor, cells["col"].to_numpy() // factor]
        cells = cells.loc[inside].reset_index(drop=True)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    extraction = kept.extraction
    for prefix, kind in (("n_all_", "all"), ("n_first_", "first")):
        layers = extraction.layers(kind).reshape(extraction.rows, extraction.cols, len(LAYER_NAMES))
        summed = coarse_counts(layers, cell_m)
        for i, layer in enumerate(LAYER_NAMES):
            cells[f"{prefix}{layer}"] = summed[rows, cols, i]
    return cells


__all__ = [
    "CELL_SIZES_M",
    "COUNT_CELL_M",
    "PIXEL_RASTERS",
    "POINTS_FILE",
    "PRODUCT_RULES",
    "RECORD_FILE",
    "KeptProducts",
    "absent_attributes",
    "check_cell_size",
    "coarse_counts",
    "forget_products",
    "pack_arrays",
    "points_path",
    "product_cells",
    "product_record",
    "products_missing",
    "products_stamp",
    "read_products",
    "save_products",
    "unpack_arrays",
]
