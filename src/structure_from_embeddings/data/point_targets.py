"""The table of one landscape from its point clouds, by the one rule of ``lidar/blocks.py`` (SPEC_v1 5.4).

The landscape's grid is that of its polygon (``shape``: the cells whose
centre lies inside it) or of its box. Each 1 km block is a unit of work: its
cells are kept in ``<landscape>/targets/blocks/<block>.npz`` with a stamp of
the rule, the classes and the files it read, so that a rerun grids only the
blocks that are missing or whose files changed. A file that fails to decode
part way is fetched once more (``refetch``) and the block gridded again.

The year is the majority year of the points' GPS time (adjusted standard),
unless the year was given; else the year of the tiles in the index, else the
survey's. A year outside the embedding years skips the landscape with a
warning. The embeddings are read at that year on the landscape's grid
(``data/embeddings``, unchanged), and ``table_40m.csv`` keeps the columns of
every other build. ``build.json`` records the provider, survey, tiles and
their sha256, the year and months, the points read and kept, the returns by
class, the cells, the rule (``GRID_RULE``) and the warnings: a landscape that
kept no return of its entry's vegetation classes, but dropped classes that
the entry names nowhere, is built with a warning that names them. The 2 m
terrain and surface, the pixel rasters, the extraction of the 10 m cells
(``lidar.extract``) and the embeddings at 10 m are kept in every build,
whether its point clouds are kept or released (``data.products``): the table
is made from them, at 40 m here and at the other cell sizes without the
point clouds. Before issue #93 a build that released its point clouds kept
no raster.
A table is vouched for only by the record of the build that wrote it: the
records of a build from the landscape's own source (``data.build.RECORDS``)
are removed when a point build writes its table, and that build removes
``build.json`` when it writes its own.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..base.constants import EMBEDDING_YEARS
from ..base.errors import DataError
from ..base.files import atomic_path, read_json, write_json_atomic
from ..geo.area import Area, area_grid, cell_mask
from ..geo.grid import CELL_SIZE_M, PIXEL_M, box_grid
from ..lidar.blocks import (
    BUFFER_M,
    CELL_COLUMNS,
    GRID_RULE,
    BlockResult,
    ClassRule,
    CloudReadError,
    PointFile,
    cell_frame,
    empty_cells,
    grid_block,
    landscape_blocks,
)
from ..lidar.extract import Extraction, PixelProducts
from ..lidar.layers import (
    COUNT_RULES,
    SUBCELLS,
    lost_first_bounds,
    lost_first_line,
    lost_first_message,
    sparse_first,
)
from ..lidar.surfaces import SURFACE_RULE
from .embedding_product import EMBEDDINGS_FILE
from .landscapes import Landscape
from .products import PRODUCT_RULES
from .tables import set_aside_missing_cells, write_table

BUILD_FILE = "build.json"
BLOCK_FOLDER = ("targets", "blocks")
RASTERS = ("mdt_2m.tif", "mds_2m.tif")  # the 2 m terrain and surface gridded from the points, always kept
BUILD_SCHEMA = 1
PIXEL_ARRAYS = ("first", "returns", "ground", "intensity", "height_1m")  # of lidar.extract.PixelProducts


@dataclass(frozen=True)
class Cloud:
    """One point-cloud file a landscape is gridded from: its tile name, where it is, its sha256 and size."""

    name: str
    path: Path
    sha256: str | None = None
    bytes: int = 0
    year: int | None = None  # the year the index gives the tile, when it gives one


@dataclass(frozen=True)
class LandscapeGrid:
    """The cells of a landscape: its 40 m grid in the grid CRS and the cells inside it."""

    left: float
    top: float
    rows: int
    cols: int
    crs: str
    mask: np.ndarray
    cell_m: float = CELL_SIZE_M


@dataclass
class Gridded:
    """The cells of a landscape gridded from its clouds, and what the blocks read."""

    cells: Any
    months: Counter[str] = field(default_factory=Counter)
    points: dict[str, int] = field(default_factory=dict)
    classes: Counter[int] = field(default_factory=Counter)  # returns read by class (BlockResult.classes)
    lost: Counter[int] = field(default_factory=Counter)  # kept returns that may have lost their first, by class
    blocks: int = 0
    reused: int = 0
    terrain: np.ndarray | None = None
    surface: np.ndarray | None = None
    extraction: Extraction | None = None  # the products of the 10 m cells of the grid (lidar.extract)
    pixels: PixelProducts | None = None  # and of its 2 m pixels
    survey: list[dict[str, Any]] = field(default_factory=list)  # what each file says of itself
    refetched: list[str] = field(default_factory=list)


def landscape_grid(landscape: Landscape) -> LandscapeGrid:
    """The grid of a landscape: of its polygon, cells whose centre is inside; of its box, every cell."""
    if landscape.shape:
        from shapely import wkt  # noqa: PLC0415

        area = Area(wkt.loads(landscape.shape), landscape.crs, "", landscape.name, 1, 0, 0)
        grid = area_grid(area, landscape.crs)
        return LandscapeGrid(grid.left, grid.top, grid.rows, grid.cols, grid.crs, cell_mask(grid))
    left, top, rows, cols = box_grid(landscape.bbox, landscape.crs)
    return LandscapeGrid(left, top, rows, cols, landscape.crs, np.ones((rows, cols), dtype=bool))


def _stamp(block_bounds: Sequence[float], clouds: Sequence[Cloud], rule: ClassRule) -> str:
    return json.dumps({"rule": GRID_RULE, "classes": rule.record(), "bounds": [round(v, 3) for v in block_bounds],
                       "buffer_m": BUFFER_M, "rasters": True, "subcells": SUBCELLS, "products": PRODUCT_RULES,
                       "files": sorted([c.name, c.sha256 or c.bytes] for c in clouds)}, sort_keys=True)


def _save_block(path: Path, result: BlockResult, stamp: str) -> None:
    arrays: dict[str, np.ndarray] = {f"cell_{k}": v for k, v in result.cells.items()}
    arrays["stamp"] = np.array(stamp)
    arrays["points"] = np.array(json.dumps(result.points))
    arrays["months"] = np.array(json.dumps(dict(result.months)))
    arrays["classes"] = np.array(json.dumps({str(k): v for k, v in result.classes.items()}))
    arrays["lost"] = np.array(json.dumps({str(k): v for k, v in result.lost.items()}))
    if result.terrain is not None and result.surface is not None:
        arrays["terrain"], arrays["surface"] = result.terrain, result.surface
    if result.extraction is not None and result.pixels is not None:
        arrays |= {f"x_{k}": v for k, v in result.extraction.arrays().items()}
        arrays |= {f"p_{name}": getattr(result.pixels, name) for name in PIXEL_ARRAYS}
        arrays["pixel_shape"] = np.array([result.pixels.rows, result.pixels.cols])
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part, part.open("wb") as part_file:
        np.savez_compressed(part_file, **arrays)  # type: ignore[arg-type]


def _load_block(path: Path, stamp: str) -> BlockResult | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as stored:
            if str(stored["stamp"]) != stamp:
                return None
            cells = {k: stored[f"cell_{k}"] for k in CELL_COLUMNS}
            classes = Counter({int(k): int(v) for k, v in json.loads(str(stored["classes"])).items()})
            points = json.loads(str(stored["points"]))
            if "kept_own" not in points or "later_own" not in points:
                return None  # saved before the bounds of the returns that lost their first: gridded again
            lost = Counter({int(k): int(v) for k, v in json.loads(str(stored["lost"])).items()})
            result = BlockResult(cells, points=points, months=Counter(json.loads(str(stored["months"]))),
                                 classes=classes, lost=lost)
            if "terrain" in stored.files:
                result.terrain, result.surface = stored["terrain"], stored["surface"]
            if "pixel_shape" not in stored.files:
                return None  # saved before the kept products: gridded again
            result.extraction = Extraction.from_arrays({k[2:]: stored[k] for k in stored.files if k.startswith("x_")})
            result.pixels = PixelProducts(*(int(v) for v in stored["pixel_shape"]))
            for name in PIXEL_ARRAYS:
                setattr(result.pixels, name, stored[f"p_{name}"].copy())
            return result
    except (OSError, ValueError, KeyError):
        return None  # a damaged block is gridded again


def grid_landscape(landscape: Landscape, grid: LandscapeGrid, clouds: Sequence[Cloud], rule: ClassRule,
                   folder: Path, *, check: Callable[[], None] | None = None,
                   progress: Callable[[int, int, str], None] | None = None,
                   refetch: Callable[[Cloud], Cloud] | None = None) -> Gridded:
    """Grid every block of the landscape that holds a cell inside it, reusing the blocks already gridded.

    The 2 m rasters and the products of the 10 m cells and of the pixels of
    the whole grid are put together from the blocks (NaN, and no return,
    where no block was gridded).
    """
    import pandas as pd  # noqa: PLC0415

    blocks = landscape_blocks(grid.left, grid.top, grid.rows, grid.cols, cell_m=grid.cell_m, mask=grid.mask)
    files = {cloud.name: (cloud, PointFile(cloud.path)) for cloud in clouds}
    store = folder.joinpath(*BLOCK_FOLDER)
    found = Gridded(cells=None, blocks=len(blocks))
    size = (grid.rows * round(grid.cell_m / PIXEL_M), grid.cols * round(grid.cell_m / PIXEL_M))
    terrain, surface = np.full(size, np.nan, np.float32), np.full(size, np.nan, np.float32)
    attributes = tuple(dict.fromkeys(name for _cloud, item in files.values() for name in item.attributes))
    extraction = Extraction(grid.rows * SUBCELLS, grid.cols * SUBCELLS, attributes)
    pixels = PixelProducts(size[0], size[1])
    found.survey = [item.survey for _cloud, item in files.values()]
    parts = []
    for number, block in enumerate(blocks, 1):
        if check is not None:
            check()
        bounds = block.bounds(BUFFER_M)
        meeting = [name for name, (_cloud, item) in files.items() if item.meets(bounds)]
        path = store / f"{block.key}.npz"
        stamp = _stamp(bounds, [files[n][0] for n in meeting], rule)
        result = _load_block(path, stamp)
        if result is not None:
            found.reused += 1
        else:
            result = _grid_one(block, meeting, files, rule, check, refetch, found, attributes)
            stamp = _stamp(bounds, [files[n][0] for n in meeting], rule)
            _save_block(path, result, stamp)
        found.months.update(result.months)
        found.classes.update(result.classes)
        found.lost.update(result.lost)
        for key, value in result.points.items():
            found.points[key] = found.points.get(key, 0) + int(value)
        if result.n_cells:
            inside = grid.mask[result.cells["row"], result.cells["col"]]
            parts.append({k: v[inside] for k, v in result.cells.items()})
        if result.terrain is not None and result.surface is not None:
            factor = round(grid.cell_m / PIXEL_M)
            rows = slice(block.row0 * factor, (block.row0 + block.rows) * factor)
            cols = slice(block.col0 * factor, (block.col0 + block.cols) * factor)
            terrain[rows, cols], surface[rows, cols] = result.terrain, result.surface
        if result.extraction is not None and result.pixels is not None:
            extraction.paste(result.extraction, block.row0 * SUBCELLS, block.col0 * SUBCELLS)
            factor = round(grid.cell_m / PIXEL_M)
            pixels.paste(result.pixels, block.row0 * factor, block.col0 * factor)
        if progress is not None:
            progress(number, len(blocks), f"{landscape.name} block {block.key}")
    cells = {k: np.concatenate([p[k] for p in parts]) for k in CELL_COLUMNS} if parts else empty_cells()
    frame = cell_frame(landscape.name, cells, left=grid.left, top=grid.top, cell_m=grid.cell_m)
    found.cells = frame.sort_values(["row", "col"]).reset_index(drop=True) if len(frame) else pd.DataFrame(frame)
    found.terrain, found.surface, found.extraction, found.pixels = terrain, surface, extraction.finish(), pixels
    return found


def _grid_one(block: Any, meeting: list[str], files: dict[str, tuple[Cloud, PointFile]], rule: ClassRule,
              check: Callable[[], None] | None, refetch: Callable[[Cloud], Cloud] | None,
              found: Gridded, attributes: tuple[str, ...] = ()) -> BlockResult:
    """Grid one block; a file that fails to decode is fetched once more (when it can be) and the block redone."""
    for _attempt in range(2):
        try:
            return grid_block([files[n][1] for n in meeting], block, rule, check=check, keep_rasters=True,
                              attributes=attributes)
        except CloudReadError as exc:
            name = next((n for n in meeting if files[n][1].path == exc.path), None)
            if name is None or refetch is None or name in found.refetched:
                again = "it was fetched again and is still " if name in found.refetched else ""
                local = "" if refetch is not None else " (a local file is never fetched again)"
                raise DataError(f"{exc}; {again}not usable{local}") from exc
            found.refetched.append(name)
            cloud = refetch(files[name][0])
            files[name] = (cloud, PointFile(cloud.path))
    raise DataError(f"block {block.key} could not be gridded")


def flight_year(months: Mapping[str, int], *, given: int | None, index_years: Sequence[int],
                survey_years: tuple[int, int], registered: int) -> tuple[int, str]:
    """The year of a landscape and its source: given, gps-time (the majority of points), index, survey, registry."""
    if given is not None:
        return int(given), "given"
    by_year: Counter[int] = Counter()
    for month, count in months.items():
        by_year[int(month[:4])] += int(count)
    if by_year:
        return by_year.most_common(1)[0][0], "gps-time"
    if index_years:
        return Counter(index_years).most_common(1)[0][0], "index"
    if survey_years[0] == survey_years[1]:
        return int(survey_years[0]), "survey"
    return int(registered), "registry"


def year_warning(name: str, year: int) -> str | None:
    """The warning of a LiDAR year outside the embedding years (the landscape is skipped), or None."""
    first, last = min(EMBEDDING_YEARS), max(EMBEDDING_YEARS)
    if year < first:
        return f"LiDAR year {year} of {name} is before the first embedding year {first}: skipped"
    if year > last:
        return f"LiDAR year {year} of {name} is after the last embedding year {last}: skipped"
    return None


def vegetation_warning(name: str, classes: Mapping[int, int], rule: ClassRule) -> str | None:
    """The warning of a landscape that kept no vegetation return but dropped returns of classes no list names.

    Its canopy height and cover are then 0 in every cell: right for bare
    ground, wrong for a survey that puts its vegetation in a class the entry
    does not name as vegetation (class 1, unclassified, in some surveys).
    """
    if any(classes.get(c, 0) for c in rule.canopy):
        return None
    unnamed = {c: n for c, n in sorted(classes.items()) if n and c not in rule.kept and c not in rule.exclude}
    if not unnamed:
        return None
    listed = ", ".join(f"{c} ({n:,} returns)" for c, n in unnamed.items())
    return (f"{name} kept no return of the vegetation classes {list(rule.vegetation)} but dropped returns of "
            f"classes its provider entry lists nowhere: {listed}. Its canopy height and cover are 0 in every "
            "cell; if the survey puts its vegetation there, add those classes to classification.vegetation of "
            "the entry and build again with --force")


@dataclass
class Built:
    """What became of one landscape: built or skipped, with its build record and its warnings."""

    name: str
    status: str
    record: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def build_from_points(landscape: Landscape, clouds: Sequence[Cloud], data_root: str | Path, *,
                      rule: ClassRule, provider: Mapping[str, Any], survey_years: tuple[int, int],
                      check: Callable[[], None] | None = None,
                      progress: Callable[[int, int, str], None] | None = None,
                      refetch: Callable[[Cloud], Cloud] | None = None,
                      log: Callable[[str], None] = print) -> Built:
    """Grid a landscape from its clouds, write its kept products, read its embeddings and write its table and
    ``build.json``.

    ``provider`` holds what the record names of the provider: ``id``,
    ``survey``, ``attribution`` and ``licence``. The rasters and the kept
    products (``data.products``, read back before they replace those on
    disk) are written first, also for a landscape skipped for its year, whose
    point clouds are released all the same; the table is made from them, as
    on the plain path: it is the table of the cells the blocks grid.
    """
    from . import embeddings as embedding_readers  # noqa: PLC0415
    from .products import COUNT_CELL_M, PRODUCT_RULES, KeptProducts, product_cells, save_products  # noqa: PLC0415

    folder = landscape.directory(data_root)
    folder.mkdir(parents=True, exist_ok=True)
    grid = landscape_grid(landscape)
    gridded = grid_landscape(landscape, grid, clouds, rule, folder, check=check, progress=progress, refetch=refetch)
    assert gridded.terrain is not None and gridded.surface is not None  # put together by grid_landscape
    assert gridded.extraction is not None and gridded.pixels is not None
    from ..geo.rasters import write_raster  # noqa: PLC0415

    for array, name in zip((gridded.terrain, gridded.surface), RASTERS, strict=True):
        write_raster(array, folder / name, left=grid.left, top=grid.top, crs=grid.crs)
    save_products(folder, gridded.extraction, gridded.pixels, left=grid.left, top=grid.top, crs=grid.crs,
                  survey={**_survey(gridded.survey), "made_by": "data build --from-providers", "classes": rule.record()})
    kept = KeptProducts(gridded.extraction, grid.left, grid.top, COUNT_CELL_M, COUNT_RULES, SURFACE_RULE,
                        PRODUCT_RULES)  # as read back by save_products
    cells = product_cells(landscape.name, gridded.terrain, gridded.surface, kept, left=grid.left, top=grid.top,
                          mask=grid.mask)
    inside = int(grid.mask.sum())
    given = landscape.year if landscape.year_from == "given" else None
    year, source = flight_year(gridded.months, given=given, index_years=[c.year for c in clouds if c.year],
                               survey_years=survey_years, registered=landscape.year)
    skip = year_warning(landscape.name, year)
    kept_own, numbered = gridded.points.get("kept_own", 0), gridded.points.get("return_numbers", 0) > 0
    counts_of_bounds = {"later": gridded.points.get("later_own", 0), "owned": gridded.points.get("owned_own", 0)}
    lower, upper = (lost_first_bounds(kept_own, counts_of_bounds["later"], counts_of_bounds["owned"],
                                      dict(gridded.lost)) if numbered else (None, None))
    lost_first = {"kept_returns": kept_own, "later_returns": counts_of_bounds["later"],
                  "later_owned_by_kept": counts_of_bounds["owned"], "lower": lower, "upper": upper,
                  "by_class": {str(c): n for c, n in sorted(gridded.lost.items())}, "return_numbers": numbered}
    line = lost_first_line(landscape.name, kept_own, dict(gridded.lost), numbered, **counts_of_bounds)
    if line is not None:
        log(line)
    lost_warning = lost_first_message(landscape.name, kept_own, dict(gridded.lost), numbered, **counts_of_bounds)
    sparse, sparse_warning = sparse_first(landscape.name, cells["first_return_fraction"] if len(cells) else [])
    warnings = [w for w in (skip, vegetation_warning(landscape.name, gridded.classes, rule), lost_warning,
                            sparse_warning) if w is not None]
    record: dict[str, Any] = {
        "schema": BUILD_SCHEMA, "name": landscape.name, "status": "built", "grid_rule": GRID_RULE,
        "provider": provider.get("id"), "survey": provider.get("survey"),
        "attribution": provider.get("attribution"), "licence": provider.get("licence"),
        "crs": grid.crs, "grid": {"left": grid.left, "top": grid.top, "rows": grid.rows, "cols": grid.cols,
                                  "cell_m": grid.cell_m}, "cell_size_m": grid.cell_m,
        "year": year, "year_source": source, "months": dict(sorted(gridded.months.items())),
        "tiles": [{"name": c.name, "sha256": c.sha256, "bytes": c.bytes} for c in clouds],
        "refetched": gridded.refetched, "points": gridded.points, "classes": rule.record(),
        "returns_by_class": {str(c): n for c, n in sorted(gridded.classes.items())}, "lost_first": lost_first,
        "sparse_first": sparse,
        "cells": {"inside": inside, "with_targets": len(cells)}, "blocks": gridded.blocks,
        "min_returns": landscape.min_returns, "warnings": warnings, "package_version": __version__,
        "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    if skip is not None:  # its products are kept: the table can be made once the embeddings of its year exist
        record["status"] = "skipped"
        write_json_atomic(folder / BUILD_FILE, record)
        shutil.rmtree(folder.joinpath(*BLOCK_FOLDER), ignore_errors=True)  # the blocks duplicate the products
        return Built(landscape.name, "skipped", record, warnings)
    if len(cells) == 0:
        raise DataError(f"{landscape.name}: no cell of the {inside} inside it could be scored from its "
                        f"{len(clouds)} point-cloud file(s): {gridded.points.get('ground', 0)} ground returns")
    embeddings = embedding_readers.embedding_table(
        cells["row"].to_numpy(), cells["col"].to_numpy(), left=grid.left, top=grid.top, n_rows=grid.rows,
        n_cols=grid.cols, year=year, cell_m=grid.cell_m, crs=grid.crs, keep=folder / EMBEDDINGS_FILE)
    import pandas as pd  # noqa: PLC0415

    table = pd.concat([cells.reset_index(drop=True), embeddings.reset_index(drop=True)], axis=1)
    from .build import forget_records  # noqa: PLC0415

    forget_records(folder)  # the records of a build from the landscape's own source vouch only for its table
    (folder / BUILD_FILE).unlink(missing_ok=True)  # the record of the table replaced vouches for none
    destination = write_table(table, landscape.table_path(data_root))
    set_aside_missing_cells(folder, table["cell_id"], log=log)
    write_json_atomic(folder / BUILD_FILE, record)
    shutil.rmtree(folder.joinpath(*BLOCK_FOLDER), ignore_errors=True)  # the blocks duplicate the kept products
    log(f"{landscape.name}: wrote {destination} ({len(table)} cells of {inside}, year {year} from {source})")
    return Built(landscape.name, "built", record, warnings)


def table_from_products(landscape: Landscape, data_root: str | Path, record: Mapping[str, Any], *,
                        provider: str, survey: str, log: Callable[[str], None] = print) -> Built | None:
    """The table of a provider landscape made again from its kept products and embeddings, without its point
    clouds, when they and its record (built, or skipped for a year that is now an embedding year; of the same
    provider and survey; of the year given, if one is) follow the rules of the package on its grid; None
    otherwise, and it is gridded from its point clouds."""
    import rasterio  # noqa: PLC0415

    from .embedding_product import landscape_embeddings  # noqa: PLC0415
    from .products import product_cells, product_record, products_missing, read_products  # noqa: PLC0415

    folder = landscape.directory(data_root)
    grid = landscape_grid(landscape)
    found = product_record(folder) or {}
    on = found.get("grid", {})
    if (record.get("grid_rule") != GRID_RULE or record.get("status") not in ("built", "skipped")
            or (record.get("provider"), record.get("survey")) != (provider, survey) or record.get("year") is None
            or (landscape.year_from == "given" and int(record["year"]) != landscape.year)
            or products_missing(folder) is not None
            or found.get("survey", {}).get("made_by") != "data build --from-providers"
            or (on.get("left"), on.get("top"), on.get("rows"), on.get("cols"))
            != (grid.left, grid.top, grid.rows * SUBCELLS, grid.cols * SUBCELLS)):
        return None
    year = int(record["year"])
    kept = read_products(folder)
    if year_warning(landscape.name, year) is not None or kept is None:
        return None
    gridded = []
    for name in RASTERS:  # the terrain and surface this path gridded from the points and kept, as written
        with rasterio.open(folder / name) as source:
            gridded.append(source.read(1))
    dtm, dsm = gridded
    cells = product_cells(landscape.name, dtm, dsm, kept, left=grid.left, top=grid.top, mask=grid.mask)
    if len(cells) == 0:
        return None
    embeddings = landscape_embeddings(folder / EMBEDDINGS_FILE, cells["row"].to_numpy(), cells["col"].to_numpy(),
                                      left=grid.left, top=grid.top, n_rows=grid.rows, n_cols=grid.cols, year=year,
                                      crs=grid.crs)
    import pandas as pd  # noqa: PLC0415

    table = pd.concat([cells.reset_index(drop=True), embeddings.reset_index(drop=True)], axis=1)
    skipped = f"LiDAR year {year} of {landscape.name} "  # the warning of a skip that no longer holds
    warnings = [w for w in record.get("warnings") or [] if not str(w).startswith(skipped)]
    made = {**record, "status": "built", "warnings": warnings,
            "cells": {"inside": int(grid.mask.sum()), "with_targets": len(cells)},
            "table": {"made_from": "the kept products", "on": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}}
    (folder / BUILD_FILE).unlink(missing_ok=True)
    destination = write_table(table, landscape.table_path(data_root))
    set_aside_missing_cells(folder, table["cell_id"], log=log)
    write_json_atomic(folder / BUILD_FILE, made)
    log(f"{landscape.name}: wrote {destination} from its kept products ({len(table)} cells), without its point "
        "clouds")
    return Built(landscape.name, "built", made, warnings)


def _survey(files: list[dict[str, Any]]) -> dict[str, Any]:
    """What the point clouds of a landscape said of themselves, for the record of its products."""
    from .build import survey_record  # noqa: PLC0415

    return survey_record(files)


def read_build(folder: str | Path) -> dict[str, Any] | None:
    """The ``build.json`` of a landscape folder, or None."""
    return read_json(Path(folder) / BUILD_FILE)


def clear_build(landscape: Landscape, data_root: str | Path) -> None:
    """Forget a landscape's gridded blocks, for ``--force``, just before it is gridded again: its table, rasters,
    kept products and record stay until the build writes the new ones in their place (``build_from_points``),
    so a batch refused or failed part way loses nothing."""
    shutil.rmtree(landscape.directory(data_root).joinpath(*BLOCK_FOLDER), ignore_errors=True)


__all__ = [
    "BUILD_FILE",
    "RASTERS",
    "Built",
    "Cloud",
    "Gridded",
    "LandscapeGrid",
    "build_from_points",
    "clear_build",
    "flight_year",
    "grid_landscape",
    "landscape_grid",
    "read_build",
    "table_from_products",
    "vegetation_warning",
    "year_warning",
]
