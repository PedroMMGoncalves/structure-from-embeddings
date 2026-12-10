"""The counting of a landscape's point-cloud files on the plain path, tile by tile, with a cache per tile.

Each file is read once: its returns are counted and extracted on the 10 m
cells of the window of the landscape grid its header box covers
(``lidar.extract``; on the whole grid when that box misses returns), and
the result is kept in ``targets/laz_counts/<file>.npz`` until the landscape
is built, so a stopped build resumes without reading the file again. The
cache is reused only when it holds the counting rule of the package
(``COUNT_RULES``), the 10 m sub-cells (``SUBCELLS``) and the version of the
kept products (``data.products.PRODUCT_RULES``); it is written through a
``.part`` file, so half of one is never there. ``TileCounts.add`` puts the
tiles together into the landscape's products.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.files import atomic_path
from ..lidar.extract import Extraction, PixelProducts, extra_dimensions
from ..lidar.layers import COUNT_RULES, SUBCELLS, count_laz_returns
from .products import COUNT_CELL_M, PRODUCT_RULES

PIXELS_PER_CELL = 5  # 2 m pixels per side of a 10 m cell


@dataclass
class TileCounts:
    """The products of one file (or, put together, of a landscape) and its lost-first record."""

    extraction: Extraction
    pixels: PixelProducts
    window: tuple[int, int] = (0, 0)  # the first 10 m cell (row, column) of the window on the landscape grid
    lost: dict[str, Any] = field(default_factory=dict)
    survey: list[dict[str, Any]] = field(default_factory=list)  # what each file says of itself

    def add(self, tile: TileCounts) -> None:
        """Put the window of ``tile`` into these products, and tally its record."""
        self.extraction.paste(tile.extraction, *tile.window)
        self.pixels.paste(tile.pixels, tile.window[0] * PIXELS_PER_CELL, tile.window[1] * PIXELS_PER_CELL)
        tally(self.lost, tile.lost)
        self.survey.extend(tile.survey)


def survey_of(path: Path) -> dict[str, Any]:
    """What a point-cloud file says of itself: its point format, version, GPS time type and attributes."""
    import laspy  # noqa: PLC0415

    with laspy.open(path) as reader:
        header = reader.header
        names = list(header.point_format.dimension_names)
        return {"file": path.name, "point_format": int(header.point_format.id), "version": str(header.version),
                "points": int(header.point_count),
                "gps_time": ("adjusted standard" if header.global_encoding.gps_time_type else "week seconds")
                if "gps_time" in names else None,
                "attributes": extra_dimensions(header.point_format)}


def tile_window(path: Path, grid: dict[str, Any]) -> tuple[int, int, int, int]:
    """The window (row, column, rows, columns) of the 10 m cells of the landscape grid that a file covers."""
    import laspy  # noqa: PLC0415

    with laspy.open(path) as reader:
        lo, hi = reader.header.mins, reader.header.maxs
    rows, cols = grid["n_rows"] * SUBCELLS, grid["n_cols"] * SUBCELLS
    r0 = int(np.clip(np.floor((grid["top"] - hi[1]) / COUNT_CELL_M), 0, rows))
    r1 = int(np.clip(np.floor((grid["top"] - lo[1]) / COUNT_CELL_M) + 1, 0, rows))
    c0 = int(np.clip(np.floor((lo[0] - grid["left"]) / COUNT_CELL_M), 0, cols))
    c1 = int(np.clip(np.floor((hi[0] - grid["left"]) / COUNT_CELL_M) + 1, 0, cols))
    return r0, c0, max(r1 - r0, 0), max(c1 - c0, 0)


def count_tile(path: Path, saved: Path, grid: dict[str, Any]) -> TileCounts:
    """Count and extract one file on its window, and cache the result in ``saved``.

    The window comes from the box of the file's header; when the returns
    the table counts on the whole grid are not all in it (a stale header),
    the file is counted again on the whole grid, and its record says so.
    """
    survey = survey_of(path)
    window, why = tile_window(path, grid), "header box"
    while True:
        r0, c0, rows, cols = window
        extraction = Extraction(rows, cols, tuple(survey["attributes"]))
        pixels = PixelProducts(rows * PIXELS_PER_CELL, cols * PIXELS_PER_CELL)
        lost: dict[str, Any] = {}
        counts, firsts = count_laz_returns(path, **grid, lost_first=lost, extraction=extraction, pixels=pixels,
                                           window=(r0, c0))
        extraction.finish()
        whole = (extraction.layers("all").sum(), extraction.layers("first").sum()) == (counts.sum(), firsts.sum())
        if whole or why != "header box":  # on the whole grid it holds every return counted
            break
        window = (0, 0, grid["n_rows"] * SUBCELLS, grid["n_cols"] * SUBCELLS)
        why = "whole grid: the box of the header misses some of the returns of the file"
    tile = TileCounts(extraction, pixels, (r0, c0), lost, [{**survey, "window": why}])
    save_tile(saved, tile)
    return tile


def save_tile(path: Path, tile: TileCounts) -> None:
    """Write the cache of one file through ``<name>.part`` (an open handle: ``np.savez`` adds ``.npz``)."""
    lost = tile.lost
    by_class = np.zeros(256, dtype=np.int64)
    for value, count in lost["by_class"].items():
        by_class[int(value)] = count
    arrays = {f"x_{k}": v for k, v in tile.extraction.arrays().items()}
    arrays |= {f"p_{name}": getattr(tile.pixels, name) for name in ("first", "returns", "ground", "intensity",
                                                                   "height_1m")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part, part.open("wb") as part_file:
        np.savez_compressed(part_file, **arrays, rules=np.array([COUNT_RULES]),  # type: ignore[arg-type]
                            subcells=np.array([SUBCELLS]),
                            product_rules=np.array([PRODUCT_RULES]), window=np.array(tile.window),
                            pixel_shape=np.array([tile.pixels.rows, tile.pixels.cols]),
                            kept=np.array([lost["kept"]]), lost_first=by_class,
                            return_numbers=np.array([int(lost["return_numbers"])]), later=np.array([lost["later"]]),
                            owned=np.array([lost["owned"]]), survey=np.array([json.dumps(tile.survey)]))


def saved_tile(path: Path) -> TileCounts | None:
    """The cache of one file; None when there is none, or it was made by another rule or version."""
    if not path.exists():
        return None
    with np.load(path) as stored:
        for key, value in (("rules", COUNT_RULES), ("subcells", SUBCELLS), ("product_rules", PRODUCT_RULES)):
            if key not in stored.files or np.asarray(stored[key]).ravel().tolist() != [value]:
                return None
        needed = {"kept", "lost_first", "return_numbers", "later", "owned", "window", "pixel_shape", "survey"}
        if not needed <= set(stored.files):
            return None  # written before the counts of the bounds of the returns that lost their first
        extraction = Extraction.from_arrays({k[2:]: stored[k] for k in stored.files if k.startswith("x_")})
        rows, cols = (int(v) for v in stored["pixel_shape"])
        pixels = PixelProducts(rows, cols)
        for name in ("first", "returns", "ground", "intensity", "height_1m"):
            setattr(pixels, name, stored[f"p_{name}"].copy())
        by_class = stored["lost_first"]
        lost = {"kept": int(stored["kept"][0]),
                "by_class": {int(i): int(by_class[i]) for i in np.flatnonzero(by_class)},
                "return_numbers": bool(stored["return_numbers"][0]), "later": int(stored["later"][0]),
                "owned": int(stored["owned"][0])}
        window = tuple(int(v) for v in stored["window"])
        return TileCounts(extraction, pixels, (window[0], window[1]), lost, json.loads(str(stored["survey"][0])))


def tally(total: dict[str, Any], lost: dict[str, Any]) -> None:
    """Add the lost-first record of one tile to that of the landscape, in place."""
    if not lost:
        return
    total["kept"] = total.get("kept", 0) + lost["kept"]
    by_class = total.setdefault("by_class", {})
    for value, count in lost["by_class"].items():
        by_class[value] = by_class.get(value, 0) + count
    total["return_numbers"] = total.get("return_numbers", False) or lost["return_numbers"]  # any tile gives them
    for key in ("later", "owned"):
        total[key] = total.get(key, 0) + lost[key]


def landscape_counts(grid: dict[str, Any]) -> TileCounts:
    """Empty products of the whole landscape grid of ``grid`` (rows and columns of 40 m cells)."""
    rows, cols = grid["n_rows"] * SUBCELLS, grid["n_cols"] * SUBCELLS
    return TileCounts(Extraction(rows, cols), PixelProducts(rows * PIXELS_PER_CELL, cols * PIXELS_PER_CELL))


def count_files(name: str, files: list[Path], counts_dir: Path, grid: dict[str, Any],
                log: Callable[[str], None], fetch: Callable[[int], Path] | None = None,
                release: Callable[[Path], None] | None = None) -> TileCounts:
    """Count and extract every file of a landscape, from its cache where there is one.

    ``files`` name the caches; with ``fetch`` (the DGT downloads) a file is
    fetched only when its cache is missing, by its number, and handed to
    ``release`` once counted.
    """
    total = landscape_counts(grid)
    for number, path in enumerate(files, 1):
        saved = counts_dir / f"{path.stem}.npz"
        tile = saved_tile(saved)
        if tile is None:
            source = fetch(number - 1) if fetch is not None else path
            tile = count_tile(source, saved, grid)
            if release is not None:
                release(source)
        total.add(tile)
        log(f"{name}: file {number}/{len(files)}, {int(tile.extraction.kept[:, 0].sum()):,} returns kept")
    total.extraction.finish()
    return total


__all__ = ["PIXELS_PER_CELL", "TileCounts", "count_files", "count_tile", "landscape_counts", "save_tile",
           "saved_tile", "survey_of", "tally", "tile_window"]
