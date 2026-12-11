"""The structure map of a study area (SPEC_v1 4.4 tool 3.1, 5.3), tile by tile, with its preflight.

``predict_area`` maps the cells of a study area (``geo.area``) whose centre
lies inside it, NoData elsewhere, one tile of ``maps.tiles`` at a time: the
embeddings of the tile's cells are read, or taken from the embedding cache
(``data.embedding_cache``), the cells are predicted and laid into the area's
grid, and the tile is done. With a run folder each tile is a unit of work:
its predictions go to ``<run>/tiles/<tile>.parquet`` with its state, so a
cancelled or failed run resumes at the tiles not done. Once every tile is
done the map is written: a product raster of the bands (``maps.geotiff``),
the ``_types.tif`` raster of the structure types, and the sidecar with the
area's record, the limits L1 and L4 (also in the tags of both rasters), the
embedding sources of the model's inputs and the model's unseen-landscape
test. A cell gets the same value whichever tile it was read in, so the same
area in one tile or in four gives the same map. The tiles of a run read
AlphaEarth through one reader (``catalog.alphaearth_reader``): the COG
headers of a zone are opened once and a block fetched for one tile serves the
next, kept beside the embedding cache (in a temporary folder without one).
A model with context inputs (``data.context``) gets them for each tile: the
neighbourhood from the embeddings of the tile's cells and of a ring of one
cell around them, the yearly embeddings from a read of each year (each
through the cache), the forest type, fire history and terrain from the
sources it was trained with or those given.

``preflight`` checks, before anything is read, the memory of the largest
tile to read (one the cache lacks a cell of, by the read's rule) against the
memory free, and the disk the map, the tile state and the cells the cache
lacks will take against the free disk above the reserve: ResourceError
(exit 4) with the numbers. ``years``: every embedding year the map reads
(``maps.context_inputs.context_years``), each counted.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError, DataError, ResourceError
from ..base.files import atomic_path, write_text_atomic
from ..base.jobs import current
from ..base.machine import available_memory_gb
from ..catalog.alphaearth_reader import AlphaEarthReader
from ..data.attribution import embedding_record
from ..data.context import CellGrid, ContextSources, context_frame, sources_from_record
from ..data.embedding_cache import EmbeddingCache, source_of
from ..geo.area import Grid
from ..methods.models import CONFIDENCE_COLUMNS, OUTPUT_COLUMNS, predict_outputs
from .context_inputs import embedding_part
from .geotiff import NODATA, TYPE_NODATA, type_colours, write_band_raster, write_class_raster
from .limits import limit_tags, structure_limits
from .model_file import TrainedModel
from .predict import log_model, memory_gb, structure_record
from .tiles import TILE_CELLS, Tile, area_tiles

COMMAND = "map predict"  # the command whose units the tiles are (base.jobs)
TILES_FOLDER = "tiles"  # <run>/tiles/<tile>.parquet: the predictions of each tile done
GAP_SHARE = 0.01  # a source missing on this share of the cells inside, or more, is named in a warning
SOURCE_NAMES = {"ae_": "AlphaEarth", "te_": "TESSERA"}
GB = 1e9
EMBEDDING_BYTES = 4 * (64 + 128) + 16  # one cached cell: the float32 means of both sources and its key
OVERVIEW_SHARE = 4.0 / 3.0  # a raster with overviews takes about this much of its full-resolution size


@dataclass
class AreaMap:
    """A structure map of a study area: its file, and how its tiles were made."""

    path: Path
    tiles: int
    tile_km: float
    read: int = 0
    cached: int = 0
    resumed: int = 0
    predicted: int = 0
    warnings: list[str] = field(default_factory=list)

    def tiles_line(self) -> str:
        """The summary line of the tiles: how many, and how their embeddings came."""
        return (f"{self.tiles} tile(s) of {self.tile_km:g} km: {self.read} read, {self.cached} from the embedding "
                f"cache, {self.resumed} kept from an earlier run")


def product_bands(model: TrainedModel) -> list[str]:
    """The bands of a model's structure map: cover, height, shrub and type, then the band widths when it has them."""
    return [*OUTPUT_COLUMNS, *(CONFIDENCE_COLUMNS if model.bands is not None else ())]


def _bounds(rows: np.ndarray, cols: np.ndarray) -> tuple[int, int, int, int]:
    """The first row and column, and the row and column after the last, of some cells."""
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def _read_grid(grid: Grid, rows: np.ndarray, cols: np.ndarray) -> Grid:
    """The part of ``grid`` that a read for these cells covers: the box around them."""
    row0, col0, row1, col1 = _bounds(rows, cols)
    return Grid(grid.left + col0 * grid.cell_m, grid.top - row0 * grid.cell_m, row1 - row0, col1 - col0, grid.crs,
                grid.cell_m)


def _lattice(grid: Grid, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells of ``grid`` as indices of the cell lattice of its CRS, the keys of the embedding cache."""
    return round(-grid.top / grid.cell_m) + rows, round(grid.left / grid.cell_m) + cols


def _uncached(cache: EmbeddingCache | None, grid: Grid, year: int, tile: Tile, rows: np.ndarray,
              cols: np.ndarray) -> int:
    """How many of a tile's cells inside the area the cache lacks in some source (all of them without a cache).

    A tile with none lacking is served whole and read nothing; any other is
    read in full, as ``EmbeddingCache.read`` decides. Every source is asked,
    whatever the model's inputs (not known before a model is trained in the
    run), so a model of one source may have a tile counted as read that the
    cache serves, never the other way.
    """
    if cache is None:
        return int(rows.size)
    return int(cache.missing(grid.crs, year, tile.name, *_lattice(grid, rows, cols)).sum())


def _tile_file(folder: Path, tile: Tile) -> Path:
    return folder / TILES_FOLDER / f"{tile.name}.parquet"


def preflight(
    grid: Grid,
    mask: np.ndarray,
    tiles: Sequence[Tile],
    *,
    year: int,
    output: Path,
    cache: EmbeddingCache | None,
    reserve_gb: float,
    free_memory: Callable[[], float | None] | None = None,
    usage: Callable[[str], Any] | None = None,
    years: Sequence[int] = (),
) -> None:
    """Refuse a map that does not fit, before anything is read (ResourceError, exit 4, with the numbers).

    Memory: the largest tile still to read, one the cache lacks any of its
    cells inside the area of (``maps.predict.memory_gb`` of the box of its
    cells), plus the area's bands at 40 m, against the memory free
    (``free_memory``, by default ``base.machine.available_memory_gb``; no check
    when it is unknown). Disk, per drive: the map and its types raster with
    overviews (as if uncompressed), the tile state in the run folder and the
    cells the cache lacks, which the reads add to it, against the free disk
    (``usage``, by default ``shutil.disk_usage``) above ``reserve_gb``.
    """
    from ..catalog.budget import Budget  # noqa: PLC0415

    bands = len(OUTPUT_COLUMNS) + len(CONFIDENCE_COLUMNS)  # the most a map has
    to_read: list[tuple[np.ndarray, np.ndarray]] = []  # the cells inside of each tile to read
    uncached = 0
    for tile in tiles:
        rows, cols = tile.inside(mask)
        lacking = sum(_uncached(cache, grid, when, tile, rows, cols) for when in (years or [year]))
        if lacking:
            to_read.append((rows, cols))
            uncached += lacking
    tile_gb = max((memory_gb(_read_grid(grid, rows, cols)) for rows, cols in to_read), default=0.0)
    mosaic_gb = grid.rows * grid.cols * (4 * bands + 2) / GB
    free = (free_memory or available_memory_gb)()
    if to_read and free is not None and tile_gb + mosaic_gb > free:
        raise ResourceError(f"A tile needs {tile_gb + mosaic_gb:.1f} GB; {free:.1f} GB free: close other programs, "
                            "or map the area on a machine with more memory")
    needs: dict[str, list[Any]] = {}  # drive: [a folder on it, bytes]
    folder = current().folder
    for place, nbytes in (
        (output.parent, grid.rows * grid.cols * (4 * bands + 1) * OVERVIEW_SHARE),
        (folder, sum(tile.cells * (4 * bands + 8) for tile in tiles
                     if folder is not None and not _tile_file(folder, tile).is_file())),
        (None if cache is None else cache.root, uncached * EMBEDDING_BYTES),
    ):
        if place is not None:
            needs.setdefault(Budget.drive(place), [place, 0.0])[1] += nbytes
    budget = Budget(reserve_gb, usage)
    for place, nbytes in needs.values():
        budget.require(place, nbytes)


def _gaps(embeddings: Any, features: Sequence[str]) -> dict[str, int]:
    """Per source of the model's inputs, the cells with none of its values."""
    found = {}
    for prefix in SOURCE_NAMES:
        columns = [name for name in features if name.startswith(prefix)]
        if columns:
            found[prefix] = int(np.isnan(embeddings[columns].to_numpy(dtype=float)).all(axis=1).sum())
    return found


def _tile_embeddings(grid: Grid, year: int, tile: Tile, rows: np.ndarray, cols: np.ndarray,
                     features: Sequence[str], cache: EmbeddingCache | None) -> tuple[Any, bool]:
    """The embeddings of a tile's cells inside the area, in their order, and whether the cache gave them."""
    from ..data.embeddings import embedding_table  # noqa: PLC0415

    lattice_rows, lattice_cols = _lattice(grid, rows, cols)
    if cache is not None:
        found = cache.read(grid.crs, year, tile.name, lattice_rows, lattice_cols, features)
        if found is not None:
            return found, True
    read = _read_grid(grid, rows, cols)
    row0, col0, _row1, _col1 = _bounds(rows, cols)
    table = embedding_table(rows - row0, cols - col0, left=read.left, top=read.top, n_rows=read.rows,
                            n_cols=read.cols, year=year, crs=grid.crs, cell_m=grid.cell_m)
    lacking = [name for name in features if name not in table.columns]
    if lacking:
        raise DataError(f"the embeddings lack {len(lacking)} column(s) the model was trained on")
    if cache is not None and all(source_of(str(name)) for name in features):
        cache.write(grid.crs, year, tile.name, lattice_rows, lattice_cols, table)
    return table, False


def _tile_inputs(model: TrainedModel, sources: ContextSources | None, grid: Grid, year: int, tile: Tile,
                 rows: np.ndarray, cols: np.ndarray, cache: EmbeddingCache | None) -> tuple[Any, bool]:
    """The inputs of a tile's cells inside the area, in their order, and whether the cache gave the year's.

    Without context inputs, the embeddings (``_tile_embeddings``); with them,
    the embeddings of the cells and of the ring around them are read once
    for the year, each other year once for the cells, and a year the sources
    lack is NaN (unusable in the yearly block).
    """
    context = getattr(model, "context", None)
    features = list(model.features)
    if not context:
        return _tile_embeddings(grid, year, tile, rows, cols, features, cache)
    import pandas as pd  # noqa: PLC0415

    embedding = embedding_part(features)
    if "ctx" in context["blocks"]:  # the cells and the ring of one cell around them
        ring = np.unique(np.column_stack([(rows[:, None] + np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1])).ravel(),
                                          (cols[:, None] + np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1])).ravel()]), axis=0)
        first_rows, first_cols = ring[:, 0], ring[:, 1]
    else:
        first_rows, first_cols = rows, cols
    year_table, cached = _tile_embeddings(grid, year, tile, first_rows, first_cols, embedding, cache)
    known = {year: ({(int(a), int(b)): i for i, (a, b) in enumerate(zip(first_rows, first_cols, strict=True))},
                    year_table[embedding].to_numpy(np.float32))}

    def read(when: int, r: np.ndarray, c: np.ndarray) -> Any:
        if when not in known:
            try:
                table, _ = _tile_embeddings(grid, when, tile, rows, cols, embedding, cache)
                values = table[embedding].to_numpy(np.float32)
            except (DataError, ConfigError):  # a year the sources do not have
                values = np.full((len(rows), len(embedding)), np.nan, dtype=np.float32)
            known[when] = ({(int(a), int(b)): i for i, (a, b) in enumerate(zip(rows, cols, strict=True))}, values)
        index, values = known[when]
        at = np.array([index.get((int(a), int(b)), -1) for a, b in zip(r, c, strict=True)], dtype=np.int64)
        out = np.full((len(r), len(embedding)), np.nan, dtype=np.float32)
        out[at >= 0] = values[at[at >= 0]]
        return pd.DataFrame(out, columns=embedding)

    own = read(year, rows, cols)
    extra = context_frame(context["blocks"], sources_from_record(context, sources),
                          CellGrid(grid.crs, grid.left, grid.top, grid.cell_m), rows, cols, year, read, embedding)
    return pd.concat([own, extra], axis=1)[features], cached


def _resumed(folder: Path, tile: Tile, rows: np.ndarray, cols: np.ndarray,
             bands: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, int]] | None:
    """The predictions of a tile an earlier run finished, when its state and file hold these cells."""
    import pandas as pd  # noqa: PLC0415

    record = current().finished(COMMAND, f"tile {tile.name}")
    path = _tile_file(folder, tile)
    if record is None or list(record.get("outputs", {})) != [str(path)]:
        return None
    frame = pd.read_parquet(path)
    if not (np.array_equal(frame["row"].to_numpy(), rows) and np.array_equal(frame["col"].to_numpy(), cols)
            and all(band in frame.columns for band in bands)):
        return None
    gaps = record.get("result", {}).get("gaps", {})
    return {band: frame[band].to_numpy(dtype=np.float32) for band in bands}, {str(k): int(v) for k, v in gaps.items()}


def _finish_tile(folder: Path, tile: Tile, rows: np.ndarray, cols: np.ndarray, values: Mapping[str, np.ndarray],
                 gaps: Mapping[str, int], cached: bool) -> None:
    """Keep a tile's predictions in the run folder and mark it done."""
    import pandas as pd  # noqa: PLC0415

    path = _tile_file(folder, tile)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"row": rows.astype(np.int32), "col": cols.astype(np.int32), **values})
    with atomic_path(path) as part:
        frame.to_parquet(part, index=False)
    current().finish(COMMAND, f"tile {tile.name}", [path],
                     result={"cells": int(rows.size), "gaps": dict(gaps), "cached": cached})


def _map_tiles(model: TrainedModel, grid: Grid, mask: np.ndarray, year: int, tiles: Sequence[Tile],
               bands: Sequence[str], cache: EmbeddingCache | None, made: AreaMap, log: Callable[[str], None],
               sources: ContextSources | None = None) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    """Every tile read or resumed, predicted and laid into the grids of the bands and of the types."""
    job = current()
    grids = {band: np.full((grid.rows, grid.cols), NODATA, dtype=np.float32) for band in bands}
    types = np.full((grid.rows, grid.cols), TYPE_NODATA, dtype=np.uint8)
    gaps: dict[str, int] = {}
    features = list(model.features)
    for done, tile in enumerate(tiles):
        job.progress("tiles", done, len(tiles), f"tile {tile.name}: {tile.cells} cells")
        rows, cols = tile.inside(mask)
        kept = _resumed(job.folder, tile, rows, cols, bands) if job.folder is not None else None
        if kept is not None:
            values, tile_gaps = kept
            made.resumed += 1
        else:
            embeddings, cached = _tile_inputs(model, sources, grid, year, tile, rows, cols, cache)
            tile_gaps = _gaps(embeddings, features)
            predictions = predict_outputs(model.models, embeddings, features, bands=model.bands)
            values = {band: predictions[band].to_numpy(dtype=np.float32) for band in bands}
            del embeddings, predictions
            made.cached += int(cached)
            made.read += int(not cached)
            if job.folder is not None:
                _finish_tile(job.folder, tile, rows, cols, values, tile_gaps, cached)
        for band in bands:
            grids[band][rows, cols] = np.where(np.isfinite(values[band]), values[band], np.float32(NODATA))
        stype = values["stype"]
        valid = np.isfinite(stype)
        types[rows[valid], cols[valid]] = stype[valid].astype(np.uint8)
        made.predicted += int(np.isfinite(values["cover"]).sum())
        for prefix, count in tile_gaps.items():
            gaps[prefix] = gaps.get(prefix, 0) + count
    job.progress("tiles", len(tiles), len(tiles), "every tile done")
    log(made.tiles_line())
    return grids, types, gaps


def predict_area(
    model: TrainedModel,
    grid: Grid,
    mask: np.ndarray,
    year: int,
    output: str | Path,
    *,
    area: Mapping[str, Any],
    test: Mapping[str, Any] | None = None,
    model_file: str | None = None,
    log: Callable[[str], None] = print,
    cache: EmbeddingCache | None = None,
    tile_cells: int = TILE_CELLS,
    sources: ContextSources | None = None,
) -> AreaMap:
    """Map the cells of a study area (``mask`` True) for ``year``, tile by tile (see the module).

    ``area`` is the area's record (``geo.area.area_record``), ``test`` the
    model's unseen-landscape test (None when it has none), ``cache`` the
    embedding cache (None: every tile is read), ``sources`` those of a model
    with context inputs (None: the ones it was trained with).
    """
    from rasterio.transform import Affine  # noqa: PLC0415

    if mask.shape != (grid.rows, grid.cols):
        raise ConfigError(f"the area mask is {mask.shape}, the grid {grid.rows} x {grid.cols}")
    log_model(model, log)
    tiles = area_tiles(grid, mask, tile_cells)
    inside = int(mask.sum())
    largest = max((memory_gb(_read_grid(grid, *tile.inside(mask))) for tile in tiles), default=0.0)
    log(f"{inside} cells inside the area in {len(tiles)} tile(s) of {tile_cells} x {tile_cells} cells, year {year}; "
        f"about {largest:.1f} GB of memory per tile")
    made = AreaMap(Path(output), len(tiles), tile_cells * grid.cell_m / 1000.0)
    bands = product_bands(model)
    # the tiles share one AlphaEarth reader: the header index of a zone is read once, a byte fetched once
    with AlphaEarthReader(None if cache is None else cache.cog_folder()):
        grids, types, gaps = _map_tiles(model, grid, mask, year, tiles, bands, cache, made, log, sources)
    for prefix, count in gaps.items():
        if inside and count / inside >= GAP_SHARE:
            made.warnings.append(f"{SOURCE_NAMES[prefix]} has no {year} data here: {count / inside:.0%} of cells have "
                                 "no input and are NoData")
    limits = structure_limits(test)
    transform = Affine(grid.cell_m, 0.0, grid.left, 0.0, -grid.cell_m, grid.top)
    written = write_band_raster(grids, output, transform=transform, crs=grid.crs, tags=limit_tags(limits))
    del grids
    type_names = model.type_names()
    typology = model.typology_id()
    types_path = write_class_raster(
        types, written.with_name(written.stem + "_types.tif"), transform=transform, crs=grid.crs,
        colours=type_colours(type_names), description="structure type", class_names=type_names,
        tags={**({"TYPOLOGY": typology} if typology else {}), **limit_tags(limits)}, tiled=True,
    )
    head = {"area": dict(area), "year": year, "crs": grid.crs}
    context = getattr(model, "context", None)
    used = sources_from_record(context, sources) if context else None
    tail = {"cells_outside_area": int(mask.size - inside), "model_file": model_file,
            "context": None if used is None else {
                "blocks": list(context["blocks"]),  # type: ignore[index]
                "forest": None if used.forest is None else str(used.forest.path), "burned": used.burned,
                "dem": used.dem},
            "embeddings": embedding_record(model.features), "limits": limits, "test": dict(test) if test else None}
    sidecar = structure_record(model, head, predicted=made.predicted, missing=inside - made.predicted,
                               types_raster=types_path.name, type_names=type_names, tail=tail)
    write_text_atomic(written.with_suffix(".json"), json.dumps(sidecar, indent=2))
    log(f"wrote {written}")
    return made


__all__ = ["COMMAND", "GAP_SHARE", "TILES_FOLDER", "AreaMap", "predict_area", "preflight", "product_bands"]
