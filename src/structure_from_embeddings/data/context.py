"""The context inputs of a model: what the surroundings and the history of a cell add to its embeddings.

These are the inputs of the model the study retained (``docs/RESULTS.md``),
built the same way for the cells of a training landscape and for the cells
of a map, so that a model reads in a map what it was trained on. Each block
adds named columns beside the embedding columns (``context_columns``):

- ``ctx``: the mean of the embeddings of the 8 neighbouring cells, over those
  with every value (``nb_<column>``); a cell with none takes its own;
- ``type``: the forest type, one column per type of ``FOREST_TYPES``
  (``ft_<type>``), 1 for the type of the dominant polygon of a forest layer
  through its mapping table (``data.forest``), all 0 outside forest;
- ``fire``: the fire history before the year (``FIRE_COLUMNS``) from
  burned-area layers (``fire_features``): years since the last fire (60 when
  none), number of fires and the largest share burned in the last 10 and
  20 years, a cell burned in a year when at least half of it burned;
- ``terrain``: mean elevation, slope, northness and eastness of the cell
  (``TERRAIN_COLUMNS``), from a DEM (``data.dem``) resampled to 10 m pixels;
- ``years``: the embeddings of the year and of the 8 years before it, back to
  2017: ``y<p>_<column>`` holds the year ``year - p`` (p = 0 to 8) and
  ``yok<p>`` is 1 when that year has every value, else its values are 0.
  Years after the year never enter. Only a family that reads sequences
  (``temporal``) takes this block; it finds it by these names.

The study's terrain came from the 2 m LiDAR terrain model of each landscape;
a map has no LiDAR, so here the terrain of the training cells and of the
mapped cells comes from one DEM, the Copernicus DEM GLO-30 unless another is
given. Burned areas are a vector layer with a year field, or a folder of the
ICNF layers of Portugal (``data.burned``).

``CellGrid`` places cells (rows down, columns right from a corner) in a CRS;
an ``EmbeddingReader`` gives the embeddings of any cells of a grid for a
year, NaN where there are none. ``landscape_reader`` reads those of a built
landscape: its table for its year, the grids kept in its folder for the
others (``embeddings_10m_<year>.npz``, read and kept on first use; a year
the sources lack is noted in ``missing_<year>.txt``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import ConfigError, DataError
from ..base.manifest import sha256_file
from ..base.portable import is_absolute_path, portable_path, shipped_path
from ..geo.grid import CELL_SIZE_M
from .dem import COPERNICUS, check_dem, dem_record, read_dem
from .landcover import TERRAIN_COLUMNS, terrain_features

BLOCKS = ("ctx", "type", "fire", "terrain", "years")
STUDY = "study"  # every block: the inputs of the retained model
BLOCK_WORDS = {"ctx": "neighbourhood", "type": "forest type", "fire": "fire history", "terrain": "terrain",
               "years": "yearly embeddings"}
FOREST_TYPES = ("diverse", "cork_oak", "deciduous_oak", "maritime_pine", "eucalypt", "acacia")
FIRE_COLUMNS = ("fire_years_since", "fire_count", "fire_share_10y", "fire_share_20y")
FIRE_PERIODS = {"burned_1975_1989": 1982, "burned_1990_1999": 1995, "burned_2000_2008": 2004}
BURNED_SHARE = 0.5  # a cell burned in a year when at least this share of it burned
NO_FIRE_YEARS = 60.0
POSITIONS = 9  # the year and the 8 before it (2017-2025 in the study)
TERRAIN_PIXEL_M = 10.0
MISSING_YEAR = "missing_{year}.txt"
YEAR_FILE = "embeddings_10m_{year}.npz"

EmbeddingReader = Callable[[int, np.ndarray, np.ndarray], pd.DataFrame]  # (year, rows, cols) -> embedding columns


@dataclass(frozen=True)
class ForestSource:
    """A forest-type layer: the file, its layer, its field and the mapping table of field values to types."""

    path: Path
    layer: str
    field: str
    table: Path


@dataclass(frozen=True)
class ContextSources:
    """Where the context blocks come from: the forest layer, the burned areas and the DEM."""

    forest: ForestSource | None = None
    burned: str | None = None
    burned_field: str | None = None
    dem: str = COPERNICUS


@dataclass(frozen=True)
class CellGrid:
    """A lattice of square cells in a projected CRS: the corner (left, top) of cell row 0, column 0."""

    crs: str
    left: float
    top: float
    cell_m: float = CELL_SIZE_M

    def box(self, rows: np.ndarray, cols: np.ndarray, margin: int = 0) -> tuple[CellGrid, int, int, np.ndarray,
                                                                                 np.ndarray]:
        """The grid of the box around some cells (``margin`` cells wider), its size and the cells in it."""
        row0, col0 = int(rows.min()) - margin, int(cols.min()) - margin
        n_rows, n_cols = int(rows.max()) + margin + 1 - row0, int(cols.max()) + margin + 1 - col0
        sub = replace(self, left=self.left + col0 * self.cell_m, top=self.top - row0 * self.cell_m)
        return sub, n_rows, n_cols, rows - row0, cols - col0


# ---------------------------------------------------------------- blocks and columns

def parse_blocks(text: str | Sequence[str] | None) -> tuple[str, ...]:
    """The blocks named in a comma list (``study`` for every block; empty: none), in the order of ``BLOCKS``."""
    names = [t.strip().lower() for t in (text.split(",") if isinstance(text, str) else (text or [])) if t.strip()]
    if STUDY in names:
        names = [*BLOCKS, *[n for n in names if n != STUDY]]
    unknown = [n for n in names if n not in BLOCKS]
    if unknown:
        raise ConfigError(f"unknown input block {unknown[0]!r}: choose {STUDY} or a comma list of {', '.join(BLOCKS)}")
    return tuple(b for b in BLOCKS if b in names)


def block_columns(block: str, embedding: Sequence[str]) -> list[str]:
    """The columns a block adds for a model on the ``embedding`` columns."""
    if block == "ctx":
        return [f"nb_{c}" for c in embedding]
    if block == "type":
        return [f"ft_{t}" for t in FOREST_TYPES]
    if block == "fire":
        return list(FIRE_COLUMNS)
    if block == "terrain":
        return list(TERRAIN_COLUMNS)
    if block == "years":
        return [*(f"y{p}_{c}" for p in range(POSITIONS) for c in embedding), *(f"yok{p}" for p in range(POSITIONS))]
    raise ConfigError(f"unknown input block {block!r}")


def context_columns(blocks: Sequence[str], embedding: Sequence[str]) -> list[str]:
    """Every column the blocks add, block after block in the order of ``BLOCKS``."""
    return [c for b in parse_blocks(list(blocks)) for c in block_columns(b, embedding)]


def known_columns(embedding: Sequence[str]) -> set[str]:
    """Every column some block adds for a model on the ``embedding`` columns."""
    return set(context_columns(BLOCKS, embedding))


def check_sources(blocks: Sequence[str], sources: ContextSources) -> None:
    """ConfigError naming what a block lacks: a forest layer for ``type``, burned areas for ``fire``."""
    if "type" in blocks and sources.forest is None:
        raise ConfigError("the forest-type inputs need a forest layer and its mapping table (--forest)")
    if "fire" in blocks and not sources.burned:
        raise ConfigError("the fire-history inputs need burned-area layers (--burned)")
    if "fire" in blocks and sources.burned and not Path(sources.burned).exists():
        raise ConfigError(f"burned areas not found: {sources.burned}")
    if "terrain" in blocks:
        check_dem(sources.dem)


def context_record(blocks: Sequence[str], sources: ContextSources) -> dict[str, Any] | None:
    """What a model records of its context inputs (None without any): the blocks and their sources."""
    blocks = parse_blocks(list(blocks))
    if not blocks:
        return None
    forest = sources.forest if "type" in blocks else None
    return {
        "blocks": list(blocks),
        "positions": POSITIONS if "years" in blocks else None,
        "forest": None if forest is None else {"path": str(forest.path), "layer": forest.layer, "field": forest.field,
                                               "table": str(forest.table), "table_sha256": sha256_file(forest.table)},
        "burned": {"path": str(sources.burned), "field": sources.burned_field} if "fire" in blocks else None,
        "dem": dem_record(sources.dem) if "terrain" in blocks else None,
        "rules": {"burned_share": BURNED_SHARE, "no_fire_years": NO_FIRE_YEARS, "terrain_pixel_m": TERRAIN_PIXEL_M},
    }


def sources_from_record(record: Mapping[str, Any] | None, given: ContextSources | None = None) -> ContextSources:
    """The sources of a model's context: those given where given, else those it was trained with.

    A model folder names its sources without the folders of the computer that trained it
    (``base.portable``): a table of the package is found again in this installation, and any other source
    the model reads has to be given (ConfigError naming it). A record of an earlier version, with absolute
    paths, still serves where those paths exist.
    """
    record = record or {}
    blocks = record.get("blocks") or ()
    given = given or ContextSources(dem="")
    forest = given.forest
    if forest is None and record.get("forest"):
        f = record["forest"]
        table = shipped_path(f["table"]) or Path(f["table"])
        if "type" in blocks and not (is_absolute_path(str(f["path"])) and table.is_absolute()):
            raise ConfigError(f"this model reads the forest type from {portable_path(f['path'])} (layer {f['layer']}, "
                              f"field {f['field']}, table {portable_path(f['table'])}): give that layer again "
                              "(--forest, and --forest-table for a table of your own)")
        forest = ForestSource(Path(f["path"]), str(f["layer"]), str(f["field"]), table)
    burned, field = given.burned, given.burned_field
    if not burned and record.get("burned"):
        burned, field = record["burned"]["path"], field or record["burned"].get("field")
        if "fire" in blocks and not is_absolute_path(str(burned)):
            raise ConfigError(f"this model reads the fire history from {burned}: give those burned areas again "
                              "(--burned)")
    dem = given.dem or (record.get("dem") or {}).get("source") or COPERNICUS
    if "terrain" in blocks and dem != COPERNICUS and not given.dem and not is_absolute_path(dem):
        raise ConfigError(f"this model reads the terrain from {dem}: give that terrain model again (--dem)")
    return ContextSources(forest, burned, field, dem)


def source_warnings(record: Mapping[str, Any] | None, sources: ContextSources) -> list[str]:
    """A warning when the forest-type table given in place of a model's is not the same file (its sha256).

    The layers themselves carry no sha256 in the record (a national layer is large): a forest layer or
    burned areas given again are taken as the ones the model was trained with.
    """
    record = record or {}
    forest = record.get("forest")
    if "type" not in (record.get("blocks") or ()) or not forest or sources.forest is None:
        return []
    table = sources.forest.table
    if forest.get("table_sha256") and table.is_file() and sha256_file(table) != forest["table_sha256"]:
        return [f"the forest-type table {table.name} is not the one the model was trained with "
                f"({portable_path(forest['table'])}): its forest-type inputs may differ"]
    return []


# ---------------------------------------------------------------- the blocks

def neighbourhood(e: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Mean of the 8 neighbours of each cell (3 x 3 without the cell), over those present; NaN when none is.

    A cell is present when every value of its row of ``e`` is finite.
    """
    r, c = np.asarray(r) - int(np.min(r)), np.asarray(c) - int(np.min(c))
    rows, cols = int(r.max()) + 1, int(c.max()) + 1
    present = np.isfinite(e).all(axis=1)
    grid = np.zeros((rows + 2, cols + 2, e.shape[1]), np.float32)
    count = np.zeros((rows + 2, cols + 2), np.float32)
    grid[r[present] + 1, c[present] + 1], count[r[present] + 1, c[present] + 1] = e[present], 1.0
    total, n = np.zeros_like(grid), np.zeros_like(count)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                total += np.roll(grid, (dr, dc), axis=(0, 1))
                n += np.roll(count, (dr, dc), axis=(0, 1))
    ctx = (total / np.maximum(n, 1.0)[..., None])[r + 1, c + 1]
    ctx[n[r + 1, c + 1] == 0] = np.nan
    result: np.ndarray = ctx.astype(np.float32)
    return result


def neighbour_means(read: EmbeddingReader, year: int, rows: np.ndarray, cols: np.ndarray,
                    embedding: Sequence[str]) -> pd.DataFrame:
    """The ``ctx`` block of some cells: the embeddings of them and their neighbours read at once."""
    offsets = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    every = np.unique(np.column_stack([np.repeat(rows, 9) + np.tile(offsets[:, 0], len(rows)),
                                       np.repeat(cols, 9) + np.tile(offsets[:, 1], len(cols))]), axis=0)
    values = read(year, every[:, 0], every[:, 1])[list(embedding)].to_numpy(np.float32)
    means = neighbourhood(values, every[:, 0], every[:, 1])
    lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(every)}
    index = np.array([lookup[(int(a), int(b))] for a, b in zip(rows, cols, strict=True)], dtype=np.int64)
    out = means[index]
    alone = ~np.isfinite(out).all(axis=1)
    out[alone] = values[index][alone]  # no neighbour with values: the cell's own embeddings
    return pd.DataFrame(out, columns=[f"nb_{c}" for c in embedding])


def forest_block(source: ForestSource, grid: CellGrid, rows: np.ndarray, cols: np.ndarray) -> pd.DataFrame:
    """The ``type`` block: 1 in the column of the forest type of each cell, all 0 outside forest."""
    from .forest import NOT_A_FOREST_TYPE, dominant_values, read_table  # noqa: PLC0415

    table = read_table(source.table, allowed=FOREST_TYPES).types
    sub, n_rows, n_cols, r, c = grid.box(rows, cols)
    try:
        values = dominant_values(source.path, layer=source.layer, field_name=source.field, left=sub.left, top=sub.top,
                                 n_rows=n_rows, n_cols=n_cols, cell_m=sub.cell_m, crs=sub.crs)[r, c]
    except DataError:  # no polygon of the layer here: no cell is forest
        values = np.full(len(rows), "", dtype=object)
    kinds = np.array([table.get(str(v), NOT_A_FOREST_TYPE) for v in values], dtype=object)
    return pd.DataFrame({f"ft_{t}": (kinds == t).astype(np.float32) for t in FOREST_TYPES})


def period_year(column: str) -> int:
    """The year a ``burned_<period>`` column stands for: the middle of an ICNF period, else its year."""
    return FIRE_PERIODS.get(column) or int(column.split("_")[1])


def fire_features(burned: pd.DataFrame, survey: int) -> pd.DataFrame:
    """Years since the last fire, number of fires and the largest burned share of the last 10 and 20 years.

    Only the years before the survey enter (the survey year itself is left
    out: whether its fire came before or after the flight is not known); a
    cell burned in a year when at least ``BURNED_SHARE`` of it burned. No fire:
    60 years since the last one. ``burned`` has one ``burned_<period>`` column
    per layer, and ``cell_id`` is carried over when it has one.
    """
    years = dict(FIRE_PERIODS)
    years.update({c: int(c.split("_")[1]) for c in burned.columns if c.startswith("burned_") and c not in FIRE_PERIODS})
    cols = [c for c, y in years.items() if c in burned.columns and y < survey]
    share = burned[cols].to_numpy(dtype=float)
    when = np.array([years[c] for c in cols], dtype=float)
    hit = share >= BURNED_SHARE
    last = np.where(hit, when[None, :], -np.inf).max(axis=1, initial=-np.inf)
    out = {"cell_id": burned["cell_id"].to_numpy()} if "cell_id" in burned.columns else {}
    out.update({"fire_years_since": np.where(np.isfinite(last), survey - last, NO_FIRE_YEARS),
                "fire_count": hit.sum(axis=1).astype(float),
                "fire_share_10y": share[:, when >= survey - 10].max(axis=1, initial=0.0),
                "fire_share_20y": share[:, when >= survey - 20].max(axis=1, initial=0.0)})
    return pd.DataFrame(out)


@lru_cache(maxsize=2)
def _burned_layers(path: str, field: str | None, stamp: float) -> dict[str, Any]:
    from ..base.optional import require  # noqa: PLC0415

    source = Path(path)
    if source.is_dir():  # the ICNF layers of Portugal, one zipped shapefile per period
        from .burned import load_layers  # noqa: PLC0415

        return load_layers(source)
    if not field:
        raise ConfigError(f"the burned areas {path} need the field that holds the year of each fire (--burned-field)")
    pyogrio = require("pyogrio", extra="geo", feature="the burned-area layers")
    frame = pyogrio.read_dataframe(path, columns=[field])
    if field not in frame.columns:
        raise ConfigError(f"Field {field} not found in {path}")
    years = pd.to_numeric(frame[field], errors="coerce")
    if frame.crs is None:
        raise ConfigError(f"{path} has no coordinate system: define one, then run again")
    return {str(int(y)): frame[years == y] for y in sorted(years.dropna().unique())}


def burned_layers(path: str, field: str | None = None) -> dict[str, Any]:
    """The burned-area polygons by period: the ICNF layers of a folder, or a vector file split by its year field."""
    return _burned_layers(str(path), field, Path(path).stat().st_mtime)


def fire_block(sources: ContextSources, grid: CellGrid, rows: np.ndarray, cols: np.ndarray, year: int) -> pd.DataFrame:
    """The ``fire`` block of some cells for ``year``: their history before it (``fire_features``)."""
    from rasterio.warp import transform_bounds  # noqa: PLC0415

    from .burned import burned_fractions  # noqa: PLC0415

    if not sources.burned:
        raise ConfigError("the fire-history inputs need burned-area layers (--burned)")
    sub, n_rows, n_cols, r, c = grid.box(rows, cols)
    bounds = (sub.left, sub.top - n_rows * sub.cell_m, sub.left + n_cols * sub.cell_m, sub.top)
    layers = {}
    for period, frame in burned_layers(sources.burned, sources.burned_field).items():
        if period_year(f"burned_{period}") >= year:
            continue
        west, south, east, north = transform_bounds(sub.crs, frame.crs, *bounds, densify_pts=21)
        near = frame.cx[west:east, south:north]
        layers[period] = near.to_crs(sub.crs)
    shares = burned_fractions(layers, r, c, left=sub.left, top=sub.top, n_rows=n_rows, n_cols=n_cols,
                              cell_m=sub.cell_m) if layers else pd.DataFrame(index=range(len(rows)))
    return fire_features(shares, int(year))[list(FIRE_COLUMNS)].astype(np.float32)


def terrain_block(dem: str, grid: CellGrid, rows: np.ndarray, cols: np.ndarray) -> pd.DataFrame:
    """The ``terrain`` block: the DEM on 10 m pixels over the cells and a margin of one cell, then per cell."""
    sub, n_rows, n_cols, r, c = grid.box(rows, cols, margin=1)
    factor = round(sub.cell_m / TERRAIN_PIXEL_M)
    elevation = read_dem(dem, left=sub.left, top=sub.top, rows=n_rows * factor, cols=n_cols * factor,
                         pixel_m=TERRAIN_PIXEL_M, crs=sub.crs)
    import warnings  # noqa: PLC0415

    with warnings.catch_warnings():  # a cell all of NaN (the sea) is NaN, not a warning
        warnings.simplefilter("ignore", category=RuntimeWarning)
        table = terrain_features(elevation.astype(np.float64), r, c, pixel_m=TERRAIN_PIXEL_M, cell_m=sub.cell_m)
    return table[list(TERRAIN_COLUMNS)].astype(np.float32)


def years_block(read: EmbeddingReader, year: int, rows: np.ndarray, cols: np.ndarray,
                embedding: Sequence[str]) -> pd.DataFrame:
    """The ``years`` block: the embeddings of ``year - p`` (p = 0..8, back to 2017), 0 and unusable where missing."""
    width = len(embedding)
    values = np.zeros((len(rows), POSITIONS * width), dtype=np.float32)
    ok = np.zeros((len(rows), POSITIONS), dtype=np.float32)
    for p in range(POSITIONS):
        when = int(year) - p
        if when not in EMBEDDING_YEARS:
            continue
        found = read(when, rows, cols)[list(embedding)].to_numpy(np.float32)
        usable = np.isfinite(found).all(axis=1)
        values[usable, p * width:(p + 1) * width] = found[usable]
        ok[:, p] = usable
    return pd.DataFrame(np.hstack([values, ok]), columns=block_columns("years", embedding))


def context_frame(
    blocks: Sequence[str],
    sources: ContextSources,
    grid: CellGrid,
    rows: np.ndarray,
    cols: np.ndarray,
    year: int,
    read: EmbeddingReader,
    embedding: Sequence[str],
) -> pd.DataFrame:
    """Every column of the blocks for the cells at ``rows``, ``cols`` of ``grid`` in ``year``, in their order."""
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    parts = []
    for block in parse_blocks(list(blocks)):
        if block == "ctx":
            parts.append(neighbour_means(read, year, rows, cols, embedding))
        elif block == "type":
            if sources.forest is None:
                raise ConfigError("the forest-type inputs need a forest layer and its mapping table (--forest)")
            parts.append(forest_block(sources.forest, grid, rows, cols))
        elif block == "fire":
            parts.append(fire_block(sources, grid, rows, cols, year))
        elif block == "terrain":
            parts.append(terrain_block(sources.dem, grid, rows, cols))
        else:
            parts.append(years_block(read, year, rows, cols, embedding))
    if not parts:
        return pd.DataFrame(index=range(len(rows)))
    return pd.concat([p.reset_index(drop=True) for p in parts], axis=1)


# ---------------------------------------------------------------- built landscapes

def landscape_grid(cells: pd.DataFrame, crs: str, cell_m: float = CELL_SIZE_M) -> CellGrid:
    """The grid of a landscape's table from its cell centres and indices (``x_center``, ``y_center``, ``row``,
    ``col``)."""
    left = float(np.median(cells["x_center"].to_numpy(float) - (cells["col"].to_numpy(float) + 0.5) * cell_m))
    top = float(np.median(cells["y_center"].to_numpy(float) + (cells["row"].to_numpy(float) + 0.5) * cell_m))
    return CellGrid(crs, round(left, 6), round(top, 6), cell_m)


def landscape_reader(folder: Path, cells: pd.DataFrame, year: int, grid: CellGrid, embedding: Sequence[str],
                     log: Callable[[str], None] = print) -> EmbeddingReader:
    """The embeddings of a built landscape's cells: its table for its own year (cells outside it: NaN), and for
    another year the grid of the table's box, kept in ``folder`` (``embeddings_10m_<year>.npz``) the first time
    it is read; a year the sources do not have is noted (``missing_<year>.txt``) and read as NaN."""
    from ..base.files import write_text_atomic  # noqa: PLC0415
    from .embedding_product import landscape_embeddings  # noqa: PLC0415

    r, c = cells["row"].to_numpy(np.int64), cells["col"].to_numpy(np.int64)
    n_rows, n_cols = int(r.max()) + 1, int(c.max()) + 1
    own = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(r, c, strict=True))}
    table = cells[list(embedding)].to_numpy(np.float32)
    years: dict[int, np.ndarray | None] = {}

    def year_values(when: int) -> np.ndarray | None:
        if when not in years:
            missing = folder / MISSING_YEAR.format(year=when)
            if missing.is_file():
                years[when] = None
            else:
                try:
                    found = landscape_embeddings(folder / YEAR_FILE.format(year=when), r, c, left=grid.left,
                                                 top=grid.top, n_rows=n_rows, n_cols=n_cols, year=when, crs=grid.crs)
                    years[when] = found[list(embedding)].to_numpy(np.float32)
                except (DataError, ConfigError) as exc:  # a year or a tile the sources do not have
                    write_text_atomic(missing, str(exc))
                    log(f"{folder.name}: no embeddings of {when} ({str(exc)[:100]})")
                    years[when] = None
        return years[when]

    def read(when: int, rows: np.ndarray, cols: np.ndarray) -> pd.DataFrame:
        source = table if when == year else year_values(when)
        out = np.full((len(rows), len(embedding)), np.nan, dtype=np.float32)
        if source is not None:
            index = np.array([own.get((int(a), int(b)), -1) for a, b in zip(rows, cols, strict=True)], dtype=np.int64)
            out[index >= 0] = source[index[index >= 0]]
        return pd.DataFrame(out, columns=list(embedding))

    return read


__all__ = [
    "BLOCKS",
    "BLOCK_WORDS",
    "BURNED_SHARE",
    "FIRE_COLUMNS",
    "FIRE_PERIODS",
    "FOREST_TYPES",
    "POSITIONS",
    "STUDY",
    "CellGrid",
    "ContextSources",
    "EmbeddingReader",
    "ForestSource",
    "block_columns",
    "burned_layers",
    "check_sources",
    "context_columns",
    "context_frame",
    "context_record",
    "fire_block",
    "fire_features",
    "forest_block",
    "known_columns",
    "landscape_grid",
    "landscape_reader",
    "neighbour_means",
    "neighbourhood",
    "parse_blocks",
    "period_year",
    "source_warnings",
    "sources_from_record",
    "terrain_block",
    "years_block",
]
