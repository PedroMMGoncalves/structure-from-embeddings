"""The map sheet of a test landscape: the predicted classes of its cells against those of airborne LiDAR.

The default map of ``sfe figures map-sheet --predictions`` and of ``sfe
figures hazard-maps``, drawn in the frame of ``figures.map_frame``:

- **A** (large): the classes of the predicted cover and height, half
  transparent over a multidirectional hillshade of the landscape's terrain
  model (``figures.terrain.relief``);
- **B**: the same classes from the LiDAR cover and height;
- **C**: where the predicted class is lower (under-predicted) or higher
  (over-predicted) than LiDAR's, with both shares in the title, over the
  relief under the veil that A and B lay on the cells without a class;
- under the maps: the legend, the legend of the other fills, a scale bar
  true to panel A, a north arrow and the locator; then two tables, the
  landscape and every landscape of the predictions, giving per LiDAR class
  its share of the scored cells and the shares predicted right, lower and
  higher (``experiments.hazard_heads.measures.group_table``: on the same
  cells, the measures of a hazard head); and the note of how the prediction
  was made.

The classes are the hazard groups of Fernandes (2009) (``methods.hazard``)
when the cells carry a forest type: a cell without one is "not forest" and
shows the relief only. When no cell of the landscape has a forest type (no
land-cover reference), the classes are the four structures (open or closed,
low or tall) and a cell is forest by its own cover and height (``mapped_class``
thresholds, 5 m and 10%): A shows the cells forest by the prediction, B by
LiDAR, C and the tables the cells forest by both; the structures have no
order, so C and the tables give the cells in another class.

A forest cell without a prediction is drawn as "no prediction" in A, left out
of C and of the tables, and counted in the note. Without a terrain model the
map is drawn on an even grey and the result carries a warning.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..base.palette import BLUE, HAZARD, MAGENTA, RED, TYPE_COLOURS
from ..data.landscapes import Landscape
from ..experiments.hazard_heads.measures import group_table
from ..geo.grid import CELL_SIZE_M, box_grid
from ..methods.hazard import (
    COVER_CUT,
    FOREST_COVER,
    FOREST_HEIGHT_M,
    HEIGHT_CUT,
    group_of,
    structure,
)
from .map_frame import (
    SHEET,
    SheetStyle,
    TableColumn,
    class_legend,
    graticule,
    locator,
    north_arrow,
    panel_frame,
    percent,
    plain_axes,
    row_legend,
    scale_bar,
    sheet_rc,
    sheet_table,
)
from .style import pyplot, save
from .terrain import relief

CELL_COLUMNS = ("row", "col", "forest_type", "cover", "height", "cover_hat", "height_hat")
OTHER_COLUMNS = ("landscape", "forest_type", "cover", "height", "cover_hat", "height_hat")
# the structure classes 1-4 when no cell has a forest type
STRUCTURES = ("open_low", "open_tall", "closed_low", "closed_tall")
STRUCTURE_LABELS = ("open, low", "open, tall", "closed, low", "closed, tall")
STRUCTURE_COLOURS = (TYPE_COLOURS[1], TYPE_COLOURS[2], TYPE_COLOURS[4], TYPE_COLOURS[5])
NOTE_CHARS = 225  # the note is wrapped at this many characters (the width of the page at its size)
NOTE_LINE = 0.0115  # the height of one line of the note in figure units: a note of more than two lines lifts the tables
NO_TERRAIN = "no terrain model for {name}: the map is drawn without relief"


@dataclass(frozen=True)
class CellGrid:
    """The cell grid of a landscape: its top left corner, rows, columns, cell size and CRS (None: unknown)."""

    left: float
    top: float
    n_rows: int
    n_cols: int
    cell_m: float = CELL_SIZE_M
    crs: str | None = None

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Left, right, bottom, top."""
        return (self.left, self.left + self.n_cols * self.cell_m, self.top - self.n_rows * self.cell_m, self.top)


@dataclass(frozen=True)
class SheetInput:
    """What a map sheet draws: the landscape's cells, those of every landscape of the predictions, and the frame.

    ``cells`` has ``CELL_COLUMNS`` (``forest_type`` empty or missing outside
    the forest types; ``cover_hat`` and ``height_hat`` missing where a cell has
    no prediction); ``others`` has ``OTHER_COLUMNS``; ``boxes`` are the WGS84
    boxes (west, south, east, north) of the landscapes for the locator.
    """

    name: str
    label: str
    cells: pd.DataFrame
    others: pd.DataFrame
    grid: CellGrid
    terrain: Path | None = None
    boxes: Mapping[str, tuple[float, float, float, float]] = field(default_factory=dict)
    basemap: Path | None = None
    note: str = ""
    title: str | None = None
    predicted_from: str = "satellite embeddings"
    cover_cut: float = COVER_CUT
    height_cut: float = HEIGHT_CUT


@dataclass(frozen=True)
class SheetClasses:
    """The classes 1-4 of each cell (0: none) from LiDAR and from the prediction, and which cells need one."""

    hazard: bool
    lidar: np.ndarray
    predicted: np.ndarray
    has_prediction: np.ndarray
    eligible: np.ndarray  # the cells that need a prediction: forest by type (hazard) or with a LiDAR class

    @property
    def missing(self) -> int:
        """The cells that need a prediction and have none."""
        return int((self.eligible & ~self.has_prediction).sum())

    def table(self) -> pd.DataFrame:
        """``group_table`` of these cells."""
        return group_table(self.lidar, self.predicted, ordinal=self.hazard)


@dataclass(frozen=True)
class SheetResult:
    """A drawn sheet: its path, warnings, the two tables, the cells without a prediction, the classes used (hazard
    groups or structures) and the note drawn under the map."""

    path: Path
    warnings: tuple[str, ...]
    here: pd.DataFrame
    everywhere: pd.DataFrame
    missing: int
    hazard: bool
    note: str


def has_forest_types(frame: pd.DataFrame) -> bool:
    """Whether any cell of ``frame`` has a forest type (the hazard groups apply)."""
    return bool((frame["forest_type"].fillna("").astype(str) != "").any())


def sheet_classes(frame: pd.DataFrame, hazard: bool, cover_cut: float = COVER_CUT,
                  height_cut: float = HEIGHT_CUT) -> SheetClasses:
    """The classes of the cells of ``frame`` (columns of ``OTHER_COLUMNS`` but the landscape)."""
    cover, height = frame["cover"].to_numpy(float), frame["height"].to_numpy(float)
    c_hat, h_hat = frame["cover_hat"].to_numpy(float), frame["height_hat"].to_numpy(float)
    has = np.isfinite(c_hat) & np.isfinite(h_hat)
    if hazard:
        kinds = frame["forest_type"].fillna("").astype(str).to_numpy(dtype=object)
        lidar = group_of(kinds, structure(cover, height, cover_cut, height_cut)).astype(int)
        guess = group_of(kinds, structure(np.nan_to_num(c_hat), np.nan_to_num(h_hat, nan=99.0), cover_cut,
                                          height_cut)).astype(int)
        return SheetClasses(True, lidar, np.where(has, guess, 0), has, kinds != "")

    def classes(c: np.ndarray, h: np.ndarray) -> np.ndarray:
        shapes = structure(c, h, cover_cut, height_cut)
        index = np.array([STRUCTURES.index(s) + 1 if s in STRUCTURES else 0 for s in shapes], dtype=int)
        forest = np.isfinite(c) & np.isfinite(h) & (h >= FOREST_HEIGHT_M) & (c >= FOREST_COVER)
        return np.where(forest, index, 0)

    lidar = classes(cover, height)
    return SheetClasses(False, lidar, classes(c_hat, h_hat), has, lidar > 0)


def cell_grid(rows: np.ndarray, cols: np.ndarray, *, x: np.ndarray | None = None, y: np.ndarray | None = None,
              landscape: Landscape | None = None, terrain: Path | None = None,
              cell_m: float = CELL_SIZE_M) -> CellGrid:
    """The grid of the cells: from their centres (``x``, ``y``) when given, else from the landscape's box and
    CRS, else from the terrain model's top left corner, else from the origin with no CRS."""
    n_rows, n_cols = int(rows.max()) + 1, int(cols.max()) + 1
    crs = landscape.crs if landscape is not None else None
    if x is not None and y is not None and np.isfinite(x).any():
        left = float(np.nanmedian(x - (cols + 0.5) * cell_m))
        top = float(np.nanmedian(y + (rows + 0.5) * cell_m))
        return CellGrid(left, top, n_rows, n_cols, cell_m, crs)
    if landscape is not None:
        left, top, _, _ = box_grid(landscape.bbox, landscape.crs, cell_m)
        return CellGrid(left, top, n_rows, n_cols, cell_m, crs)
    if terrain is not None and terrain.is_file():
        import rasterio  # noqa: PLC0415

        with rasterio.open(terrain) as src:
            return CellGrid(float(src.bounds.left), float(src.bounds.top), n_rows, n_cols, cell_m,
                            src.crs.to_string() if src.crs else None)
    return CellGrid(0.0, n_rows * cell_m, n_rows, n_cols, cell_m, None)


def _grid(values: np.ndarray, rows: np.ndarray, cols: np.ndarray, grid: CellGrid) -> np.ndarray:
    out = np.zeros((grid.n_rows, grid.n_cols), dtype=int)
    out[rows, cols] = values
    return out


def _wrap(note: str) -> str:
    return "\n".join(textwrap.wrap(note, NOTE_CHARS))


def _legends(fig: Any, box: Any, sheet: SheetInput, k: SheetClasses, colours: tuple[str, ...],
             style: SheetStyle) -> None:
    """The strip under the maps: legends, scale bar, north arrow and locator."""
    y0 = 0.158
    leg = fig.add_axes((box.x0, y0, 0.50, 0.095))
    leg.axis("off")
    leg.set_xlim(0, 100)
    leg.set_ylim(0, 10)
    if k.hazard:
        class_legend(leg, "Structural fire hazard group (Fernandes, 2009)",
                     [(c, str(i)) for i, c in enumerate(colours, start=1)], ("lowest", "highest"), style)
        rows = [(style.no_class, 1.0, "Not forest in the land cover map (relief only)"),
                (RED, style.difference_alpha, "C: under-predicted (model below LiDAR)"),
                (BLUE, style.difference_alpha, "C: over-predicted (model above LiDAR)")]
    else:
        class_legend(leg, f"Canopy structure (closed from cover {sheet.cover_cut:.0%}, tall from {sheet.height_cut:g} m)",
                     list(zip(colours, STRUCTURE_LABELS, strict=True)), None, style)
        rows = [(style.no_class, 1.0, f"Not forest: height < {FOREST_HEIGHT_M:g} m or cover < {FOREST_COVER:.0%} "
                                      "(relief only)"),
                (MAGENTA, style.difference_alpha, "C: another class than LiDAR")]
    if k.missing:
        rows.append((style.no_prediction, 1.0, "A: no prediction for the cell"))
    row_legend(leg, rows, style=style)
    extent = sheet.grid.extent
    width = extent[1] - extent[0]
    right = scale_bar(fig, box.x0 + 0.535, y0 + 0.03, width / box.width, width, style=style)
    north_arrow(fig, (right + 0.025, y0 + 0.012, 0.03, 0.085), style)
    if sheet.boxes:
        locator(fig, (0.90, 0.152, 0.08, 0.1), sheet.boxes, sheet.name, sheet.basemap, style)


def _tables(fig: Any, box: Any, lift: float, sheet: SheetInput, here: pd.DataFrame, everywhere: pd.DataFrame,
            hazard: bool, colours: tuple[str, ...], style: SheetStyle) -> None:
    tab = fig.add_axes((box.x0, 0.035 + lift, 0.99 - box.x0, 0.1))
    tab.axis("off")
    tab.set_xlim(0, 100)
    tab.set_ylim(0, 7)
    labels = [str(i) for i in range(1, 5)] if hazard else list(STRUCTURE_LABELS)
    rows: list[tuple[object, str, str | None]] = [(i, labels[i - 1], colours[i - 1]) for i in range(1, 5)]
    rows.append(("all", "all forest cells", None))
    if hazard:
        columns = [TableColumn("share", "share of forest", percent(1)), TableColumn("right", "predicted right", percent(0)),
                   TableColumn("under", "under-predicted", percent(0)), TableColumn("over", "over-predicted", percent(0))]
    else:
        columns = [TableColumn("share", "share of forest", percent(1)), TableColumn("right", "predicted right", percent(0)),
                   TableColumn("other", "another class", percent(0))]
    count = int(sheet.others["landscape"].nunique()) if len(sheet.others) else 1
    head = "LiDAR group" if hazard else "LiDAR class"
    for left, title, table in ((0.0, sheet.label, here),
                               (52.0, f"All {count} landscape{'s' if count != 1 else ''}", everywhere)):
        sheet_table(tab, left, title, table, rows, columns, key_head=head, flag="under" if hazard else None,
                    style=style)


def _panel(ax: Any, shade: np.ndarray, shade_extent: tuple[float, float, float, float], sheet: SheetInput,
           layers: list[tuple[np.ndarray, Any, float, float, float]], letter: str, title: str, big: bool,
           style: SheetStyle) -> None:
    """A map panel: the relief, then each layer (values masked where NaN, colours, alpha, vmin, vmax)."""
    extent = sheet.grid.extent
    ax.imshow(shade, cmap="gray", vmin=style.relief[0], vmax=style.relief[1], extent=shade_extent,
              interpolation="bilinear")
    for values, cmap, alpha, vmin, vmax in layers:
        ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, extent=extent,
                  interpolation="nearest")
    if sheet.grid.crs:
        graticule(ax, extent, sheet.grid.crs, big=big, x_labels=letter != "B", style=style)
    else:
        plain_axes(ax, extent)
    panel_frame(ax, letter, title, big=big, style=style)


def map_sheet_figure(sheet: SheetInput, path: str | Path, *, command: str, style: SheetStyle = SHEET) -> SheetResult:
    """Draw the sheet of ``sheet`` (see the module) to ``path`` as a PNG."""
    missing_columns = [c for c in CELL_COLUMNS if c not in sheet.cells.columns]
    missing_columns += [c for c in OTHER_COLUMNS if c not in sheet.others.columns and c not in missing_columns]
    if missing_columns:
        raise DataError(f"the cells of the sheet have no columns {', '.join(missing_columns)}")
    if sheet.cells.empty:
        raise DataError(f"no cells of landscape {sheet.name!r} to draw")
    hazard = has_forest_types(sheet.cells)
    k = sheet_classes(sheet.cells, hazard, sheet.cover_cut, sheet.height_cut)
    everywhere = sheet_classes(sheet.others, hazard, sheet.cover_cut, sheet.height_cut).table() if len(
        sheet.others) else k.table()
    here = k.table()
    rows, cols = sheet.cells["row"].to_numpy(int), sheet.cells["col"].to_numpy(int)
    truth, guess = _grid(k.lidar, rows, cols, sheet.grid), _grid(k.predicted, rows, cols, sheet.grid)
    empty = _grid((k.eligible & ~k.has_prediction).astype(int), rows, cols, sheet.grid) > 0
    warnings: list[str] = []
    cell = f"Cells of {sheet.grid.cell_m:g} m"
    if sheet.terrain is not None and sheet.terrain.is_file():
        shade, shade_extent, pixel = relief(sheet.terrain)
        shade = np.where(np.isfinite(shade), shade, style.flat)  # no terrain value: an even grey
        lead = f"{cell} over a multidirectional hillshade of the {pixel:g} m terrain model."
    else:
        warnings.append(NO_TERRAIN.format(name=sheet.name))
        shade, shade_extent = np.full((2, 2), style.flat), sheet.grid.extent
        lead = f"{cell}. No terrain model: the map is drawn without relief."
    colours = HAZARD if hazard else STRUCTURE_COLOURS
    plt = pyplot()
    from matplotlib.colors import ListedColormap  # noqa: PLC0415

    cmap = ListedColormap(list(colours))
    veil = np.where((truth > 0) | (guess > 0), np.nan, 1.0)
    scored = (truth > 0) & (guess > 0) & (truth != guess)
    total = here.loc["all"].astype(float).to_dict()
    if hazard:
        diff = (np.where(scored, np.sign(guess - truth), np.nan), ListedColormap([RED, BLUE]), -1.0, 1.0)
        c_title = (f"Errors: under-predicted {total['under']:.0%}, over-predicted {total['over']:.0%} "
                   "of forest cells")
        what = "Structural fire hazard"
    else:
        diff = (np.where(scored, 1.0, np.nan), ListedColormap([MAGENTA]), 0.5, 1.5)
        c_title = f"Differences: {total['other']:.0%} of forest cells in another class"
        what = "Canopy structure"
    titles = (sheet.title or f"{sheet.label} – {what} predicted from {sheet.predicted_from}",
              "The same, from airborne LiDAR", c_title)
    white = ListedColormap(["white"])
    with plt.rc_context(sheet_rc(style)):
        fig = plt.figure(figsize=style.figsize, dpi=100)
        gs = fig.add_gridspec(2, 3, **style.grid)
        axes = (fig.add_subplot(gs[:, :2]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2]))
        a_layers = [(veil, white, style.veil_alpha, 0.0, 1.0),
                    (np.where(guess > 0, guess, np.nan), cmap, style.class_alpha, 0.5, 4.5),
                    (np.where(empty, 1.0, np.nan), ListedColormap([style.no_prediction]), style.no_prediction_alpha,
                     0.0, 1.0)]
        b_layers = [(veil, white, style.veil_alpha, 0.0, 1.0),
                    (np.where(truth > 0, truth, np.nan), cmap, style.class_alpha, 0.5, 4.5)]
        c_layers = [(np.ones_like(veil), white, style.veil_alpha, 0.0, 1.0),  # the whole relief veiled, as A's
                    (diff[0], diff[1], style.difference_alpha, diff[2], diff[3])]  # cells without a class
        for ax, layers, letter, title in zip(axes, (a_layers, b_layers, c_layers), "ABC", titles, strict=True):
            _panel(ax, shade, shade_extent, sheet, layers, letter, title, letter == "A", style)
        fig.canvas.draw()
        box = axes[0].get_position()
        _legends(fig, box, sheet, k, colours, style)
        parts = [lead, sheet.note]
        if k.missing:
            parts.append(f"{k.missing:,} forest cells of {sheet.label} have no prediction: drawn as no prediction "
                         "and left out of panel C and the tables.")
        note = " ".join(part for part in parts if part)
        wrapped = _wrap(note)
        lift = max(0, wrapped.count("\n") - 1) * NOTE_LINE
        _tables(fig, box, lift, sheet, here, everywhere, hazard, colours, style)
        fig.text(box.x0, 0.008, wrapped, fontsize=style.note_size, color=style.muted, va="bottom")
        written = save(fig, path, command, dpi=style.dpi)
    return SheetResult(written, tuple(warnings), here, everywhere, k.missing, hazard, note)


def sheet_input(name: str, cells: pd.DataFrame, others: pd.DataFrame, *, landscape: Landscape | None = None,
                terrain: Path | None = None, boxes: Mapping[str, tuple[float, float, float, float]] | None = None,
                basemap: Path | None = None, note: str = "", title: str | None = None,
                cover_cut: float = COVER_CUT, height_cut: float = HEIGHT_CUT) -> SheetInput:
    """A ``SheetInput`` whose grid comes from ``cell_grid`` (cell centres ``x_center``, ``y_center`` when
    ``cells`` has them) and whose label is the landscape's."""
    rows, cols = cells["row"].to_numpy(int), cells["col"].to_numpy(int)
    located = {"x_center", "y_center"} <= set(cells.columns)
    grid = cell_grid(rows, cols, x=cells["x_center"].to_numpy(float) if located else None,
                     y=cells["y_center"].to_numpy(float) if located else None, landscape=landscape, terrain=terrain)
    label = landscape.label if landscape is not None and landscape.label else name
    return SheetInput(name=name, label=label, cells=cells, others=others, grid=grid, terrain=terrain,
                      boxes=dict(boxes or {}), basemap=basemap, note=note, title=title, cover_cut=cover_cut,
                      height_cut=height_cut)


__all__ = [
    "CELL_COLUMNS",
    "NOTE_CHARS",
    "NOTE_LINE",
    "NO_TERRAIN",
    "OTHER_COLUMNS",
    "STRUCTURES",
    "STRUCTURE_COLOURS",
    "STRUCTURE_LABELS",
    "CellGrid",
    "SheetClasses",
    "SheetInput",
    "SheetResult",
    "cell_grid",
    "has_forest_types",
    "map_sheet_figure",
    "sheet_classes",
    "sheet_input",
]
