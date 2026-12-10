"""The frame of a landscape map sheet: its style in one place, and its map furniture.

``figures.map_sheet`` draws the classes of one landscape (hazard groups or
structure classes) inside this frame; any other map of a landscape can reuse
it. ``SHEET`` (a ``SheetStyle``) holds the page, the resolution, the type
sizes, the colours of the chrome, the alpha of the classes and of the veil
over cells without a class, and the grey range of the relief. The parts:

- ``graticule``: lines of longitude and latitude in white and their labels
  in degrees and minutes, every 1, 2, 5, 10, 15 or 30 minutes or 1 or 2
  degrees (the finest step with at most ``GRATICULE_LINES`` lines across the
  panel); it needs the CRS of the grid;
- ``panel_letter``, ``scale_bar`` (a bar of three segments, 0 - half -
  whole, the whole the longest round length within 45% of the panel width,
  true to the panel it names), ``north_arrow``;
- ``locator``: the land part (of a vector file of country outlines, such as
  Natural Earth admin 0) that holds the drawn landscape, its neighbours in a
  lighter grey, and the landscapes inside that frame as squares, the drawn
  one in red; without outlines, or for a landscape on no land part, the frame
  of the landscapes with a margin;
- ``class_legend``, ``row_legend`` and ``sheet_table``: the legend of the
  classes, the legend of the other fills and the tables per class.

Nothing here knows a country or a grid: the CRS comes with the grid, the
outlines with the configuration (``[figures] basemap``) or an option.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.optional import require
from ..base.palette import INK, INK2, RED
from .style import pyplot

GEOGRAPHIC = "EPSG:4326"
GRATICULE_LINES = 6
GRATICULE_MINUTES = (1, 2, 5, 10, 15, 30, 60, 120)
BAR_SHARE = 0.45  # the scale bar: the longest round length within this share of the panel width
LOCATOR_MARGIN = 0.06  # the locator frame: the land part with this share of its larger side around it


@dataclass(frozen=True)
class SheetStyle:
    """The style of a landscape map sheet: page, type, chrome, classes and relief."""

    figsize: tuple[float, float] = (15.5, 13.3)
    dpi: int = 200
    fonts: tuple[str, ...] = ("Calibri", "Segoe UI", "DejaVu Sans")
    # the panels: A over two columns and two rows, B and C on the right
    grid: Mapping[str, float] = field(default_factory=lambda: {
        "left": 0.05, "right": 0.99, "bottom": 0.275, "top": 0.96, "wspace": 0.05, "hspace": 0.13})
    ink: str = INK
    muted: str = INK2
    graticule: str = "white"
    graticule_width: float = 0.5
    graticule_alpha: float = 0.55
    relief: tuple[float, float] = (0.1, 1.0)  # the grey range of the hillshade (vmin, vmax)
    flat: float = 0.85  # the grey of a map, or of the pixels, without a terrain model
    class_alpha: float = 0.5  # the classes over the relief
    veil_alpha: float = 0.45  # white over the cells without a class (A and B) and over all of panel C
    difference_alpha: float = 0.65  # the differences of panel C
    swatch_alpha: float = 0.75  # the legend and table swatches
    no_class: str = "#e2e2e2"  # the legend swatch of the cells without a class
    no_prediction: str = "#ffffff"
    no_prediction_alpha: float = 0.8
    locator_land: str = "#d9d9d9"
    locator_neighbours: str = "#efefef"
    locator_edge: str = "#bbbbbb"
    locator_here: str = RED
    locator_other: str = "#333333"
    title_sizes: tuple[float, float] = (15.0, 11.5)  # big panel, small panels
    letter_sizes: tuple[float, float] = (22.0, 16.0)
    tick_sizes: tuple[float, float] = (9.0, 7.5)
    legend_title: float = 11.5
    legend_text: float = 10.5
    table_head: float = 9.5
    table_text: float = 10.5
    note_size: float = 9.5
    flag: str = RED  # a table value of 50% or more under-predicted


SHEET = SheetStyle()


def sheet_rc(style: SheetStyle = SHEET) -> dict[str, Any]:
    """The matplotlib settings of a sheet: its fonts, the first installed first."""
    pyplot()
    from matplotlib import font_manager  # noqa: PLC0415

    installed = {font.name for font in font_manager.fontManager.ttflist}
    families = [family for family in style.fonts if family in installed] or ["DejaVu Sans"]
    return {"font.family": families}


def dms(value: float, axis: str) -> str:
    """``-8.2`` on the ``lon`` axis -> ``8° 12′ W`` (degrees and whole minutes, hemisphere letter)."""
    v = abs(value)
    d = int(v + 1e-9)
    m = int(round((v - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    side = ("N" if value >= 0 else "S") if axis == "lat" else ("E" if value >= 0 else "W")
    return f"{d}° {m:02d}′ {side}"


def graticule_step(span: float) -> float:
    """The step in degrees of a graticule over ``span`` degrees: the finest of ``GRATICULE_MINUTES`` with at most
    ``GRATICULE_LINES`` lines."""
    for minutes in GRATICULE_MINUTES:
        if span / (minutes / 60.0) <= GRATICULE_LINES:
            return minutes / 60.0
    return GRATICULE_MINUTES[-1] / 60.0


def _transformers(crs: str) -> tuple[Any, Any]:
    pyproj = require("pyproj", extra="geo", feature="the graticule of the map sheet")
    to_map = pyproj.Transformer.from_crs(GEOGRAPHIC, crs, always_xy=True)
    to_geo = pyproj.Transformer.from_crs(crs, GEOGRAPHIC, always_xy=True)
    return to_map, to_geo


def graticule(ax: Any, extent: tuple[float, float, float, float], crs: str, *, big: bool, x_labels: bool = True,
              style: SheetStyle = SHEET) -> None:
    """Lines of longitude and latitude over a map panel in ``crs``, with their labels on the left and bottom
    axes (every line on the big panel, every other one on the small ones)."""
    to_map, to_geo = _transformers(crs)
    left, right, bottom, top = extent
    lons_c, lats_c = to_geo.transform([left, right, left, right], [bottom, bottom, top, top])
    lon0, lon1, lat0, lat1 = min(lons_c), max(lons_c), min(lats_c), max(lats_c)
    step = graticule_step(max(lon1 - lon0, lat1 - lat0))
    lons = np.arange(np.ceil(lon0 / step), np.floor(lon1 / step) + 1) * step
    lats = np.arange(np.ceil(lat0 / step), np.floor(lat1 / step) + 1) * step
    pad = step
    for lon in lons:
        x, y = to_map.transform(np.full(50, lon), np.linspace(lat0 - pad, lat1 + pad, 50))
        ax.plot(x, y, color=style.graticule, lw=style.graticule_width, alpha=style.graticule_alpha)
    for lat in lats:
        x, y = to_map.transform(np.linspace(lon0 - pad, lon1 + pad, 50), np.full(50, lat))
        ax.plot(x, y, color=style.graticule, lw=style.graticule_width, alpha=style.graticule_alpha)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    every = 1 if big else 2
    size = style.tick_sizes[0 if big else 1]
    xt = [(to_map.transform(lon, lat0)[0], lon) for lon in lons[::every]]
    yt = [(to_map.transform(lon0, lat)[1], lat) for lat in lats[::every]]
    xt = [(x, lon) for x, lon in xt if left <= x <= right]
    yt = [(y, lat) for y, lat in yt if bottom <= y <= top]
    ax.set_xticks([x for x, _ in xt])
    ax.set_yticks([y for y, _ in yt])
    ax.set_xticklabels([dms(lon, "lon") if x_labels else "" for _, lon in xt], fontsize=size, color=style.muted)
    ax.set_yticklabels([dms(lat, "lat") for _, lat in yt], fontsize=size, color=style.muted, rotation=90,
                       va="center")


def plain_axes(ax: Any, extent: tuple[float, float, float, float]) -> None:
    """A map panel without a CRS: its extent in metres, no ticks."""
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([])
    ax.set_yticks([])


def panel_frame(ax: Any, letter: str, title: str, *, big: bool, style: SheetStyle = SHEET) -> None:
    """The spines, ticks, title and letter of a map panel."""
    ax.set_aspect("equal")
    ax.tick_params(length=3, color=style.muted, pad=2)
    for side in ax.spines.values():
        side.set_edgecolor(style.muted)
        side.set_linewidth(1.0)
    ax.set_title(title, fontsize=style.title_sizes[0 if big else 1], loc="left", pad=7, color=style.ink,
                 fontweight="bold" if big else "normal")
    ax.text(0.014, 0.986, letter, transform=ax.transAxes, fontsize=style.letter_sizes[0 if big else 1],
            fontweight="bold", va="top", color=style.ink, bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})


def bar_length(width: float) -> float:
    """The scale bar of a panel ``width`` metres wide: 1, 2 or 5 times a power of ten, at most ``BAR_SHARE`` of it."""
    limit = BAR_SHARE * width
    power = 10.0 ** math.floor(math.log10(limit))
    return max(step * power for step in (1, 2, 5) if step * power <= limit)


def _bar_label(metres: float, last: bool, km: bool) -> str:
    value = f"{metres / 1000:g}" if km else f"{metres:g}"
    return f"{value} {'km' if km else 'm'}" if last else value


def scale_bar(fig: Any, rect_x: float, y0: float, metres_per_fig: float, width: float, *, panel: str = "panel A",
              style: SheetStyle = SHEET) -> float:
    """A bar of 0 - half - whole of ``bar_length(width)`` from ``rect_x`` (figure units), true to a panel of
    ``metres_per_fig`` metres per figure width; the right edge of the bar in figure units."""
    plt = pyplot()
    length = bar_length(width)
    sb = fig.add_axes((rect_x, y0, length / metres_per_fig, 0.05))
    sb.axis("off")
    sb.set_xlim(0, length)
    sb.set_ylim(0, 10)
    for i, (x, w) in enumerate(((0, length / 4), (length / 4, length / 4), (length / 2, length / 2))):
        sb.add_patch(plt.Rectangle((x, 4), w, 1.6, facecolor=style.ink if i % 2 == 0 else "white",
                                   edgecolor=style.ink, lw=0.8))
    km = length >= 1000
    for x in (0.0, length / 2, length):
        sb.text(x, 7.2, _bar_label(x, x == length, km), ha="center", va="bottom", fontsize=10, color=style.ink)
    sb.text(length / 2, 2.4, panel, ha="center", va="top", fontsize=8.5, color=style.muted, style="italic")
    return float(rect_x + length / metres_per_fig)


def north_arrow(fig: Any, rect: tuple[float, float, float, float], style: SheetStyle = SHEET) -> None:
    """A half-filled arrow over an N, in ``rect`` (figure units)."""
    pyplot()
    from matplotlib.patches import Polygon  # noqa: PLC0415

    na = fig.add_axes(rect)
    na.axis("off")
    na.set_xlim(-1, 1)
    na.set_ylim(0, 3.4)
    na.add_patch(Polygon([(0, 3.3), (-0.6, 1.2), (0, 1.7)], facecolor=style.ink, edgecolor=style.ink))
    na.add_patch(Polygon([(0, 3.3), (0.6, 1.2), (0, 1.7)], facecolor="white", edgecolor=style.ink, lw=0.8))
    na.text(0, 0.1, "N", ha="center", va="bottom", fontsize=11, fontweight="bold", color=style.ink)


def _home(world: Any, point: Any) -> tuple[int | None, Any]:
    """The row of the outlines and the land part (one polygon) that hold ``point``; (None, None) off every land."""
    for row, geometry in zip(world.index, world.geometry, strict=True):
        if geometry is None or not geometry.contains(point):
            continue
        for part in getattr(geometry, "geoms", [geometry]):
            if part.contains(point):
                return row, part
    return None, None


def locator_frame(boxes: Mapping[str, tuple[float, float, float, float]], here: str | None,
                  basemap: Path | None) -> tuple[tuple[float, float, float, float], Any, int | None]:
    """The frame (west, east, south, north) of the locator, the outlines read (or None) and the row of the
    outlines that holds the drawn landscape."""
    centres = {name: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for name, b in boxes.items()}
    world, home_row, part = None, None, None
    if basemap is not None:
        gpd = require("geopandas", extra="geo", feature="the locator of the map sheet")
        from shapely.geometry import Point  # noqa: PLC0415

        world = gpd.read_file(basemap).to_crs(GEOGRAPHIC)
        if here in centres:
            home_row, part = _home(world, Point(*centres[here]))
    if part is not None:
        w, s, e, n = part.bounds
    elif centres:
        xs, ys = [c[0] for c in centres.values()], [c[1] for c in centres.values()]
        w, s, e, n = min(xs), min(ys), max(xs), max(ys)
        grow = max(0.5, 0.15 * max(e - w, n - s))
        w, s, e, n = w - grow, s - grow, e + grow, n + grow
    else:
        w, s, e, n = -1.0, -1.0, 1.0, 1.0
    pad = LOCATOR_MARGIN * max(e - w, n - s)
    return (w - pad, e + pad, s - pad, n + pad), world, home_row


def locator(fig: Any, rect: tuple[float, float, float, float],
            boxes: Mapping[str, tuple[float, float, float, float]], here: str | None, basemap: Path | None,
            style: SheetStyle = SHEET) -> int:
    """The inset of where the landscape lies (see the module); the number of landscapes drawn in it."""
    (w, e, s, n), world, home_row = locator_frame(boxes, here, basemap)
    loc = fig.add_axes(rect)
    if world is not None:
        from shapely.geometry import box  # noqa: PLC0415

        near = world[world.intersects(box(w, s, e, n))]
        others = near[near.index != home_row]
        if len(others):
            others.plot(ax=loc, facecolor=style.locator_neighbours, edgecolor=style.locator_edge, lw=0.5)
        if home_row is not None:
            near.loc[[home_row]].plot(ax=loc, facecolor=style.locator_land, edgecolor=style.muted, lw=0.6)
    drawn = 0
    for name, b in boxes.items():
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not (w <= x <= e and s <= y <= n):
            continue
        drawn += 1
        mine = name == here
        loc.plot(x, y, "s", ms=7 if mine else 3.2, color=style.locator_here if mine else style.locator_other,
                 mec="white", mew=0.8 if mine else 0.3, zorder=9 if mine else 8)
    loc.set_xlim(w, e)
    loc.set_ylim(s, n)
    loc.set_aspect(1.0 / max(math.cos(math.radians((s + n) / 2)), 0.1))
    loc.set_xticks([])
    loc.set_yticks([])
    for side in loc.spines.values():
        side.set_edgecolor(style.muted)
        side.set_linewidth(0.8)
    loc.set_ylabel("")
    loc.set_xlabel(f"{drawn} landscape{'s' if drawn != 1 else ''}", fontsize=8.5, color=style.muted, labelpad=3)
    return drawn


def class_legend(ax: Any, title: str, entries: Sequence[tuple[str, str]], ends: tuple[str, str] | None,
                 style: SheetStyle = SHEET) -> None:
    """The classes as a row of swatches with their labels below, and the words of the two ends (or none), in an
    axes of 0-100 by 0-10."""
    plt = pyplot()
    ax.text(0, 9.3, title, fontsize=style.legend_title, fontweight="bold", color=style.ink, va="center")
    width = 9.0 if all(len(label) <= 2 for _, label in entries) else 10.0
    for k, (colour, label) in enumerate(entries):
        ax.add_patch(plt.Rectangle((k * width, 5.6), width, 2.2, facecolor=colour, alpha=style.swatch_alpha,
                                   edgecolor=style.muted, lw=0.5))
        ax.text(width / 2 + k * width, 4.9, label, ha="center", va="top", color=style.ink,
                fontsize=style.legend_text if len(label) <= 2 else 8.5)
    if ends is not None:
        ax.text(0, 1.6, ends[0], fontsize=9.5, color=style.muted, va="center", style="italic")
        ax.text(width * len(entries), 1.6, ends[1], fontsize=9.5, color=style.muted, va="center", ha="right",
                style="italic")


def row_legend(ax: Any, rows: Sequence[tuple[str, float, str]], left: float = 44.0,
               style: SheetStyle = SHEET) -> None:
    """One swatch (colour, alpha) and label per row, from ``left``, in an axes of 0-100 by 0-10."""
    plt = pyplot()
    gap = 2.9 if len(rows) <= 3 else 8.7 / len(rows)
    for i, (colour, alpha, label) in enumerate(rows):
        ax.add_patch(plt.Rectangle((left, 6.6 - gap * i), 5, min(1.9, gap * 0.7), facecolor=colour, alpha=alpha,
                                   edgecolor=style.muted, lw=0.5))
        ax.text(left + 6.5, 6.6 - gap * i + min(1.9, gap * 0.7) / 2, label, fontsize=style.legend_text,
                color=style.ink, va="center")


@dataclass(frozen=True)
class TableColumn:
    """A column of a sheet table: the table's column, its heading and the text of a value."""

    key: str
    head: str
    text: Callable[[float], str]


def percent(decimals: int) -> Callable[[float], str]:
    """The text of a share as a per cent with ``decimals`` decimals; a dash for a missing value."""
    return lambda v: "–" if not np.isfinite(v) else f"{v:.{decimals}%}"


def sheet_table(ax: Any, left: float, title: str, table: Any, rows: Sequence[tuple[object, str, str | None]],
                columns: Sequence[TableColumn], *, key_head: str = "LiDAR group", flag: str | None = "under",
                style: SheetStyle = SHEET) -> None:
    """A table of ``table`` (rows by key: label and swatch colour, None for the total row, drawn in bold under a
    rule) in an axes of 0-100 by 0-7, from ``left``, 49 units wide; a ``flag`` column value of 50% or more in the
    flag colour."""
    plt = pyplot()
    ax.text(left, 6.5, title, fontsize=style.legend_title, fontweight="bold", color=style.ink, va="center")
    step = 34.0 / max(len(columns), 1)
    ax.text(left + 2, 5.4, key_head, fontsize=style.table_head, color=style.muted, va="center", ha="left")
    for j, column in enumerate(columns):
        ax.text(left + 15 + (j + 1) * step, 5.4, column.head, fontsize=style.table_head, color=style.muted,
                va="center", ha="right")
    ax.plot([left, left + 49], [4.85, 4.85], color=style.muted, lw=0.8)
    for i, (key, label, colour) in enumerate(rows):
        y = 4.2 - i * 0.9
        total = colour is None
        weight = "bold" if total else "normal"
        if total:
            ax.plot([left, left + 49], [y + 0.5, y + 0.5], color=style.muted, lw=0.5)
        else:
            ax.add_patch(plt.Rectangle((left, y - 0.3), 1.4, 0.6, facecolor=colour, alpha=style.swatch_alpha,
                                       edgecolor=style.muted, lw=0.4))
        ax.text(left + 2, y, label, fontsize=style.table_text, color=style.ink, va="center", fontweight=weight)
        for j, column in enumerate(columns):
            v = float(table.loc[key, column.key])
            red = column.key == flag and np.isfinite(v) and v >= 0.5
            ax.text(left + 15 + (j + 1) * step, y, column.text(v), fontsize=style.table_text, va="center",
                    ha="right", fontweight=weight, color=style.flag if red else style.ink)


__all__ = [
    "BAR_SHARE",
    "GEOGRAPHIC",
    "GRATICULE_LINES",
    "GRATICULE_MINUTES",
    "LOCATOR_MARGIN",
    "SHEET",
    "SheetStyle",
    "TableColumn",
    "bar_length",
    "class_legend",
    "dms",
    "graticule",
    "graticule_step",
    "locator",
    "locator_frame",
    "north_arrow",
    "panel_frame",
    "percent",
    "plain_axes",
    "row_legend",
    "scale_bar",
    "sheet_rc",
    "sheet_table",
]
