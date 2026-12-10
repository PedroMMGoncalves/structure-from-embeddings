"""The study-area map: each group of landscapes as squares at their centres, on an equal-area map.

The map is in ETRS89-LAEA (EPSG:3035). Groups are drawn in order, one
colour and marker size each (at most four); a highlighted landscape gets a
hollow square and a label offset by a distance in km. With a basemap (a
vector file of country outlines, such as Natural Earth admin 0) the
countries that intersect the frame are drawn in a light land colour; the
attribution line names its source. The frame defaults to the landscapes with
a margin; a scale bar of a round length sits in the lower right corner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError
from ..base.optional import require
from ..base.palette import AXIS, BLUE, INK, INK2, MAGENTA, MUTED, ORANGE, YELLOW
from ..data.landscapes import Landscape
from .style import bar_length, compact_style, distance_label, frame, halo, pyplot, save

LAEA = "EPSG:3035"
# land in the basemap: lighter than the grid colour, darker than the surface
LAND = "#efeeea"
GROUP_COLOURS = (BLUE, ORANGE, MAGENTA, YELLOW)
GROUP_SIZES = (26, 14, 14, 14)
ALIGNS = ("left", "center", "right")
# where a highlight's label goes when no offset is given: km east and north of the landscape
HIGHLIGHT_OFFSET_KM = (40.0, 40.0)


@dataclass(frozen=True)
class Highlight:
    """A landscape marked with a hollow square and labelled ``dx_km``, ``dy_km`` away."""

    name: str
    text: str
    dx_km: float
    dy_km: float
    align: str


@dataclass(frozen=True)
class PlaceLabel:
    """A place name written at a longitude and latitude."""

    text: str
    lon: float
    lat: float


def to_laea(lons: Sequence[float], lats: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 longitudes and latitudes in ETRS89-LAEA metres."""
    warp = require("rasterio.warp", extra="geo", feature="the study-area map")
    xs, ys = warp.transform("EPSG:4326", LAEA, list(lons), list(lats))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def centres(landscapes: Sequence[Landscape]) -> tuple[np.ndarray, np.ndarray]:
    """The centre of each landscape's box, in ETRS89-LAEA metres."""
    lons = [(ls.bbox[0] + ls.bbox[2]) / 2 for ls in landscapes]
    lats = [(ls.bbox[1] + ls.bbox[3]) / 2 for ls in landscapes]
    return to_laea(lons, lats)


def _limits(points: Sequence[tuple[np.ndarray, np.ndarray]],
            frame_box: tuple[float, float, float, float] | None) -> tuple[float, float, float, float]:
    """The x and y limits: the projected corners of ``frame_box`` (W, S, E, N), else the points with a margin."""
    if frame_box is not None:
        xs, ys = to_laea([frame_box[0], frame_box[2]], [frame_box[1], frame_box[3]])
    else:
        xs = np.concatenate([x for x, _ in points])
        ys = np.concatenate([y for _, y in points])
        pad = max(50e3, 0.15 * max(np.ptp(xs), np.ptp(ys)))
        xs, ys = np.array([xs.min() - pad, xs.max() + pad]), np.array([ys.min() - pad, ys.max() + pad])
    return float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())


def _basemap(ax: Any, basemap: Path, limits: tuple[float, float, float, float]) -> None:
    gpd = require("geopandas", extra="geo", feature="the study-area basemap")
    from shapely.geometry import box  # noqa: PLC0415

    world = gpd.read_file(basemap).to_crs(LAEA)
    left, right, bottom, top = limits
    land = world[world.intersects(box(left, bottom, right, top))]
    land.plot(ax=ax, facecolor=LAND, edgecolor=AXIS, linewidth=0.5, zorder=1)


def study_area_figure(
    groups: Mapping[str, Sequence[Landscape]],
    path: str | Path,
    *,
    highlights: Sequence[Highlight],
    labels: Sequence[PlaceLabel],
    frame_box: tuple[float, float, float, float] | None,
    basemap: Path | None,
    command: str,
) -> Path:
    """The landscapes of each group (label: its landscapes; ``{n}`` in a label is their count) on one map."""
    if not groups or len(groups) > len(GROUP_COLOURS):
        raise ConfigError(f"the study-area map takes 1 to {len(GROUP_COLOURS)} groups, one per colour")
    points = {label: centres(members) for label, members in groups.items()}
    where: dict[str, tuple[float, float]] = {}
    for label, members in groups.items():
        for i, landscape in enumerate(members):
            where.setdefault(landscape.name, (float(points[label][0][i]), float(points[label][1][i])))
    unknown = [h.name for h in highlights if h.name not in where]
    if unknown:
        raise ConfigError(f"--highlight {unknown[0]} is in no --group")
    limits = _limits(list(points.values()), frame_box)
    left, right, bottom, top = limits
    plt = pyplot()
    with compact_style():
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.set_facecolor("white")
        if basemap is not None:
            _basemap(ax, basemap, limits)
        for k, (label, members) in enumerate(groups.items()):
            xs, ys = points[label]
            ax.scatter(xs, ys, s=GROUP_SIZES[k], marker="s", color=GROUP_COLOURS[k], edgecolor="white",
                       linewidth=0.8 if k == 0 else 0.7, zorder=3, label=label.replace("{n}", str(len(members))))
        for h in highlights:
            x, y = where[h.name]
            ax.scatter([x], [y], s=70, marker="s", facecolor="none", edgecolor=INK, linewidth=0.8, zorder=4)
            ax.annotate(h.text, xy=(x, y), xytext=(x + h.dx_km * 1e3, y + h.dy_km * 1e3), fontsize=7, color=INK,
                        path_effects=halo(), ha=h.align, va="center", zorder=5,
                        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6, "shrinkB": 4})
        if labels:
            xs, ys = to_laea([p.lon for p in labels], [p.lat for p in labels])
            for place, x, y in zip(labels, xs, ys, strict=True):
                ax.text(x, y, place.text, fontsize=7, color=MUTED, ha="center", va="center", fontweight="semibold")
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal")
        frame(ax)
        length = bar_length(right - left)
        x1, y0, height = right - 0.05 * (right - left), bottom + 0.05 * (top - bottom), 0.01 * (top - bottom)
        ax.add_patch(plt.Rectangle((x1 - length, y0), length, height, facecolor=INK, edgecolor=INK, lw=0.5,
                                   zorder=5))
        ax.text(x1 - length / 2, y0 + 2 * height, distance_label(length), ha="center", va="bottom", fontsize=6.5,
                color=INK)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=1, borderaxespad=0.2, markerscale=1.2)
        source = "" if basemap is None else (
            f"Coastlines: {'Natural Earth' if basemap.stem.startswith('ne_') else basemap.stem}. ")
        ax.text(0.995, 0.005, f"{source}Projection: ETRS89-LAEA (EPSG:3035)", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=5.5, color=MUTED)
        return save(fig, path, command)


__all__ = [
    "ALIGNS",
    "GROUP_COLOURS",
    "GROUP_SIZES",
    "HIGHLIGHT_OFFSET_KM",
    "LAEA",
    "LAND",
    "Highlight",
    "PlaceLabel",
    "centres",
    "study_area_figure",
    "to_laea",
]
