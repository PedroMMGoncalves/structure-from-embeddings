"""Figures of the two structural fire hazard tests: maps of one landscape and scores by landscape.

The test in space (``sfe evaluate hazard --test space``):

- ``hazard_maps_figure``: the hazard groups of one landscape's forest cells
  from LiDAR, from the predicted structure and from the land-cover map alone
  (each forest type with the most common LiDAR hazard group of that type in
  the other landscapes), and where the prediction's group differs from LiDAR's;
- ``hazard_landscapes_figure``: per landscape, the share of forest cells in
  the LiDAR group, for the embeddings and for the land-cover map.

The test in time (``sfe evaluate update --save-cells``, then ``sfe evaluate
hazard --test time``):

- ``update_maps_figure``: the mapped classes of one landscape from the old
  and the new LiDAR and from the old map updated with embeddings, and how the
  update met the change between the flights;
- ``update_plane_figure``: per landscape, the old map unchanged against the
  updated map, and the share of changed cells put in their new class against
  the false-change rate, with the range over the threshold pairs.

The groups and the land-cover baseline come from ``methods.hazard`` and
``experiments.hazard``, so a map shows the rules of the test it illustrates
and its agreements equal the test's per-landscape agreements. The maps lie
over the relief of the landscape's terrain model when its folder has one
(``figures.terrain``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..base.palette import (
    AXIS,
    BLUE,
    HAZARD,
    INK,
    INK2,
    MAGENTA,
    MUTED,
    ORANGE,
    RED,
    TERRAIN_SWATCH,
    WASH,
    YELLOW,
)
from ..experiments.hazard import SPACE_COLUMNS, modal_hazard_groups
from ..methods.hazard import FOREST_COVER, FOREST_HEIGHT_M, GROUPS, hazard_group, mapped_class
from .style import (
    bottom_legends,
    compact_style,
    map_panel,
    north_arrow,
    pyplot,
    save,
    scale_bar,
    style_axes,
    swatch,
)
from .terrain import (
    NO_DATA,
    TERRAIN_ONLY,
    UNCHANGED,
    Terrain,
    cell_rows_cols,
    compose,
    landscape_terrain,
    on_grid,
)

SPACE_WRITER = "sfe evaluate hazard --test space"
TIME_WRITER = "sfe evaluate hazard --test time"
UPDATE_COLUMNS = ("landscape", "old_cover", "old_height", "new_cover", "new_height", "update cover", "update height")
# the strategies of the update plane, in drawing order, with their labels
PLANE_STRATEGIES = {
    "persistence": "Old map unchanged",
    "shifted": "Old map corrected\nfor the survey offset",
    "embeddings": "New embeddings alone",
    "update": "Old map updated\nwith embeddings",
}


def _terrain_colour() -> tuple[float, ...]:
    return tuple(value / 255 for value in TERRAIN_SWATCH)


def _group_label(k: int) -> str:
    return f"{k}{' (lowest)' if k == 1 else ' (highest)' if k == 4 else ''}"


def _check(table: pd.DataFrame, columns: tuple[str, ...], writer: str, landscape: str) -> None:
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise DataError(f"the cells have no columns {', '.join(missing)}; they are written by {writer}")
    if landscape not in set(table["landscape"]):
        names = ", ".join(map(str, pd.unique(table["landscape"])))
        raise DataError(f"no cells of landscape {landscape!r}; the cells are of {names}")


def _agreement(guess: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
    return float(np.mean(guess[valid] == truth[valid])) if valid.any() else float("nan")


@dataclass(frozen=True)
class SpaceGroups:
    """Hazard groups 1-4 (0: no structure, or no modal group of its forest type) of one landscape's forest cells."""

    rows: np.ndarray
    cols: np.ndarray
    lidar: np.ndarray
    embeddings: np.ndarray
    land_cover: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        """The cells the space test scores: a group from LiDAR and from the embeddings."""
        return (self.lidar > 0) & (self.embeddings > 0)

    def agreement(self, guess: np.ndarray) -> float:
        """The share of the scored cells where ``guess`` is the LiDAR group."""
        return _agreement(guess, self.lidar, self.valid)


def space_groups(cells: pd.DataFrame, landscape: str, cover_cut: float, height_cut: float) -> SpaceGroups:
    """The groups of ``landscape`` in the cells of a space test (the baseline from the other landscapes)."""
    _check(cells, SPACE_COLUMNS, SPACE_WRITER, landscape)
    mine = (cells["landscape"] == landscape).to_numpy()
    baseline = modal_hazard_groups(cells, cover_cut, height_cut)[mine]
    part = cells[mine].reset_index(drop=True)
    rows, cols = cell_rows_cols(part["cell_id"])
    lidar = hazard_group(part["forest_type"], part["cover"], part["height"], cover_cut, height_cut)
    predicted = hazard_group(part["forest_type"], part["pred_cover"], part["pred_height"], cover_cut, height_cut)
    return SpaceGroups(rows, cols, lidar, predicted, baseline)


@dataclass(frozen=True)
class UpdateClasses:
    """Mapped classes of one landscape (0 outside forest, 1-4 the groups, -1 no structure value)."""

    rows: np.ndarray
    cols: np.ndarray
    before: np.ndarray
    truth: np.ndarray
    updated: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        """The cells the time test scores: a class from both flights."""
        return (self.truth >= 0) & (self.before >= 0)

    @property
    def scored(self) -> np.ndarray:
        """The valid cells with a class from the updated map."""
        return self.valid & (self.updated >= 0)


def update_classes(cells: pd.DataFrame, landscape: str, cover_cut: float, height_cut: float,
                   forest: str) -> UpdateClasses:
    """The classes of ``landscape`` in the saved cells of ``sfe evaluate update`` (cells by id or row and column)."""
    _check(cells, UPDATE_COLUMNS, "sfe evaluate update --save-cells", landscape)
    part = cells[cells["landscape"] == landscape].reset_index(drop=True)
    if "new_cell_id" in part.columns:
        rows, cols = cell_rows_cols(part["new_cell_id"])
    elif {"row", "col"} <= set(part.columns):
        rows, cols = part["row"].to_numpy(dtype=int), part["col"].to_numpy(dtype=int)
    else:
        raise DataError("the cells have neither new_cell_id nor row and col; they are written by "
                        "sfe evaluate update --save-cells")

    def classes(prefix: str) -> np.ndarray:
        return mapped_class(part[f"{prefix}cover"], part[f"{prefix}height"], cover_cut, height_cut, forest=forest)

    return UpdateClasses(rows, cols, classes("old_"), classes("new_"), classes("update "))


def _maps(terrain: Terrain, panels: list[tuple[np.ndarray, tuple[str, ...], str, str]], legends: tuple[Any, ...],
          path: str | Path, command: str, height: float) -> Path:
    plt = pyplot()
    with compact_style():
        fig, axes = plt.subplots(2, 2, figsize=(6.5, height), gridspec_kw={"hspace": 0.12, "wspace": 0.05})
        for ax, (grid, colours, letter, title) in zip(axes.flat, panels, strict=True):
            map_panel(ax, compose(terrain, grid, colours), terrain.extent, letter, title)
        scale_bar(axes[0, 0], terrain.extent)
        north_arrow(axes[0, 0])
        bottom_legends(fig, axes, *legends)
        return save(fig, path, command)


def hazard_maps_figure(cells: pd.DataFrame, landscape: str, directory: str | Path, path: str | Path, *,
                       year: int | None, cover_cut: float, height_cut: float, command: str) -> Path:
    """LiDAR, embeddings and land-cover groups of one landscape, and where the embeddings differ from LiDAR."""
    g = space_groups(cells, landscape, cover_cut, height_cut)
    terrain = landscape_terrain(directory, g.rows, g.cols)

    def grid(groups: np.ndarray) -> np.ndarray:
        return on_grid(g.rows, g.cols, np.where(groups > 0, groups - 1, TERRAIN_ONLY), terrain.shape, TERRAIN_ONLY)

    diff = np.where(~g.valid, TERRAIN_ONLY,
                    np.where(g.embeddings > g.lidar, 1, np.where(g.embeddings < g.lidar, 0, UNCHANGED)))
    when = f" {year}" if year else ""
    panels = [
        (grid(g.lidar), HAZARD, "a", f"LiDAR{when} (reference)"),
        (grid(g.embeddings), HAZARD, "b", f"Embeddings{when}: {g.agreement(g.embeddings):.0%} agree with (a)"),
        (grid(g.land_cover), HAZARD, "c", f"Land-cover map only: {g.agreement(g.land_cover):.0%} agree"),
        (on_grid(g.rows, g.cols, diff, terrain.shape, TERRAIN_ONLY), (BLUE, RED), "d", "Where (b) differs from (a)"),
    ]
    groups = [swatch(colour, _group_label(k)) for k, colour in enumerate(HAZARD, start=1)]
    groups.append(swatch(_terrain_colour(), "Outside the forest classes of the land-cover map"))
    differences = [swatch(BLUE, "Lower group than LiDAR (hazard underestimated)"),
                   swatch(RED, "Higher group than LiDAR (hazard overestimated)"), swatch(WASH, "Same group as LiDAR")]
    return _maps(terrain, panels, (groups, "Fire hazard group, a–c", differences, "Panel d"), path, command, 8.0)


def update_maps_figure(cells: pd.DataFrame, landscape: str, directory: str | Path, path: str | Path, *,
                       years: tuple[int | None, int | None], forest: str, cover_cut: float, height_cut: float,
                       command: str) -> Path:
    """Old LiDAR, new LiDAR and the old map updated with embeddings, and how the update met the change."""
    k = update_classes(cells, landscape, cover_cut, height_cut, forest)
    terrain = landscape_terrain(directory, k.rows, k.cols)

    def grid(classes: np.ndarray) -> np.ndarray:
        values = np.where(classes < 0, NO_DATA, np.where(classes > 0, classes - 1, TERRAIN_ONLY))
        return on_grid(k.rows, k.cols, values, terrain.shape, NO_DATA)

    changed = k.truth != k.before
    met = np.select([changed & (k.updated == k.truth), changed & (k.updated != k.truth),
                     ~changed & (k.updated != k.truth)], [0, 1, 2], TERRAIN_ONLY)
    old, new = years
    panels = [
        (grid(k.before), HAZARD, "a", f"{f'LiDAR {old}' if old else 'Old LiDAR'}: "
                                      f"{_agreement(k.before, k.truth, k.valid):.0%} agree with (b)"),
        (grid(k.truth), HAZARD, "b", f"{f'LiDAR {new}' if new else 'New LiDAR'} (reference)"),
        (grid(k.updated), HAZARD, "c", f"{old if old else 'Old map'} updated with embeddings: "
                                       f"{_agreement(k.updated, k.truth, k.scored):.0%} agree"),
        (on_grid(k.rows, k.cols, np.where(k.scored, met, NO_DATA), terrain.shape, NO_DATA), (BLUE, MAGENTA, YELLOW),
         "d", "Change between flights, and (c)"),
    ]
    terrain_colour = _terrain_colour()
    groups = [swatch(HAZARD[g - 1], _group_label(g)) for g in sorted(set(GROUPS[forest].values()))]
    groups += [swatch(terrain_colour, f"Not forest (height < {FOREST_HEIGHT_M:g} m or cover < {FOREST_COVER:.0%})"),
               swatch("white", "No valid LiDAR cell")]
    outcomes = [swatch(BLUE, "Class changed; (c) has the new class"), swatch(MAGENTA, "Class changed; (c) misses it"),
                swatch(YELLOW, "Class unchanged; (c) moves it"), swatch(terrain_colour, "Class unchanged; (c) keeps it")]
    title = f"Fire hazard group, a–c ({forest.replace('_', ' ')} forests)"
    return _maps(terrain, panels, (groups, title, outcomes, "Panel d"), path, command, 8.1)


def _per_landscape(landscapes: pd.DataFrame, strategies: tuple[str, ...], writer: str) -> pd.DataFrame:
    """Agreement by landscape (rows) and strategy (columns), from ``landscapes.csv``."""
    table = landscapes.pivot_table(index="landscape", columns="strategy", values="agreement")
    missing = [s for s in strategies if s not in table.columns]
    if missing:
        raise DataError(f"landscapes.csv has no {', '.join(missing)} rows; they are written by {writer}")
    return table


def _overall(results: pd.DataFrame, writer: str) -> tuple[pd.Series, tuple[float, float]]:
    """The agreement of each strategy over every scored cell, and the main thresholds (those of the intervals)."""
    intervals = results[results["metric"] == "agreement_interval"]
    if intervals.empty:
        raise DataError(f"results.csv has no agreement_interval rows; they are written by {writer}")
    cuts = (float(intervals["cover_cut"].iloc[0]), float(intervals["height_cut"].iloc[0]))
    return intervals.set_index("strategy")["value"], cuts


def hazard_landscapes_figure(landscapes: pd.DataFrame, results: pd.DataFrame, path: str | Path, *,
                             labels: Mapping[str, str], notes: Mapping[str, str], command: str) -> Path:
    """Forest cells in the LiDAR group, per landscape: the embeddings against the land-cover map alone."""
    per = _per_landscape(landscapes, ("embeddings", "land cover"), SPACE_WRITER).sort_values("embeddings")
    cells = landscapes[landscapes["strategy"] == "embeddings"].set_index("landscape")["cells"]
    overall, _ = _overall(results, SPACE_WRITER)
    names = [f"{labels.get(n, n)}{' ' + notes[n] if n in notes else ''}  {int(cells[n]):,}" for n in per.index]
    plt = pyplot()
    from matplotlib.ticker import PercentFormatter  # noqa: PLC0415

    with compact_style():
        fig, ax = plt.subplots(figsize=(6.5, max(2.2, 0.6 + 0.16 * len(per))))
        y = np.arange(len(per))
        ax.hlines(y, per["land cover"] * 100, per["embeddings"] * 100, color=AXIS, linewidth=1.2, zorder=1)
        for strategy, colour, name in (("land cover", ORANGE, "Land-cover map only"), ("embeddings", BLUE, "Embeddings")):
            ax.scatter(per[strategy] * 100, y, s=30, color=colour, edgecolor="white", linewidth=0.9, zorder=3,
                       label=f"{name} (all cells {overall[strategy]:.0%})")
        ax.set_yticks(y, names)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.7, len(per) - 0.3)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_xlabel("Forest cells in the same hazard group as LiDAR")
        ax.text(-0.005, 1.0, "Forest cells", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MUTED)
        style_axes(ax, "x")
        ax.spines["left"].set_visible(False)
        handles, legend_names = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], legend_names[::-1], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
                  borderaxespad=0.2)
        return save(fig, path, command)


def update_plane_figure(results: pd.DataFrame, landscapes: pd.DataFrame, path: str | Path, *,
                        notes: Mapping[str, str], command: str) -> Path:
    """The updated map against the old map per landscape, and change caught against stability."""
    per = _per_landscape(landscapes, ("persistence", "update"), TIME_WRITER) * 100
    before, updated = per["persistence"], per["update"]
    _, main = _overall(results, TIME_WRITER)
    rows = results[results["metric"].isin(["changed_right", "false_change_rate"])
                   & results["strategy"].isin(list(PLANE_STRATEGIES))]
    if rows.empty:
        raise DataError(f"results.csv has no changed_right and false_change_rate rows; they are written by {TIME_WRITER}")
    plane = rows.pivot_table(index=["strategy", "cover_cut", "height_cut"], columns="metric", values="value")
    plane = (plane * 100).reset_index()
    pairs = len(plane[["cover_cut", "height_cut"]].drop_duplicates())
    plt = pyplot()
    from matplotlib.ticker import PercentFormatter  # noqa: PLC0415

    percent = PercentFormatter(decimals=0)
    with compact_style():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.15), gridspec_kw={"wspace": 0.38})
        lo = min(95.0, float(np.floor(min(before.min(), updated.min()) / 5) * 5))
        ax1.plot([lo, 100], [lo, 100], color=AXIS, linewidth=0.8, zorder=1)
        ax1.scatter(before, updated, s=24, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
        for name, text in notes.items():
            if name in per.index:
                ax1.annotate(f"{name} {text}", xy=(before[name], updated[name]), xytext=(10, -18),
                             textcoords="offset points", fontsize=7, color=INK2,
                             arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
        ax1.text(0.97, 0.03, f"{int((updated > before).sum())} of {len(per)} landscapes\nabove the 1:1 line",
                 transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
        ax1.set_xlim(lo, 100)
        ax1.set_ylim(lo, 100)
        ax1.set_xlabel("Old map unchanged")
        ax1.set_ylabel("Old map updated with embeddings")
        ax1.set_title("a   Cells in the new class, per landscape", loc="left", fontsize=8.5, fontweight="semibold",
                      color=INK)
        x_max = max(1.0, float(plane["false_change_rate"].max())) * 1.25
        y_max = max(10.0, float(plane["changed_right"].max())) * 1.15
        offsets = {"persistence": (6, 0), "shifted": (6, -6), "embeddings": (0, -9), "update": (6, 6)}
        for strategy, label in PLANE_STRATEGIES.items():
            group = plane[plane["strategy"] == strategy]
            at_main = group[(group["cover_cut"] == main[0]) & (group["height_cut"] == main[1])]
            if at_main.empty:
                continue
            m = at_main.iloc[0]
            colour = BLUE if strategy == "update" else MUTED
            x, y = m["false_change_rate"], m["changed_right"]
            ax2.plot([group["false_change_rate"].min(), group["false_change_rate"].max()], [y, y], color=colour,
                     linewidth=0.9, alpha=0.6, zorder=2)
            ax2.plot([x, x], [group["changed_right"].min(), group["changed_right"].max()], color=colour,
                     linewidth=0.9, alpha=0.6, zorder=2)
            ax2.scatter([x], [y], s=34, color=colour, edgecolor="white", linewidth=0.9, zorder=3)
            dx, dy = offsets[strategy]
            right_half = x > 0.45 * x_max  # the label of a point on the right goes to its left
            dy = abs(dy) if y < 0.15 * y_max else dy  # and that of a point near the axis above it
            ax2.annotate(label, xy=(x, y), xytext=(-abs(dx) if right_half else dx, dy), textcoords="offset points",
                         fontsize=7, color=INK if strategy == "update" else INK2,
                         va="bottom" if dy > 0 else "top" if dy < 0 else "center",
                         ha="right" if right_half else "center" if dx == 0 else "left",
                         fontweight="semibold" if strategy == "update" else "normal")
        ax2.set_xlim(-0.6, x_max)
        ax2.set_ylim(-3, y_max)
        ax2.set_xlabel("False-change rate: unchanged cells moved")
        ax2.set_ylabel("Changed cells put in their new class")
        ax2.annotate("better", xy=(0.56, 0.58), xytext=(0.78, 0.38), xycoords="axes fraction", fontsize=7,
                     color=MUTED, ha="center", arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.8})
        ax2.text(0.97, 0.97, f"Lines: range over the\n{pairs} threshold pairs", transform=ax2.transAxes, ha="right",
                 va="top", fontsize=6.5, color=MUTED)
        ax2.set_title("b   Change caught against stability", loc="left", fontsize=8.5, fontweight="semibold",
                      color=INK)
        for ax in (ax1, ax2):
            ax.set_box_aspect(1)
            ax.xaxis.set_major_formatter(percent)
            ax.yaxis.set_major_formatter(percent)
            style_axes(ax)
        return save(fig, path, command)


__all__ = [
    "PLANE_STRATEGIES",
    "SPACE_WRITER",
    "TIME_WRITER",
    "UPDATE_COLUMNS",
    "SpaceGroups",
    "UpdateClasses",
    "hazard_landscapes_figure",
    "hazard_maps_figure",
    "space_groups",
    "update_classes",
    "update_maps_figure",
    "update_plane_figure",
]
