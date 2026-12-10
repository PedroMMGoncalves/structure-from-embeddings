"""Figures of the result tables: scaling, scaling by region, map age, attribution and model heads.

Each function draws from tables the caller has read (``sfe figures`` reads
them from the run folders named on the command line) and writes one PNG
through ``figures.style.save``. The scaling-by-region, map-age, attribution
and model-head figures are the EGU 2027 poster figures, with their inputs
explicit and the counts in their titles taken from the tables. Colours follow
``base.palette``: categorical series in fixed order, neutral ink for text, a
muted dashed line for references.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import ConfigError, DataError
from ..base.palette import GRID, INK, INK2, MUTED, SERIES, SURFACE
from .style import clean, pyplot, save

SCALING_TITLE = "Error in landscapes that never train, against the number of random training landscapes"
SCALING_REGIONS_TITLE = "Local LiDAR is worth more than distant LiDAR"
MAP_AGE_TITLE = "An old LiDAR map stays current with this year's embeddings ({pairs} pairs)"
ATTRIBUTION_TITLE = "What explains where the model is right (1 km blocks, {landscapes} test landscapes)"
MODEL_HEADS_TITLE = "The model head matters, spatial context does not ({landscapes} landscapes, each left out)"
SCALING_TICKS = (6, 12, 25, 50, 100, 200)
SCALING_PANELS = (
    ("cover", "rmse", "Canopy cover error (0–1)"),
    ("height", "rmse", "Canopy height error (m)"),
    ("stype", "exact", "Structure type exactly right"),
)


def _scaling_curve(rows: pd.DataFrame, names: Collection[str], target: str, metric: str) -> pd.Series:
    """Mean over the test landscapes of each draw, then over the draws, by number of training landscapes."""
    sub = rows[rows["test"].isin(list(names)) & (rows["target"] == target) & (rows["metric"] == metric)]
    return sub.groupby(["k", "predictors"])["value"].mean().groupby("k").mean()


def _scaling_axis(ax: Any) -> None:
    """The log axis of random training landscapes, 6 to 200, with the poster's ticks."""
    ax.set_xscale("log")
    ax.set_xticks(SCALING_TICKS, [str(t) for t in SCALING_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("Random training landscapes", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)


def _check_colours(count: int, what: str) -> None:
    if count > len(SERIES):
        raise ConfigError(f"at most {len(SERIES)} {what}, one per colour of the palette; {count} given")


def scaling_figure(
    results: pd.DataFrame,
    regions: Mapping[str, Collection[str]],
    path: str | Path,
    *,
    references: Mapping[str, pd.DataFrame] | None = None,
    title: str | None = None,
    command: str,
) -> Path:
    """Cover error, height error and structure type against random training landscapes, one line per region.

    ``results`` are the rows of an ``sfe evaluate structure`` run (``experiment ==
    "scaling"`` is used); ``regions`` gives each region's test landscapes.
    ``references`` maps a region to the results of a run with the unseen or
    transfer experiment, drawn as a diamond at its mean number of training
    landscapes (the same models as the scaling rows).
    """
    rows = results[results["experiment"] == "scaling"]
    if rows.empty:
        raise DataError("the results have no scaling rows")
    _check_colours(len(regions), "regions")
    models = set(rows["model"])
    plt = pyplot()  # first, so that a missing matplotlib is reported with its extra
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.ticker import PercentFormatter  # noqa: PLC0415

    colours = dict(zip(regions, SERIES[: len(regions)], strict=True))
    fig, axes = plt.subplots(1, len(SCALING_PANELS), figsize=(15, 4.8), facecolor=SURFACE)
    for ax, (target, metric, label) in zip(axes, SCALING_PANELS, strict=True):
        clean(ax)
        scale = 100.0 if metric == "exact" else 1.0
        for region, names in regions.items():
            curve = _scaling_curve(rows, names, target, metric)
            if not curve.empty:
                ax.plot(curve.index, scale * curve.to_numpy(), color=colours[region], lw=2, marker="o", ms=6,
                        mec=SURFACE, mew=1.2)
            reference = (references or {}).get(region)
            if reference is None:
                continue
            ref = reference[reference["experiment"].isin(["unseen", "transfer"]) & reference["model"].isin(models)
                            & reference["test"].isin(list(names)) & (reference["target"] == target)
                            & (reference["metric"] == metric)]
            if not ref.empty:
                value = scale * ref.groupby("test")["value"].mean().mean()
                ax.plot([ref["k"].mean()], [value], ls="none", marker="D", ms=8, mfc="none", mec=colours[region],
                        mew=1.8)
        _scaling_axis(ax)
        if scale == 100.0:
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.set_title(label, loc="left", fontsize=11, color=INK)
    handles = [
        Line2D([], [], color=colours[region], lw=2, marker="o", ms=6, mec=SURFACE,
               label=f"{region} ({len(set(rows['test']) & set(names))})")
        for region, names in regions.items()
    ]
    if references:
        handles.append(Line2D([], [], ls="none", marker="D", ms=8, mfc="none", mec=INK2, mew=1.8,
                              label="reference run, at its mean number of training landscapes"))
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=len(handles), fontsize=10, labelcolor=INK)
    fig.suptitle(title or SCALING_TITLE, x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    return save(fig, path, command)


def scaling_regions_figure(
    pools: Mapping[str, pd.DataFrame],
    regions: Mapping[str, Collection[str]],
    path: str | Path,
    *,
    title: str | None = None,
    command: str,
) -> Path:
    """Structure type right against training landscapes, one panel per test region and one line per pool.

    ``pools`` maps a label to the results of a scaling run (at most one per
    ``SERIES`` colour); ``regions`` gives each region's test landscapes.
    """
    _check_colours(len(pools), "pools")
    if not regions:
        raise ConfigError("no region to test in")
    plt = pyplot()
    fig, grid = plt.subplots(1, len(regions), figsize=(13 / 3 * max(len(regions), 2), 4.4), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    axes = list(grid[0])
    for ax, (region, names) in zip(axes, regions.items(), strict=True):
        clean(ax)
        for colour, (label, results) in zip(SERIES[: len(pools)], pools.items(), strict=True):
            r = results[(results["experiment"] == "scaling") & results["test"].isin(list(names))
                        & (results["target"] == "stype") & (results["metric"] == "exact")]
            if r.empty:
                continue
            curve = r.groupby(["k", "predictors"])["value"].mean().groupby("k").mean()
            ax.plot(curve.index, 100 * curve.to_numpy(), color=colour, lw=2, marker="o", ms=7,
                    mec=SURFACE, mew=1.5, label=label)
            ax.annotate(f"{100 * curve.iloc[-1]:.0f}%", (curve.index[-1], 100 * curve.iloc[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        _scaling_axis(ax)
        ax.set_title(f"Tested in {region}", loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("Structure type exactly right (%)", color=MUTED)
    legend: dict[str, object] = {}
    for ax in axes:  # a pool without rows in one region still gets its entry
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            legend.setdefault(label, handle)
    fig.legend(list(legend.values()), list(legend), frameon=False, loc="lower center", ncol=max(len(legend), 1),
               fontsize=10, labelcolor=INK)
    fig.suptitle(title or SCALING_REGIONS_TITLE, x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return save(fig, path, command)


def map_age_figure(results: pd.DataFrame, path: str | Path, *, title: str | None = None, command: str) -> Path:
    """Error in changed cells against how many years the embeddings lag the later LiDAR (``sfe evaluate trajectory``)."""
    r = results[results["experiment"] == "trajectory"]
    if r.empty:
        raise DataError("the results have no trajectory rows")
    plt = pyplot()
    lags = sorted(int(k) for k in r["k"].dropna().unique())
    panels = (("cover (changed)", "rmse", "Cover error in changed cells (0-1)", 1.0),
              ("height (changed)", "rmse", "Height error in changed cells (m)", 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    for ax, (target, metric, panel, scale) in zip(axes, panels, strict=True):
        clean(ax)
        s = r[(r["target"] == target) & (r["metric"] == metric)]
        mean = s.groupby(["predictors", "k"])["value"].mean()
        strategies = set(mean.index.get_level_values(0))
        for colour, (strategy, label) in zip(SERIES, (("update", "Old LiDAR + embeddings of year Y"),
                                                       ("embeddings", "Embeddings of year Y only")),
                                              strict=False):
            if strategy not in strategies:
                continue
            curve = mean.loc[strategy]
            ax.plot(curve.index, scale * curve.to_numpy(), color=colour, lw=2, marker="o", ms=7,
                    mec=SURFACE, mew=1.5, label=label)
        if "persistence" in strategies:
            old = float(mean.loc["persistence"].iloc[0])
            ax.axhline(old, color=MUTED, lw=1.2, ls="--")
            ax.annotate("old LiDAR map, unchanged", (max(lags), old), xytext=(0, 5), textcoords="offset points",
                        ha="right", fontsize=9, color=MUTED)
        networks = {"mlp on the flight years": "Old LiDAR + embeddings of the later flight, network",
                    "mlp on the trajectory": "Network on every year"}
        for strategy, label in networks.items():
            if strategy in strategies:
                value = float(mean.loc[strategy].iloc[0])
                ax.plot([0], [value], ls="none", marker="D", ms=8, color=SERIES[2], mec=SURFACE, mew=1.5, label=label)
                break
        ax.set_xticks(range(max(lags) + 1))
        ax.set_xlabel("Years the embeddings lag the later LiDAR", color=MUTED)
        ax.set_title(panel, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, fontsize=10, labelcolor=INK)
    fig.suptitle(title or MAP_AGE_TITLE.format(pairs=r["test"].nunique()), x=0.02, ha="left", fontsize=13,
                 color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    return save(fig, path, command)


def attribution_figure(blocks: pd.DataFrame, path: str | Path, *, title: str | None = None, command: str) -> Path:
    """R^2 of each covariate group alone, and what is lost without it (``sfe evaluate attribution`` blocks).

    The partition is refitted from the blocks (5 landscape folds, seed 1977), with the buffer between
    blocks measured in the CRS each block records (``crs``) and the folds dealing the clusters of nearby
    landscapes it records (``cluster``); blocks written before those columns existed are taken to be in one
    CRS, every landscape its own cluster.
    """
    from ..experiments.attribution import REL_FLOOR_HEIGHT, partition  # noqa: PLC0415

    plt = pyplot()
    if "rel_err_height" not in blocks:  # tables written before relative errors existed
        blocks = blocks.assign(rel_err_height=blocks["err_height"] / blocks["veg_height"].clip(lower=REL_FLOOR_HEIGHT))
    responses = (("type_right", "Structure type right"), ("rel_err_height", "Relative height error"))
    crs_of = dict(zip(blocks["landscape"], blocks["crs"], strict=True)) if "crs" in blocks else None
    clusters = dict(zip(blocks["landscape"], blocks["cluster"], strict=True)) if "cluster" in blocks else None
    table = partition(blocks, responses=[r for r, _ in responses], crs_of=crs_of, clusters=clusters).set_index(
        ["response", "predictors"])["r2"]
    groups = ["vegetation", "climate", "soil", "terrain", "novelty"]
    names = {"novelty": "distance to training data"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True, facecolor=SURFACE)
    y = np.arange(len(groups))
    height = 0.36
    for ax, (kind, panel) in zip(axes, (("alone", "Explained by the group alone"),
                                        ("drop", "Lost when the group is removed")), strict=True):
        clean(ax)
        for i, (colour, (response, label)) in enumerate(zip(SERIES, responses, strict=False)):
            if kind == "alone":
                values = [table[(response, f"{g} alone")] for g in groups]
            else:
                values = [table[(response, "all")] - table[(response, f"all but {g}")] for g in groups]
            ax.barh(y + (i - 0.5) * height, np.clip(values, 0, None), height=height * 0.9, color=colour,
                    label=label)
        ax.set_yticks(y, [names.get(g, g) for g in groups])
        if ax is axes[0]:  # the y axis is shared: invert it once
            ax.invert_yaxis()
        ax.set_xlim(0, 0.8 if kind == "alone" else 0.45)
        ax.set_xlabel("R² in landscapes left out", color=MUTED)
        ax.set_title(panel, loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, fontsize=10, labelcolor=INK)
    fig.suptitle(title or ATTRIBUTION_TITLE.format(landscapes=blocks["landscape"].nunique()),
                 x=0.02, ha="left", fontsize=13, color=INK)
    fig.text(0.02, 0.0, "Negative R² drawn as zero.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    return save(fig, path, command)


def model_heads_figure(
    spatial: pd.DataFrame,
    mlp: pd.DataFrame | None,
    path: str | Path,
    *,
    title: str | None = None,
    command: str,
) -> Path:
    """Trees, sklearn MLP, one-cell network and CNN on the held-out landscapes.

    ``spatial`` is the results of ``sfe evaluate spatial``; ``mlp``, when given,
    those of an ``sfe evaluate structure`` run whose unseen rows of the ``mlp`` model are added.
    """
    parts = [spatial]
    if mlp is not None:
        m = mlp[(mlp["experiment"] == "unseen") & (mlp["model"] == "mlp")]
        parts.append(m.assign(predictors="sklearn MLP, per target"))
    r = pd.concat(parts, ignore_index=True)
    order = [("embeddings", "Trees"), ("sklearn MLP, per target", "MLP, one per target"),
             ("per-cell network", "Network, one cell, all targets"), ("cnn 15x15 cells", "CNN, 600 m around")]
    order = [(k, label) for k, label in order if k in set(r["predictors"])]
    if not order:
        raise DataError("the results have no model-head rows")
    plt = pyplot()
    panels = (("stype", "exact", "Structure type exactly right (%)", 100.0),
              ("height", "rmse", "Height error (m)", 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, facecolor=SURFACE)
    y = np.arange(len(order))
    for ax, (target, metric, panel, scale) in zip(axes, panels, strict=True):
        clean(ax)
        s = r[(r["target"] == target) & (r["metric"] == metric)]
        values = np.array([scale * s[s["predictors"] == k]["value"].mean() for k, _ in order])
        ax.barh(y, values, height=0.6, color=SERIES[0])
        for yi, v in zip(y, values, strict=True):
            text = f"{v:.1f}" if scale == 100.0 else f"{v:.2f}"
            ax.annotate(text, (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK)
        ax.set_yticks(y, [label for _, label in order])
        if ax is axes[0]:  # the y axis is shared: invert it once
            ax.invert_yaxis()
        finite = values[np.isfinite(values)]
        ax.set_xlim(0, (finite.max() if finite.size else 1.0) * 1.15)
        ax.set_title(panel, loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
    fig.suptitle(title or MODEL_HEADS_TITLE.format(landscapes=spatial["test"].nunique()),
                 x=0.02, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return save(fig, path, command)


__all__ = [
    "attribution_figure",
    "map_age_figure",
    "model_heads_figure",
    "scaling_figure",
    "scaling_regions_figure",
]
