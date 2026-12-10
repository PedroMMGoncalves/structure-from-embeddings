"""Figures of the structure experiments and of a predicted map.

Landscape maps (LiDAR beside the prediction, drawn by the evaluate run or
from its saved cells), the learning curve, skill per height layer and the
quicklook of a predicted GeoTIFF. Sequential quantities
use one blue ramp; the six structure types use a fixed categorical order;
text stays in neutral ink (``base.palette``, ``figures.style``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..base.palette import AXIS, GRID, INK, MUTED, RAMP, SERIES, SURFACE, TYPE_COLOURS
from .style import clean, pyplot, save

MAP_PANELS = (
    ("height", "Canopy height (m)", 0.0, 30.0),
    ("cover", "Canopy cover above 2 m", 0.0, 1.0),
    ("shrub", "Shrub-layer density, 0.5-2 m", 0.0, 1.2),
)
MODEL_LABELS = {"ridge": "Linear model (Ridge)", "trees": "Tree model", "mlp": "Small neural network",
                "net": "Multi-task network"}
# the title and prediction label of the maps of each held-out experiment, as `sfe evaluate structure` draws them
HELD_OUT_MAPS = {
    "unseen": ("{label}: LiDAR against a model trained only on the other landscapes",
               "Predicted from embeddings\n(test landscape, not used in training)"),
    "transfer": ("{label}: LiDAR against a model trained elsewhere",
                 "Predicted from embeddings\n(model trained on other landscapes only)"),
}
CURVE_TITLE = (
    "Error in a test landscape not used in training, as training landscapes are added (thin lines: each test "
    "landscape)"
)
LAYERS_TITLE = "How deep do the embeddings see?"


def landscape_maps(
    cells: pd.DataFrame,
    predictions: Mapping[str, np.ndarray],
    type_table: pd.DataFrame,
    path: str | Path,
    *,
    title: str,
    prediction_label: str,
    command: str,
) -> Path:
    """LiDAR (top row) beside the prediction (bottom row) for one landscape."""
    plt = pyplot()  # first, so that a missing matplotlib is reported with its extra
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: PLC0415

    rows = cells["row"].to_numpy() - cells["row"].min()
    cols = cells["col"].to_numpy() - cells["col"].min()

    def grid(values: np.ndarray) -> np.ndarray:
        out = np.full((rows.max() + 1, cols.max() + 1), np.nan)
        out[rows, cols] = values
        return out

    ramp = LinearSegmentedColormap.from_list("ramp", RAMP).with_extremes(bad=SURFACE)
    n_types = len(type_table)
    categories = ListedColormap(TYPE_COLOURS[:n_types]).with_extremes(bad=SURFACE)
    panels = [(t, label, lo, hi, ramp) for t, label, lo, hi in MAP_PANELS if t in predictions]
    panels.append(("stype", "Structure type", -0.5, n_types - 0.5, categories))
    fig, axes = plt.subplots(2, len(panels), figsize=(4 * len(panels), 9), facecolor=SURFACE)
    for j, (target, label, lo, hi, cmap) in enumerate(panels):
        pairs = (cells[target].to_numpy(dtype=float), np.asarray(predictions[target], dtype=float))
        for i, values in enumerate(pairs):
            ax = axes[i, j]
            image = ax.imshow(grid(values), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            clean(ax)
            if i == 0:
                ax.set_title(label, loc="left", fontsize=11, color=INK)
        if cmap is ramp:
            bar = fig.colorbar(
                image, ax=axes[:, j], orientation="horizontal", fraction=0.035, pad=0.03
            )
            bar.outline.set_visible(False)
            bar.ax.tick_params(colors=MUTED, length=0, labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLOURS[k]) for k in range(n_types)]
    names = [
        f"{k + 1}: {float(type_table['height'].iloc[k]):.0f} m, "
        f"cover {float(type_table['cover'].iloc[k]):.0%}"
        for k in range(n_types)
    ]
    fig.legend(
        handles, names, loc="lower right", bbox_to_anchor=(0.985, 0.005), ncol=2, frameon=False,
        fontsize=8, labelcolor=INK, title="Type: mean height, cover", title_fontsize=8,
    )
    axes[0, 0].set_ylabel("Airborne LiDAR", fontsize=11, color=INK)
    axes[1, 0].set_ylabel(prediction_label, fontsize=11, color=INK)
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, color=INK)
    return save(fig, path, command)


def saved_landscape_maps(
    cells: pd.DataFrame,
    type_table: pd.DataFrame,
    path: str | Path,
    *,
    landscape: str,
    model: str | None,
    label: str,
    title: str | None,
    command: str,
) -> Path:
    """``landscape_maps`` of one landscape and model from the cells of ``sfe evaluate structure --save-cells``.

    ``model`` None is the model of the evaluate run's maps
    (``experiments.routing.map_kind`` of the models in the order of the file,
    which is the order of ``--models``: trees when saved, else the first). The title
    and the label of the prediction row are those of the block's experiment
    (``HELD_OUT_MAPS``, ``{label}`` the landscape's label), as the evaluate
    run draws them; ``title`` replaces the title.
    """
    from ..experiments.routing import map_kind  # noqa: PLC0415
    from ..methods.models import OUTPUT_COLUMNS  # noqa: PLC0415

    needed = ["experiment", "landscape", "model", "row", "col", *OUTPUT_COLUMNS,
              *(f"pred_{target}" for target in OUTPUT_COLUMNS)]
    missing = [c for c in needed if c not in cells.columns]
    if missing:
        raise DataError(f"the saved cells have no columns {', '.join(missing)}; "
                        "they are written by sfe evaluate structure --save-cells")
    mine = cells[cells["landscape"] == landscape]
    if mine.empty:
        names = ", ".join(map(str, pd.unique(cells["landscape"])))
        raise DataError(f"no saved cells of landscape {landscape!r}; the run saved {names}")
    if model is None:
        model = map_kind([str(kind) for kind in pd.unique(cells["model"])])
    block = mine[mine["model"] == model]
    if block.empty:
        kinds = ", ".join(map(str, pd.unique(mine["model"])))
        raise DataError(f"no saved {model} predictions of {landscape}; the run saved {kinds}")
    experiment = str(block["experiment"].iloc[0])
    if experiment not in HELD_OUT_MAPS:
        raise DataError(f"saved cells of experiment {experiment!r}; landscape maps show {', '.join(HELD_OUT_MAPS)}")
    block = block[block["experiment"] == experiment].reset_index(drop=True)
    title_format, prediction_label = HELD_OUT_MAPS[experiment]
    predictions = {target: block[f"pred_{target}"].to_numpy() for target in OUTPUT_COLUMNS}
    return landscape_maps(
        block, predictions, type_table, path, title=title or title_format.format(label=label),
        prediction_label=prediction_label, command=command,
    )


def learning_curve_figure(curve: pd.DataFrame, path: str | Path, *, title: str, command: str) -> Path:
    """Unseen-landscape score against the number of training landscapes."""
    plt = pyplot()
    panels = (
        ("cover", "rmse", "Canopy cover error (0-1)"),
        ("height", "rmse", "Canopy height error (m)"),
        ("stype", "exact", "Structure type, share exactly right"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), facecolor=SURFACE)
    models = [m for m in MODEL_LABELS if m in set(curve["model"])]
    for ax, (target, metric, title) in zip(axes, panels, strict=True):
        clean(ax)
        for colour, model in zip(SERIES[: len(models)], models, strict=True):
            sub = curve[
                (curve["model"] == model) & (curve["target"] == target) & (curve["metric"] == metric)
            ]
            per_test = sub.pivot_table(index="k", columns="test", values="value")
            for name in per_test.columns:
                ax.plot(per_test.index, per_test[name], color=colour, lw=0.7, alpha=0.25)
            mean = per_test.mean(axis=1)
            ax.plot(
                mean.index, mean.to_numpy(), color=colour, lw=2, marker="o", ms=6,
                mec=SURFACE, mew=1.2, label=MODEL_LABELS[model],
            )
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Number of training landscapes", color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xticks(sorted(curve["k"].dropna().unique().astype(int)))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=max(len(labels), 1), fontsize=9,
               labelcolor=INK)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return save(fig, path, command)


def layer_skill_figure(layers: pd.DataFrame, path: str | Path, *, title: str, command: str) -> Path:
    """Skill per height layer, averaged over landscapes, with the height control."""
    plt = pyplot()
    order = list(dict.fromkeys(layers["target"]))
    subsets = (("all", "All cells"), ("open", "Open canopy"), ("closed", "Closed canopy"))
    panels = (
        ("r2_embeddings", "Skill from embeddings alone"),
        ("r2_beyond_height", "Skill left after canopy height and cover are removed"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, facecolor=SURFACE)
    positions = np.arange(len(order))
    for ax, (metric, title) in zip(axes, panels, strict=True):
        clean(ax)
        for colour, (subset, label) in zip(SERIES[: len(subsets)], subsets, strict=True):
            sub = layers[(layers["metric"] == metric) & (layers["predictors"] == subset)]
            values = sub.groupby("target")["value"].mean().reindex(order).to_numpy()
            ax.plot(
                values, positions, color=colour, lw=2, marker="o", ms=7,
                mec=SURFACE, mew=1.5, label=label,
            )
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xlim(-0.25, 1.0)
        ax.set_yticks(positions, order)
        ax.set_xlabel("R² (mean over landscapes, folds and seeds)", color=MUTED)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
    axes[0].set_ylabel("Height layer", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, fontsize=9, labelcolor=INK)
    fig.suptitle(title, x=0.06, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return save(fig, path, command)


def prediction_title(sidecar: str | Path) -> str:
    """The title of a predicted map's picture: its year and model kind from the sidecar JSON, when it exists."""
    path = Path(sidecar)
    if not path.is_file():
        return "Predicted canopy structure"
    description = json.loads(path.read_text(encoding="utf-8"))
    return f"Predicted canopy structure, {description['year']} ({description['model']} model)"


def prediction_quicklook(geotiff: str | Path, path: str | Path, *, title: str, command: str) -> Path:
    """A picture of a predicted map: one panel per band of the GeoTIFF."""
    import rasterio  # noqa: PLC0415

    plt = pyplot()  # first, so that a missing matplotlib is reported with its extra
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: PLC0415

    with rasterio.open(geotiff) as src:
        bands = {name: src.read(i) for i, name in enumerate(src.descriptions, 1)}
        nodata = src.nodata
        aspect = src.height / src.width
    ramp = LinearSegmentedColormap.from_list("ramp", RAMP).with_extremes(bad=SURFACE)
    categories = ListedColormap(TYPE_COLOURS).with_extremes(bad=SURFACE)
    panels = [(t, label, lo, hi, ramp) for t, label, lo, hi in MAP_PANELS if t in bands]
    panels.append(("stype", "Structure type (1 lowest, 6 tallest)", -0.5, len(TYPE_COLOURS) - 0.5, categories))
    width = 4.2 * len(panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(width, 4.2 * aspect + 1.6), facecolor=SURFACE)
    for ax, (band, label, lo, hi, cmap) in zip(axes, panels, strict=True):
        values = np.where(bands[band] == nodata, np.nan, bands[band])
        image = ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        clean(ax)
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, length=0, labelsize=8)
        if cmap is categories:
            bar.set_ticks(range(len(TYPE_COLOURS)), labels=[str(k + 1) for k in range(len(TYPE_COLOURS))])
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=INK)
    fig.text(
        0.02, 0.01, "Predicted from embeddings; not validated at this location.",
        fontsize=8, color=MUTED,
    )
    return save(fig, path, command)


__all__ = ["HELD_OUT_MAPS", "landscape_maps", "layer_skill_figure", "learning_curve_figure",
    "prediction_quicklook", "prediction_title", "saved_landscape_maps",
]
