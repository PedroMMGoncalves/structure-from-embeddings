"""The two structural hazard tests: in space and in time.

Space: each landscape is held out in turn; a model trained on the others
predicts cover and height, and the hazard group of the predicted structure
is compared with the group from LiDAR in the forest cells. The reference
strategy uses the land-cover map alone: each forest type takes the most
common LiDAR hazard group of that type in the other landscapes, at the
same thresholds, a tie going to the lower group.

Time: on landscapes flown twice, the per-cell predictions of
``sfe evaluate update --save-cells`` are classified into mapped classes (one
forest type plus the class outside forest). The new flight is the truth.
A cell has changed when its mapped class differs between the flights. The
strategy ``shifted`` adds to the old cover and height the mean change
between the flights in the landscapes outside the landscape's cluster; it
separates real change from a systematic difference between the two surveys.

Every interval resamples whole landscapes, never cells, because
neighbouring cells are not independent; where nearby landscapes form a
cluster (``methods.validation.landscape_clusters``: boxes closer than 5 km)
the interval resamples whole clusters, and the paired Wilcoxon test runs on
the mean gain of each cluster. The time test takes the clusters the update
test recorded in its cells (column ``cluster``), which also held them out
together.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import ConfigError, DataError
from ..base.runs import Run, open_run
from ..data.landscapes import Landscape, choose, load_registry
from ..data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ..methods.hazard import (
    COVER_CUT,
    COVER_CUTS,
    GROUP_LABELS,
    HEIGHT_CUT,
    HEIGHT_CUTS,
    check_thresholds,
    forest_type,
    hazard_group,
    mapped_class,
)
from ..methods.predictors import predictor_columns
from ..methods.results import HAZARD_COLUMNS
from ..methods.stats import (
    LANDSCAPE_BOOTSTRAP_REPS,
    LANDSCAPE_BOOTSTRAP_SEED,
    change_scores,
    cluster_label,
    group_scores,
    kappa_from_confusion,
    landscape_bootstrap,
    paired_gain,
)
from ..methods.validation import (
    BUFFER_M,
    CLUSTER_GAP_KM,
    cluster_record,
    drop_near,
    landscape_clusters,
)

SPACE_COLUMNS = ("landscape", "cell_id", "forest_type", "cover", "height", "pred_cover", "pred_height")


def _row(test: str, strategy: str, cuts: tuple[float, float], metric: str, value: float,
         low: float = float("nan"), high: float = float("nan")) -> dict[str, object]:
    return {"test": test, "strategy": strategy, "cover_cut": cuts[0], "height_cut": cuts[1], "metric": metric,
            "value": value, "low": low, "high": high}


# ----------------------------------------------------------------------------- space

def attach_forest_types(table: pd.DataFrame, landscapes: Sequence[Landscape], data_root: str | Path) -> pd.DataFrame:
    """Join the dominant COS class of each cell (``reference_40m.parquet``) and keep the forest cells."""
    from ..data.tables import require_table  # noqa: PLC0415

    by_name = {ls.name: ls for ls in landscapes}
    parts = []
    for name, part in table.groupby("landscape", sort=False):
        path = require_table(by_name[str(name)], data_root, "reference")
        reference = pd.read_parquet(path, columns=["cell_id", "cos_n4"])
        parts.append(part.merge(reference, on="cell_id", how="inner"))
    out = pd.concat(parts, ignore_index=True)
    out["forest_type"] = forest_type(out["cos_n4"])
    return out[out["forest_type"] != ""].reset_index(drop=True)


def space_predictions(landscapes: Sequence[Landscape], data_root: str | Path, kind: str = "trees",
                      max_train_cells: int | None = 6000, predictors: str = "embeddings",
                      log: Callable[[str], None] = print, buffer_m: float = BUFFER_M) -> pd.DataFrame:
    """Hold out each landscape: train on the others, predict cover and height in its forest cells.

    Training uses at most ``max_train_cells`` cells per landscape (every cell
    with None), drawn once with a fixed seed from all landscapes, the same for
    cover and height and for every predictor set. The cells of that draw
    within ``buffer_m`` of a cell of the held-out landscape, on the ground,
    do not train its model.
    """
    from ..data.baselines import add_baselines  # noqa: PLC0415
    from ..data.loading import load_landscapes  # noqa: PLC0415
    from ..methods.models import fit_outputs, predict_outputs  # noqa: PLC0415

    landscapes = list(landscapes)
    if len(landscapes) < 2:
        raise DataError("the space test needs at least two landscapes")
    data = load_landscapes(landscapes, data_root, float32=True)
    if predictors == "sentinel2":
        data = add_baselines(data, {ls.name: ls.directory(data_root) for ls in landscapes})
    features = predictor_columns(data, predictors)
    sample = cap_per_landscape(data, max_train_cells, seed=TRAINING_SAMPLE_SEED)
    crs_of = {ls.name: ls.crs for ls in landscapes}
    forest = attach_forest_types(data, landscapes, data_root)
    held = []
    for i, landscape in enumerate(landscapes, start=1):
        test = forest[forest["landscape"] == landscape.name]
        if test.empty:
            log(f"{landscape.name}: no forest cells")
            continue
        train = drop_near(sample[sample["landscape"] != landscape.name], data[data["landscape"] == landscape.name],
                          buffer_m, crs_of)
        models = fit_outputs(train, features, kind)
        predicted = predict_outputs(models, test, features)
        out = test[["landscape", "cell_id", "cos_n4", "forest_type", "cover", "height"]].assign(
            pred_cover=predicted["cover"].to_numpy(), pred_height=predicted["height"].to_numpy())
        held.append(out[np.isfinite(out["pred_cover"]) & np.isfinite(out["pred_height"])])
        log(f"{landscape.name}: {len(held[-1])} forest cells ({i} of {len(landscapes)})")
    if not held:
        raise DataError("no forest cells in any landscape")
    result: pd.DataFrame = pd.concat(held, ignore_index=True)
    return result


def modal_hazard_groups(cells: pd.DataFrame, cover_cut: float, height_cut: float) -> np.ndarray:
    """Land-cover baseline: the most common LiDAR hazard group of each forest type in the other landscapes.

    The groups are those of the LiDAR cover and height at ``cover_cut`` and
    ``height_cut``; a tie between groups goes to the lower group. Two
    structures can share a group, so the modal group is the best single
    guess of the group, which the modal structure is not. A forest type
    absent from the other landscapes gets no guess (0).
    """
    lidar = hazard_group(cells["forest_type"], cells["cover"], cells["height"], cover_cut, height_cut)
    types = cells["forest_type"].to_numpy()
    land = cells["landscape"].to_numpy()
    guess = np.zeros(len(cells), dtype=np.int8)
    for name in pd.unique(land):
        me = land == name
        known = ~me & (lidar > 0)
        counts = pd.crosstab(pd.Series(types[known], name="type"), pd.Series(lidar[known], name="group"))
        # idxmax takes the first of the largest counts, and the columns are the groups in increasing order
        modal = counts.idxmax(axis=1) if len(counts) else pd.Series(dtype=int)
        guess[me] = pd.Series(types[me]).map(modal).fillna(0).to_numpy(dtype=np.int8)
    return guess


def cell_clusters(cells: pd.DataFrame, clusters: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """The cluster of each landscape of ``cells``: ``clusters`` when given, else the ``cluster`` column, else None.

    None stands for every landscape its own cluster.
    """
    if clusters is not None:
        return dict(clusters)
    if "cluster" in cells.columns:
        return dict(zip(cells["landscape"], cells["cluster"], strict=True))
    return None


def score_space(cells: pd.DataFrame, cover_cuts: Sequence[float] = COVER_CUTS,
                height_cuts: Sequence[float] = HEIGHT_CUTS, main: tuple[float, float] = (COVER_CUT, HEIGHT_CUT),
                reps: int = LANDSCAPE_BOOTSTRAP_REPS, seed: int = LANDSCAPE_BOOTSTRAP_SEED,
                clusters: Mapping[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    """Scores of the embeddings and of the land-cover baseline against the LiDAR group.

    The intervals resample whole clusters of landscapes (``cell_clusters``:
    ``clusters``, else the ``cluster`` column of ``cells``), and landscapes
    without one are each their own cluster.
    """
    missing = [c for c in SPACE_COLUMNS if c not in cells.columns]
    if missing:
        raise DataError(f"the space test needs columns {', '.join(missing)}")
    check_thresholds(*main)
    units = cell_clusters(cells, clusters)
    rows, per_landscape, confusion = [], [], []
    land = cells["landscape"].to_numpy()
    for cuts in itertools.product(cover_cuts, height_cuts):
        truth = hazard_group(cells["forest_type"], cells["cover"], cells["height"], *cuts)
        guesses = {"embeddings": hazard_group(cells["forest_type"], cells["pred_cover"], cells["pred_height"], *cuts),
                   "land cover": modal_hazard_groups(cells, *cuts)}
        valid = (truth > 0) & (guesses["embeddings"] > 0)
        for strategy, guess in guesses.items():
            for metric, value in group_scores(truth[valid], guess[valid]).items():
                rows.append(_row("space", strategy, cuts, metric, value))
        if cuts != tuple(main):
            continue
        agreement = {}
        for strategy, guess in guesses.items():
            t, g, names = truth[valid], guess[valid], land[valid]
            counts = pd.DataFrame({"landscape": names, "n": 1, "right": (t == g).astype(int)})
            for i, j in itertools.product(GROUP_LABELS, GROUP_LABELS):
                counts[f"c{i}{j}"] = ((t == i) & (g == j)).astype(int)
            counts = counts.groupby("landscape").sum()
            cm_columns = [f"c{i}{j}" for i, j in itertools.product(GROUP_LABELS, GROUP_LABELS)]
            low, high = landscape_bootstrap(counts, lambda s: s["right"] / s["n"], reps, seed, units)
            rows.append(_row("space", strategy, cuts, "agreement_interval", float(counts["right"].sum()
                                                                                  / counts["n"].sum()), low, high))
            def pooled_kappa(s: pd.Series, columns: list[str] = cm_columns) -> float:
                return kappa_from_confusion(s[columns].to_numpy(dtype=float).reshape(4, 4))

            low, high = landscape_bootstrap(counts, pooled_kappa, reps, seed, units)
            rows.append(_row("space", strategy, cuts, "kappa_interval",
                             kappa_from_confusion(counts[cm_columns].sum().to_numpy().reshape(4, 4)), low, high))
            agreement[strategy] = counts["right"] / counts["n"]
            per_landscape.append(pd.DataFrame({"strategy": strategy, "landscape": counts.index,
                                               "cells": counts["n"].to_numpy(),
                                               "agreement": agreement[strategy].to_numpy()}))
            table = pd.crosstab(pd.Series(t, name="lidar"), pd.Series(g, name="predicted"))
            long = table.reset_index().melt(id_vars="lidar", var_name="predicted", value_name="cells")
            confusion.append(long.assign(strategy=strategy))
        both = pd.DataFrame({"landscape": land[valid], "n": 1,
                             "first": (truth[valid] == guesses["embeddings"][valid]).astype(int),
                             "second": (truth[valid] == guesses["land cover"][valid]).astype(int)})
        both = both.groupby("landscape").sum()
        low, high = landscape_bootstrap(both, lambda s: (s["first"] - s["second"]) / s["n"], reps, seed, units)
        rows.append(_row("space", "embeddings - land cover", cuts, "agreement_difference",
                         float((both["first"] - both["second"]).sum() / both["n"].sum()), low, high))
        gain = paired_gain(agreement["embeddings"], agreement["land cover"], reps, seed, units)
        rows.append(_row("space", "embeddings - land cover", cuts, "landscape_median_gain", gain["median"],
                         gain["low"], gain["high"]))
        rows.append(_row("space", "embeddings - land cover", cuts, "wilcoxon_p", gain["wilcoxon_p"]))
        rows.append(_row("space", "embeddings - land cover", cuts, "landscapes_better", gain["better"]))
    return {"results": pd.DataFrame(rows, columns=list(HAZARD_COLUMNS)),
            "landscapes": pd.concat(per_landscape, ignore_index=True) if per_landscape else pd.DataFrame(),
            "confusion": pd.concat(confusion, ignore_index=True) if confusion else pd.DataFrame()}


# ----------------------------------------------------------------------------- time

def shifted_old_structure(cells: pd.DataFrame,
                          clusters: Mapping[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Old cover and height plus the mean change between the flights in the other landscapes.

    "Other" leaves out the landscape's whole cluster of nearby landscapes
    (``cell_clusters``: ``clusters``, else the ``cluster`` column), as the
    folds of the update test do; every landscape alone leaves out only itself.
    """
    units = cell_clusters(cells, clusters)
    land = cells["landscape"]
    unit = land.map(cluster_label(units)) if units is not None else land
    out = []
    for name in ("cover", "height"):
        change = cells[f"new_{name}"] - cells[f"old_{name}"]
        sums = change.groupby(unit).agg(["sum", "count"])
        others = (sums["sum"].sum() - sums["sum"]) / (sums["count"].sum() - sums["count"])
        out.append((cells[f"old_{name}"] + unit.map(others)).to_numpy(dtype=float))
    return np.clip(out[0], 0.0, 1.0), out[1]


def time_strategies(cells: pd.DataFrame,
                    clusters: Mapping[str, Any] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Cover and height of every strategy: the saved ones plus ``shifted`` (``shifted_old_structure``)."""
    found = {}
    for column in cells.columns:
        if column.endswith(" cover") and column.replace(" cover", " height") in cells.columns:
            name = column.removesuffix(" cover")
            found[name] = (cells[column].to_numpy(dtype=float), cells[f"{name} height"].to_numpy(dtype=float))
    if not found:
        raise DataError("no strategy columns ('<strategy> cover', '<strategy> height'); "
                        "write them with `sfe evaluate update --save-cells --targets cover,height`")
    found["shifted"] = shifted_old_structure(cells, clusters)
    return found


def _update_against_lidar_only(truth: np.ndarray, before: np.ndarray, guesses: dict[str, np.ndarray],
                               valid: np.ndarray, land: np.ndarray, cuts: tuple[float, float], reps: int,
                               seed: int, units: Mapping[str, Any] | None) -> list[dict[str, object]]:
    """Paired differences update - lidar only on the same cells, with landscape bootstrap intervals."""
    ok = valid & (guesses["update"] >= 0) & (guesses["lidar only"] >= 0)
    t, b = truth[ok], before[ok]
    real = t != b
    update_right, lidar_right = guesses["update"][ok] == t, guesses["lidar only"][ok] == t
    counts = pd.DataFrame({"landscape": land[ok], "n": 1, "real": real.astype(int),
                           "update": update_right.astype(int), "lidar": lidar_right.astype(int),
                           "update_real": (real & update_right).astype(int),
                           "lidar_real": (real & lidar_right).astype(int)}).groupby("landscape").sum()
    pooled = counts.sum()
    statistics: dict[str, Callable[[pd.Series], float]] = {
        "agreement_difference": lambda s: (s["update"] - s["lidar"]) / s["n"],
        "changed_right_difference": lambda s: (s["update_real"] - s["lidar_real"]) / s["real"],
    }
    rows = []
    for metric, stat in statistics.items():
        low, high = landscape_bootstrap(counts, stat, reps, seed, units)
        rows.append(_row("time", "update - lidar only", cuts, metric, float(stat(pooled)), low, high))
    return rows


def score_time(cells: pd.DataFrame, cover_cuts: Sequence[float] = COVER_CUTS,
               height_cuts: Sequence[float] = HEIGHT_CUTS, main: tuple[float, float] = (COVER_CUT, HEIGHT_CUT),
               forest: str = "diverse", reps: int = LANDSCAPE_BOOTSTRAP_REPS,
               seed: int = LANDSCAPE_BOOTSTRAP_SEED, clusters: Mapping[str, Any] | None = None
               ) -> dict[str, pd.DataFrame]:
    """Scores of each strategy against the mapped class of the new flight.

    The intervals and paired gains resample whole clusters of landscapes
    (``cell_clusters``: ``clusters``, else the ``cluster`` column the update
    test writes into its cells); landscapes without one are each their own
    cluster.
    """
    needed = ["landscape", "old_cover", "old_height", "new_cover", "new_height"]
    missing = [c for c in needed if c not in cells.columns]
    if missing:
        raise DataError(f"the time test needs columns {', '.join(missing)}")
    check_thresholds(*main)
    strategies = time_strategies(cells, clusters)
    land = cells["landscape"].to_numpy()
    units = cell_clusters(cells, clusters)
    rows, per_landscape = [], []
    for cuts in itertools.product(cover_cuts, height_cuts):
        truth = mapped_class(cells["new_cover"], cells["new_height"], *cuts, forest=forest)
        before = mapped_class(cells["old_cover"], cells["old_height"], *cuts, forest=forest)
        guesses = {name: mapped_class(c, h, *cuts, forest=forest) for name, (c, h) in strategies.items()}
        valid = (truth >= 0) & (before >= 0)
        rows.append(_row("time", "all", cuts, "share_changed", float((truth != before)[valid].mean())))
        for name, guess in guesses.items():
            ok = valid & (guess >= 0)
            for metric, value in change_scores(truth[ok], before[ok], guess[ok]).items():
                rows.append(_row("time", name, cuts, metric, value))
        if cuts != tuple(main):
            continue
        agreement = {}
        for name, guess in guesses.items():
            ok = valid & (guess >= 0)
            t, b, g = truth[ok], before[ok], guess[ok]
            real, moved, right = t != b, g != b, g == t
            counts = pd.DataFrame({"landscape": land[ok], "n": 1, "right": right.astype(int),
                                   "real": real.astype(int), "real_right": (real & right).astype(int),
                                   "tp": (real & moved).astype(int), "fp": (~real & moved).astype(int),
                                   "tn": (~real & ~moved).astype(int)}).groupby("landscape").sum()
            statistics: dict[str, Callable[[pd.Series], float]] = {
                "agreement": lambda s: s["right"] / s["n"],
                "changed_right": lambda s: s["real_right"] / s["real"],
                "change_precision": lambda s: s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else np.nan,
                "false_change_rate": lambda s: s["fp"] / (s["fp"] + s["tn"]),
                "change_f1": lambda s: 2 * s["tp"] / (2 * s["tp"] + s["fp"] + s["real"] - s["tp"]),
            }
            pooled = counts.sum()
            for metric, stat in statistics.items():
                low, high = landscape_bootstrap(counts, stat, reps, seed, units)
                rows.append(_row("time", name, cuts, f"{metric}_interval", float(stat(pooled)), low, high))
            agreement[name] = counts["right"] / counts["n"]
            per_landscape.append(pd.DataFrame({"strategy": name, "landscape": counts.index,
                                               "cells": counts["n"].to_numpy(),
                                               "agreement": agreement[name].to_numpy()}))
        if "persistence" in agreement:
            for name in agreement:
                if name == "persistence":
                    continue
                gain = paired_gain(agreement[name], agreement["persistence"], reps, seed, units)
                label = f"{name} - persistence"
                rows.append(_row("time", label, cuts, "landscape_median_gain", gain["median"], gain["low"],
                                 gain["high"]))
                rows.append(_row("time", label, cuts, "wilcoxon_p", gain["wilcoxon_p"]))
                rows.append(_row("time", label, cuts, "landscapes_better", gain["better"]))
        if {"update", "lidar only"} <= guesses.keys():
            rows += _update_against_lidar_only(truth, before, guesses, valid, land, cuts, reps, seed, units)
            gain = paired_gain(agreement["update"], agreement["lidar only"], reps, seed, units)
            rows.append(_row("time", "update - lidar only", cuts, "landscape_median_gain", gain["median"],
                             gain["low"], gain["high"]))
            rows.append(_row("time", "update - lidar only", cuts, "wilcoxon_p", gain["wilcoxon_p"]))
            rows.append(_row("time", "update - lidar only", cuts, "landscapes_better", gain["better"]))
        changed = valid & (truth != before)
        kinds = np.select([(before == 0) & (truth > 0), (before > 0) & (truth == 0)],
                          ["into forest", "out of forest"], "between groups")
        for kind in ("between groups", "into forest", "out of forest"):
            sel = changed & (kinds == kind)
            rows.append(_row("time", "all", cuts, f"share_of_changes_{kind.replace(' ', '_')}",
                             float(sel.sum() / changed.sum()) if changed.any() else float("nan")))
            if "update" in guesses and sel.any():
                rows.append(_row("time", "update", cuts, f"changed_right_{kind.replace(' ', '_')}",
                                 float((guesses["update"] == truth)[sel].mean())))
        stable = valid & (truth == before)
        for k in sorted(set(before[stable].tolist())):
            sel = stable & (before == k)
            for name in ("cover", "height"):
                change = (cells[f"new_{name}"] - cells[f"old_{name}"]).to_numpy()[sel]
                rows.append(_row("time", "all", cuts, f"stable_class_{k}_{name}_change", float(change.mean())))
    return {"results": pd.DataFrame(rows, columns=list(HAZARD_COLUMNS)),
            "landscapes": pd.concat(per_landscape, ignore_index=True) if per_landscape else pd.DataFrame()}


def summary_text(results: pd.DataFrame, test: str, unit: str = "landscapes") -> str:
    """The main scores as a short text table; ``unit`` names what the intervals resample."""
    main = results[(results["cover_cut"] == COVER_CUT) & (results["height_cut"] == HEIGHT_CUT)]
    if test == "space":
        metrics = ["agreement", "kappa", "kappa_linear", "macro_f1", "recall_4", "mean_abs_group_error"]
    else:
        metrics = ["agreement", "changed_right", "unchanged_kept", "change_precision", "change_f1", "mcc"]
    table = main[main["metric"].isin(metrics)].pivot_table(index="strategy", columns="metric", values="value")
    intervals = main[main["metric"].str.endswith(("_interval", "_difference", "_gain"))]
    lines = [table.reindex(columns=[m for m in metrics if m in table.columns]).round(3).to_string(), "",
             f"Intervals (95%, resampling {unit}):"]
    for _, r in intervals.iterrows():
        lines.append(f"  {r['strategy']}: {r['metric']} {r['value']:.3f} ({r['low']:.3f} to {r['high']:.3f})")
    return "\n".join(lines) + "\n"


def _add_space_inputs(run: Run, panel: Sequence[Landscape], data_root: str | Path, predictors: str) -> None:
    """The tables the space test read: each landscape's main and reference tables, and its baselines for
    ``sentinel2``; the main table under the landscape's name, the others under ``<name>/<table key>``."""
    from ..data.tables import TABLES, table_inputs  # noqa: PLC0415

    side = ("reference", "baselines") if predictors == "sentinel2" else ("reference",)
    for landscape in panel:
        for key, path in table_inputs(landscape, data_root).items():
            run.add_input(key, path)
        for table in side:
            run.add_input(f"{landscape.name}/{table}", landscape.directory(data_root) / TABLES[table].file)


def run_hazard(
    test: str,
    registry: Sequence[Path],
    data_root: str | Path,
    output: Path,
    *,
    cells: Path | None,
    model: str,
    max_train_cells: int | None,
    predictors: str,
    forest: str,
    reps: int,
    arguments: Mapping[str, Any],
    log: Callable[[str], None],
) -> str:
    """``sfe evaluate hazard``: the space or time test, written to ``output``; returns the summary.

    The arguments are checked before the run opens (``open_run`` creates the
    folder), so a rejected request writes nothing and is a ``ConfigError``; a
    failure after that leaves an error manifest. The registry files are read
    only by the space test that fits its models.
    """
    from ..methods.hazard import GROUPS  # noqa: PLC0415 - imported here, the constants keep their home module
    from ..methods.predictors import PREDICTOR_SETS  # noqa: PLC0415

    if test not in ("space", "time"):
        raise ConfigError(f"--test must be space or time, got {test!r}")
    if test == "time" and cells is None:
        raise ConfigError("--test time scores the cells.parquet of `sfe evaluate update --save-cells`; "
                          "give it with --cells")
    if test == "time" and forest not in GROUPS:
        raise ConfigError(f"--forest must be one of {', '.join(GROUPS)}, not {forest!r}")
    if test == "space" and cells is None and predictors not in PREDICTOR_SETS:
        raise ConfigError(f"--predictors must be one of {', '.join(PREDICTOR_SETS)}, not {predictors!r}")
    parameters: dict[str, Any] = {"cover_cuts": list(COVER_CUTS), "height_cuts": list(HEIGHT_CUTS)}
    with open_run(
        output / "manifest.json",
        command="evaluate hazard",
        config={"test": test, "model": model, "max_train_cells": max_train_cells, "predictors": predictors,
                "forest": forest, "bootstrap": reps},
        arguments=arguments,
        seeds={"bootstrap": LANDSCAPE_BOOTSTRAP_SEED, "training_sample": 0},
        routing={"model": model},
        parameters=parameters,
    ) as run:
        if cells is not None:
            run.add_input("cells", cells)
            table = pd.read_parquet(cells)
            units = cell_clusters(table)
            gap = None  # the clusters the cells carry
        else:
            panel = choose(load_registry(registry), None, data_root, built=True, test_only=False, pool=False)
            log(f"space test on {len(panel)} landscape(s)")
            table = space_predictions(panel, data_root, kind=model, max_train_cells=max_train_cells,
                                      predictors=predictors, log=log)
            _add_space_inputs(run, panel, data_root, predictors)
            gap = CLUSTER_GAP_KM
            units = landscape_clusters(panel, gap)
            table["cluster"] = table["landscape"].map(units).to_numpy()
            table.to_parquet(run.path("cells.parquet"), index=False)
        scored = (score_time(table, forest=forest, reps=reps, clusters=units) if test == "time"
                  else score_space(table, reps=reps, clusters=units))
        if units is not None:
            parameters.update(cluster_record({n: units[n] for n in dict.fromkeys(table["landscape"])}, gap))
        clustered = units is not None and len(set(units.values())) < len(units)
        for name, frame in scored.items():
            frame.to_csv(run.path(f"{name}.csv"), index=False)
        summary = summary_text(scored["results"], test,
                               "clusters of nearby landscapes" if clustered else "landscapes")
        run.path("summary.txt").write_text(summary, encoding="utf-8")
    return summary


__all__ = [
    "attach_forest_types",
    "cell_clusters",
    "modal_hazard_groups",
    "run_hazard",
    "score_space",
    "score_time",
    "shifted_old_structure",
    "space_predictions",
    "summary_text",
    "time_strategies",
]
