"""The unseen-landscape test of a model: a record that informs and never blocks (specification 5.7).

Each training landscape is predicted by a model of the same family,
settings, training cap and typology, trained on the other landscapes
without their cells within ``BUFFER_M`` of a cell of it on the ground
(``methods.validation.far_from``, the rule of the held-out experiments): a
neighbour still trains with its far cells. Up to ``LEAVE_ONE_OUT_MAX``
landscapes each one is left out in turn; above that, ``GROUPED_FOLDS``
folds of whole landscapes. A fold left without a training cell is not
tested and says so; the test of a model none of whose folds can be tested
raises ``Untestable``, and the model stays usable. The scores are those of the unseen-landscape experiment
(``methods.stats``): R², RMSE and bias per target and the type agreement,
each with a 95% interval from resampling 1 km blocks of the landscape, then
their minimum, median and maximum over landscapes. With forest inputs the
record also holds the agreement of the hazard groups (LiDAR structure
against predicted structure, on forest cells) and the recall of each group.

Under ``MIN_LANDSCAPES`` landscapes there is no test, and the model is
still usable: its products say that its error is unknown.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..data.landscapes import Landscape
from ..data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ..data.targets import CONTINUOUS_TARGETS, TYPE_TARGET
from ..methods.families.base import Family
from ..methods.hazard import GROUP_LABELS, GROUPS, hazard_group
from ..methods.stats import (
    BLOCK_BOOTSTRAP_REPS,
    BLOCK_BOOTSTRAP_SEED,
    class_scores,
    regression_scores,
)
from ..methods.validation import BUFFER_M, block_labels, far_from
from .context_inputs import make_estimator

SCHEMA = 1
MIN_LANDSCAPES = 3
FEW_LANDSCAPES = 8  # from MIN_LANDSCAPES up to this, not included: the ranges are wide
LEAVE_ONE_OUT_MAX = 12
GROUPED_FOLDS = 10
FOLD_SEED = 1977
BLOCK_M = 1000.0
METRICS = ("r2", "rmse", "bias")
TYPE_METRICS = ("exact", "within_one")
FEW_WARNING = "few landscapes: wide ranges"
UNTESTABLE_WARNING = "{n} landscapes: trained but not testable; its error is unknown"
DESIGN = ("unseen landscapes: each predicted by a model trained on the others, without their cells within "
          "{buffer:g} m of it")


class Untestable(DataError):
    """No landscape could be tested (every training cell lies within the buffer of the tested cells); the model
    stays usable."""


@dataclass(frozen=True)
class ForestInputs:
    """A forest-type layer for the hazard part of the test: the layer, its field and the mapping table."""

    path: Path
    layer: str
    field: str
    table: Path


def box_distance_m(a: Sequence[float], b: Sequence[float]) -> float:
    """The gap between two WGS84 boxes in metres (0 when they touch or overlap), on a local flat Earth."""
    latitude = math.radians((a[1] + a[3] + b[1] + b[3]) / 4.0)
    dx = max(0.0, b[0] - a[2], a[0] - b[2]) * 111_320.0 * math.cos(latitude)
    dy = max(0.0, b[1] - a[3], a[1] - b[3]) * 110_540.0
    return math.hypot(dx, dy)


def fold_groups(names: Sequence[Any]) -> list[list[Any]]:
    """The tested names of each fold: one landscape at a time up to 12, else 10 grouped folds (seeded)."""
    names = list(names)
    if len(names) <= LEAVE_ONE_OUT_MAX:
        return [[name] for name in names]
    order = np.random.default_rng(FOLD_SEED).permutation(len(names))
    return [[names[i] for i in sorted(order[k::GROUPED_FOLDS])] for k in range(GROUPED_FOLDS)]


def folds(landscapes: Sequence[Landscape], buffer_m: float = BUFFER_M) -> list[tuple[list[str], list[str]]]:
    """``(tested, training)`` names of each fold (``fold_groups``), training leaving out whole neighbours.

    The training names of a fold leave out every landscape whose box lies
    within ``buffer_m`` of a tested one. This is the rule of the update test
    (``maps.update``), whose paired tables have no map coordinates; the
    unseen-landscape test leaves out cells instead (``unseen_test``).
    """
    names = [ls.name for ls in landscapes]
    boxes = {ls.name: ls.bbox for ls in landscapes}
    out = []
    for tested in fold_groups(names):
        training = [n for n in names if n not in tested
                    and all(box_distance_m(boxes[n], boxes[t]) > buffer_m for t in tested)]
        out.append((tested, training))
    return out


def _span(values: Sequence[float]) -> dict[str, float | None]:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return {"min": None, "median": None, "max": None}
    return {"min": min(finite), "median": float(np.median(finite)), "max": max(finite)}


def _intervals(truth: Mapping[str, np.ndarray], guess: Mapping[str, np.ndarray], blocks: np.ndarray,
               n_boot: int) -> dict[str, dict[str, tuple[float, float]]]:
    """Block-bootstrap 95% intervals of every score, on the resamples of ``methods.stats.block_bootstrap``."""
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    if n_boot <= 0 or len(groups) < 2:
        return {}
    rng = np.random.default_rng(BLOCK_BOOTSTRAP_SEED)
    values: dict[str, dict[str, list[float]]] = {target: {} for target in truth}
    for _ in range(n_boot):
        index = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        for target in truth:
            scorer = class_scores if target == TYPE_TARGET else regression_scores
            for metric, value in scorer(truth[target][index], guess[target][index]).items():
                if np.isfinite(value):
                    values[target].setdefault(metric, []).append(value)
    return {target: {metric: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
                     for metric, v in metrics.items() if v} for target, metrics in values.items()}


def landscape_scores(test: pd.DataFrame, predicted: Mapping[str, np.ndarray], *,
                     n_boot: int = BLOCK_BOOTSTRAP_REPS, block_m: float = BLOCK_M) -> dict[str, Any]:
    """The scores of one landscape, each ``{"value", "low", "high"}``."""
    truth = {target: test[target].to_numpy() for target in predicted}
    blocks = block_labels(test[["x_center", "y_center"]].to_numpy(), block_m)
    bands = _intervals(truth, predicted, blocks, n_boot)
    scores: dict[str, Any] = {}
    for target, guess in predicted.items():
        scorer = class_scores if target == TYPE_TARGET else regression_scores
        scores[target] = {metric: {"value": float(value), "low": bands.get(target, {}).get(metric, (None, None))[0],
                                   "high": bands.get(target, {}).get(metric, (None, None))[1]}
                          for metric, value in scorer(truth[target], guess).items()}
    return scores


def cell_forest_types(part: pd.DataFrame, crs: str, forest: ForestInputs, table: Mapping[str, str],
                      cell_m: float = 40.0) -> np.ndarray:
    """The forest type of each cell of one landscape from a forest layer and its table; ``""`` elsewhere."""
    from ..data.forest import NOT_A_FOREST_TYPE, dominant_values  # noqa: PLC0415

    x, y = part["x_center"].to_numpy(float), part["y_center"].to_numpy(float)
    left, top = x.min() - cell_m / 2.0, y.max() + cell_m / 2.0
    cols = np.rint((x - left - cell_m / 2.0) / cell_m).astype(int)
    rows = np.rint((top - cell_m / 2.0 - y) / cell_m).astype(int)
    try:
        values = dominant_values(forest.path, layer=forest.layer, field_name=forest.field, left=left, top=top,
                                 n_rows=int(rows.max()) + 1, n_cols=int(cols.max()) + 1, cell_m=cell_m, crs=crs)
    except DataError:  # no polygon of the layer on this landscape
        return np.full(len(part), "", dtype=object)
    kinds = np.array([table.get(str(v), "") for v in values[rows, cols]], dtype=object)
    return np.where(kinds == NOT_A_FOREST_TYPE, "", kinds).astype(object)


def _hazard_block(rows: Sequence[dict[str, Any]], pooled: Mapping[int, list[int]], forest: ForestInputs,
                  table_sha256: str) -> dict[str, Any]:
    recall = {}
    for group in GROUP_LABELS:
        cells, hits = pooled.get(group, [0, 0])
        recall[str(group)] = {"cells": cells, "recall": hits / cells if cells else None}
    return {"layer": str(forest.path), "layer_name": forest.layer, "field": forest.field, "table": str(forest.table),
            "table_sha256": table_sha256, "agreement": _span([r["hazard"]["agreement"] for r in rows
                                                              if r.get("hazard") and r["hazard"]["cells"]]),
            "recall": recall,
            "rule": "LiDAR-derived groups against predicted groups, on forest cells (methods.hazard, default cuts)"}


def unseen_test(
    data: pd.DataFrame,
    landscapes: Sequence[Landscape],
    *,
    family: Family,
    settings: Mapping[str, object],
    features: Sequence[str],
    cap: int | None,
    device: str = "cpu",
    threads: int = 1,
    forest: ForestInputs | None = None,
    n_boot: int = BLOCK_BOOTSTRAP_REPS,
    progress: Callable[[int, int, str], None] = lambda done, total, message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """The test record of a model (``test.json``); ``data`` holds the training cells with their type codes.

    The model of a fold trains on the other landscapes without their cells
    within ``BUFFER_M`` of a tested cell on the ground, then capped
    (``cap`` per landscape). Each tested row records the landscapes that
    trained (``trained_on``) and how many cells of each neighbour the buffer
    left out (``cells_left_out_within_buffer``). A fold left without a
    training cell is a warning, not an error. DataError with fewer than
    ``MIN_LANDSCAPES`` landscapes, ``Untestable`` when no fold can be tested;
    the caller records an untested model instead.
    """
    if len(landscapes) < MIN_LANDSCAPES:
        raise DataError(f"Fewer than {MIN_LANDSCAPES} training landscapes: no test is possible")
    names = [ls.name for ls in landscapes]
    plan = fold_groups(names)
    by_name = {ls.name: ls for ls in landscapes}
    crs_of = {ls.name: ls.crs for ls in landscapes}
    cells = data[["landscape", "x_center", "y_center"]]  # what the buffer reads, without copying the table
    table: dict[str, str] = {}
    table_sha256 = ""
    if forest is not None:
        from ..data.forest import read_table  # noqa: PLC0415

        mapping = read_table(forest.table, allowed=GROUPS)
        table, table_sha256 = mapping.types, mapping.sha256
    rows: list[dict[str, Any]] = []
    pooled: dict[int, list[int]] = {}
    warnings: list[str] = []
    for index, tested in enumerate(plan):
        progress(index, len(plan), f"fold {index + 1} of {len(plan)}: {', '.join(tested)}")
        others = data["landscape"].isin([n for n in names if n not in tested]).to_numpy()
        keep = others.copy()
        keep[others] = far_from(cells[others], cells[data["landscape"].isin(tested).to_numpy()], BUFFER_M, crs_of)
        if not keep.any():
            them = "it" if len(tested) == 1 else "them"
            warnings.append(f"{', '.join(tested)}: every training cell lies within {BUFFER_M:g} m of {them}; not tested")
            continue
        kept = set(data.loc[keep, "landscape"])
        training = [n for n in names if n in kept]
        dropped = data.loc[others & ~keep, "landscape"].value_counts()
        left_out = {n: int(dropped[n]) for n in names if n in dropped.index}
        train = cap_per_landscape(data[keep], cap, seed=TRAINING_SAMPLE_SEED)
        estimator = make_estimator(family, settings, device=device, threads=threads, features=features)
        estimator.fit(train[list(features)].to_numpy(float), train[list(CONTINUOUS_TARGETS)].to_numpy(float),
                      train[TYPE_TARGET].to_numpy(), progress=lambda done: None, cancelled=cancelled)
        for name in tested:
            part = data[data["landscape"] == name].reset_index(drop=True)
            continuous, codes = estimator.predict(part[list(features)].to_numpy(float))
            predicted = {target: continuous[:, j] for j, target in enumerate(CONTINUOUS_TARGETS)}
            predicted[TYPE_TARGET] = codes
            row: dict[str, Any] = {"landscape": name, "cells": int(len(part)), "trained_on": list(training),
                                   "cells_left_out_within_buffer": dict(left_out),
                                   "scores": landscape_scores(part, predicted, n_boot=n_boot)}
            if forest is not None:
                kinds = cell_forest_types(part, by_name[name].crs, forest, table)
                on_forest = kinds != ""
                lidar = hazard_group(kinds, part["cover"].to_numpy(float), part["height"].to_numpy(float))
                guess = hazard_group(kinds, np.clip(predicted["cover"], 0.0, 1.0),
                                     np.clip(predicted["height"], 0.0, None))
                agree = lidar[on_forest] == guess[on_forest]
                row["hazard"] = {"cells": int(on_forest.sum()),
                                 "agreement": float(agree.mean()) if on_forest.any() else None}
                for group in GROUP_LABELS:
                    mine = on_forest & (lidar == group)
                    counts = pooled.setdefault(group, [0, 0])
                    counts[0] += int(mine.sum())
                    counts[1] += int((guess[mine] == group).sum())
            rows.append(row)
    progress(len(plan), len(plan), "scores")
    if not rows:
        raise Untestable(f"no landscape could be tested: every training cell lies within {BUFFER_M:g} m of the "
                         "cells it predicts")
    if len(landscapes) < FEW_LANDSCAPES:
        warnings.insert(0, FEW_WARNING)
    summary = {target: {metric: _span([r["scores"][target][metric]["value"] for r in rows]) for metric in METRICS}
               for target in CONTINUOUS_TARGETS}
    types = {metric: _span([r["scores"][TYPE_TARGET][metric]["value"] for r in rows]) for metric in TYPE_METRICS}
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "design": DESIGN.format(buffer=BUFFER_M),
        "folds": "leave one landscape out" if len(landscapes) <= LEAVE_ONE_OUT_MAX
                 else f"{GROUPED_FOLDS} folds of whole landscapes",
        "buffer_m": BUFFER_M,
        "block_m": BLOCK_M,
        "bootstrap": {"replicates": n_boot, "seed": BLOCK_BOOTSTRAP_SEED, "level": 0.95},
        "landscapes": [r["landscape"] for r in rows],
        "cells": int(sum(r["cells"] for r in rows)),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "r2": {t: summary[t]["r2"] for t in CONTINUOUS_TARGETS},
        "rmse": {t: summary[t]["rmse"] for t in CONTINUOUS_TARGETS},
        "bias": {t: summary[t]["bias"] for t in CONTINUOUS_TARGETS},
        "types": types,
        "hazard": _hazard_block(rows, pooled, forest, table_sha256) if forest is not None else None,
        "per_landscape": rows,
        "warnings": warnings,
    }
    return record


BRIEF_KEYS = ("design", "folds", "landscapes", "cells", "date", "r2", "rmse", "bias", "types", "warnings")


def evidence_block(test: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The block of a test copied into the sidecar of every product: the ranges, without the per-landscape rows."""
    if not test:
        return None
    brief = {key: test.get(key) for key in BRIEF_KEYS}
    hazard = test.get("hazard")
    brief["hazard"] = None if not hazard else {"agreement": hazard.get("agreement"), "recall": hazard.get("recall"),
                                               "field": hazard.get("field"), "table_sha256": hazard.get("table_sha256")}
    for key in ("model_sha256", "command"):
        if key in test:
            brief[key] = test[key]
    return brief


def range_lines(test: Mapping[str, Any] | None) -> list[str]:
    """Short lines of a test for messages and cards: landscapes, and the ranges of RMSE and R² of each target."""
    if not test:
        return ["untested: this model has no unseen-landscape test; its error is unknown"]

    def span(values: Mapping[str, Any] | None, digits: int) -> str:
        if not values or values.get("min") is None:
            return "unknown"
        # "to", not a dash: a negative R2 read "-0.05-0.77" (toolbox trial)
        return f"{values['min']:.{digits}f} to {values['max']:.{digits}f} (median {values['median']:.{digits}f})"

    lines = [f"unseen-landscape test on {len(test['landscapes'])} landscapes ({test.get('folds', '')})"]
    for target, unit in (("height", " m"), ("cover", ""), ("shrub", "")):
        lines.append(f"{target}: RMSE {span(test['rmse'].get(target), 2)}{unit}; R2 {span(test['r2'].get(target), 2)}")
    lines.append(f"types: exact agreement {span(test['types'].get('exact'), 2)}")
    hazard = test.get("hazard")
    if hazard and hazard.get("agreement"):
        lines.append(f"hazard groups: agreement {span(hazard['agreement'], 2)} on forest cells")
    return lines


__all__ = [
    "BUFFER_M",
    "FEW_LANDSCAPES",
    "FEW_WARNING",
    "LEAVE_ONE_OUT_MAX",
    "MIN_LANDSCAPES",
    "UNTESTABLE_WARNING",
    "ForestInputs",
    "Untestable",
    "box_distance_m",
    "cell_forest_types",
    "fold_groups",
    "folds",
    "landscape_scores",
    "range_lines",
    "evidence_block",
    "unseen_test",
]
