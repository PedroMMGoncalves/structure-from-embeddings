"""Does the model know where it is wrong? Calibration of per-cell confidence.

A map needs to say where it can be trusted. Two kinds of confidence are
checked in test landscapes, not used in training:

- **Structure type.** The probability of the predicted type. It is
  calibrated when, among cells predicted with probability near 0.7, about
  70% are right. Reported as the expected calibration error (mean gap between
  confidence and accuracy over ten bins, weighted by cells) and as the bins
  themselves, for a reliability diagram.
- **Cover and height.** An ensemble of ``members`` models, each trained on a
  bootstrap sample of the training landscapes with its own seed, gives a mean
  and a spread per cell. The spread is turned into a 90% band by a factor
  fitted on *other* landscapes: for each test landscape, the factor is the
  90% quantile of error over spread in the out-of-landscape predictions of
  every training landscape (each landscape weighted equally). The factor
  holds no error of the landscape it is checked on, but the ensembles that
  made the other landscapes' errors were trained with it (leave one
  landscape out over the training landscapes): a jackknife calibration with
  landscapes as the unit, not split conformal prediction, whose calibration
  models never see the test landscape. ``coverage`` is the share
  of cells whose LiDAR value falls inside the band (0.9 if calibrated);
  ``width`` is the mean half-width.

Landscapes that may train are tested leave-one-out; ``test_only`` landscapes
by ensembles trained on all the others, with the factor from all training
landscapes.

``methods.confidence.fit_bands`` builds the same bands for a map (``sfe map train --confidence``): the
ensemble is trained on every landscape, and the factor relates the error of
a single model of the kind to the ensemble spread, both trained without the
landscape they predict and without the cells within 500 m of it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import ConfigError, DataError
from ...data.targets import TYPE_TARGET
from ...methods import results
from ...methods.confidence import (
    band_classes,
    band_factor,
    binned_factors,
    calibration_error,
    class_labels,
    ensemble,
    reference_spread,
)
from ...methods.stats import MIN_SUBSET_CELLS
from ...methods.validation import BUFFER_M, held_out


def calibration(
    data: pd.DataFrame,
    features: Sequence[str],
    *,
    test_only: Sequence[str] = (),
    kind: str = "net",
    members: int = 5,
    targets: Sequence[str] = ("cover", "height"),
    max_train_cells: int | None = None,
    seed: int = 1977,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Calibration of type probabilities and of 90% bands for ``targets``, per test landscape.

    Each ensemble trains without the cells within ``buffer_m`` of its test
    landscape (on the ground; ``crs_of``), as ``methods.confidence.ensemble`` does.
    """
    if kind == "ridge":
        raise ConfigError("the calibration test needs class probabilities; use trees, mlp or net")
    names = list(dict.fromkeys(data["landscape"]))
    trainable = [n for n in names if n not in set(test_only)]
    if len(trainable) < 3:
        raise DataError("the calibration test needs at least three training landscapes")
    classes = sorted(int(c) for c in np.unique(data[TYPE_TARGET]))
    parts = {n: data[data["landscape"] == n].reset_index(drop=True) for n in names}
    fitted: dict[str, dict[str, np.ndarray]] = {}
    for i, (name, train_names, _role, _k) in enumerate(held_out(names, test_only)):
        train = data[data["landscape"].isin(train_names)]
        fitted[name] = ensemble(kind, train, parts[name], features, targets, classes, members=members,
                                max_train_cells=max_train_cells, seed=seed, buffer_m=buffer_m, crs_of=crs_of)
        if log:
            log(f"calibration: {name} done ({i + 1} of {len(names)})")
    errors = {(n, t): np.abs(fitted[n]["mean"][:, j] - parts[n][t].to_numpy())
              for n in names for j, t in enumerate(targets)}
    spreads = {(n, t): np.maximum(fitted[n]["spread"][:, j], 1e-9) for n in names for j, t in enumerate(targets)}
    kinds = {(n, t): band_classes(t, fitted[n]["mean"][:, j]) for n in names for j, t in enumerate(targets)}
    rows: list[dict[str, Any]] = []
    for name, others, role, k in held_out(names, test_only):
        test, result = parts[name], fitted[name]
        base = {"experiment": "calibration", "test": name, "predictors": role, "model": kind, "k": k}
        for target in targets:
            key = (name, target)
            error, spread, cls = errors[key], spreads[key], kinds[key]
            labels = class_labels(target)
            ratio_others = [errors[(n, target)] / spreads[(n, target)] for n in others]
            class_others = [kinds[(n, target)] for n in others]
            factor = band_factor(ratio_others)
            # three bands: spread times one factor; spread times a factor per class of the
            # predicted value; and a width per class that ignores the spread
            # the combined band: the fixed width of the class, widened where the spread is
            # above the usual spread of that class in the training landscapes
            usual = reference_spread([spreads[(n, target)] for n in others], class_others, len(labels))
            stretch = {n: np.maximum(1.0, spreads[(n, target)] / usual[kinds[(n, target)]]) for n in [*others, name]}
            combined = binned_factors([errors[(n, target)] / stretch[n] for n in others], class_others, len(labels))
            widths = {
                "": factor * spread,
                "_binned": binned_factors(ratio_others, class_others, len(labels))[cls] * spread,
                "_constant": binned_factors([errors[(n, target)] for n in others], class_others, len(labels))[cls],
                "_combined": combined[cls] * stretch[name],
            }
            scores = {"factor": factor,
                      "spearman": float(pd.Series(spread).corr(pd.Series(error), method="spearman")),
                      "rmse": float(np.sqrt(np.mean(error**2)))}
            for suffix, width in widths.items():
                scores[f"coverage{suffix}"] = float((error <= width).mean())
                scores[f"width{suffix}"] = float(width.mean())
            rows += results.rows(base, target, scores)
            for c, label in enumerate(labels):
                inside = cls == c
                if inside.sum() >= MIN_SUBSET_CELLS:
                    by_class = {"cells": float(inside.sum())}
                    for suffix, width in widths.items():
                        by_class[f"coverage{suffix}"] = float((error[inside] <= width[inside]).mean())
                        by_class[f"width{suffix}"] = float(width[inside].mean())
                    rows += results.rows({**base, "predictors": f"{role} {label}"}, f"{target} by class", by_class)
        proba = result["proba"]
        guess = np.asarray(classes)[proba.argmax(1)]
        right = guess == test[TYPE_TARGET].to_numpy()
        ece, bins = calibration_error(proba.max(1), right)
        rows += results.rows(base, TYPE_TARGET, {"exact": float(right.mean()), "confidence": float(proba.max(1).mean()),
                                          "ece": ece})
        for _, b in bins.iterrows():
            bin_base = {**base, "predictors": f"{role} {b['low']:.1f}-{b['high']:.1f}"}
            rows += results.rows(bin_base, "stype bins", {"cells": b["cells"], "confidence": b["confidence"],
                                                "accuracy": b["accuracy"]})
    return results.frame(rows)


__all__ = ["calibration"]
