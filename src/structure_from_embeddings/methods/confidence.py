"""Confidence bands for cover and height from an ensemble of models.

An ensemble of ``members`` models, each trained on a bootstrap sample of the
training landscapes with its own seed, gives a mean and a spread per cell.
The spread becomes a band at ``level`` by factors fitted on landscapes the
models did not see (``band_factor``, ``binned_factors``, ``reference_spread``):

- ``ensemble``: the mean, spread and type probabilities of an ensemble on
  one test table (the calibration experiment);
- ``fit_bands`` and ``Bands``: the bands of a map (``sfe map train --confidence``),
  pickled with the model;
- ``calibration_error``: expected calibration error of type probabilities.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import ConfigError, DataError
from ..data.subsample import cap_per_landscape
from ..data.targets import TYPE_TARGET
from .models import fit_predict, fit_type_probabilities, make_regressor
from .validation import BUFFER_M, draw_landscapes, drop_near

LEVEL = 0.9
BINS = np.linspace(0.0, 1.0, 11)
# classes of the predicted value inside which bands are fitted separately
BAND_EDGES = {"cover": (0.1, 0.4), "height": (2.0, 5.0, 10.0, 20.0)}
MIN_BIN_CELLS = 200


def band_classes(target: str, predicted: np.ndarray) -> np.ndarray:
    """Class of each predicted value (0 = lowest) for the binned bands."""
    return np.asarray(np.digitize(predicted, BAND_EDGES.get(target, ())))


def class_labels(target: str) -> list[str]:
    edges = BAND_EDGES.get(target, ())
    if not edges:
        return ["all"]
    unit = " m" if target == "height" else ""
    return ([f"below {edges[0]:g}{unit}"] + [f"{a:g}-{b:g}{unit}" for a, b in zip(edges, edges[1:], strict=False)]
            + [f"above {edges[-1]:g}{unit}"])


def reference_spread(spreads: Sequence[np.ndarray], classes: Sequence[np.ndarray], n_classes: int) -> np.ndarray:
    """Median ensemble spread in each class of predicted value, over the given landscapes."""
    pooled, kinds = np.concatenate(spreads), np.concatenate(classes)
    overall = float(np.median(pooled))
    return np.array([float(np.median(pooled[kinds == c])) if (kinds == c).sum() >= MIN_BIN_CELLS else overall
                     for c in range(n_classes)])


def binned_factors(ratios: Sequence[np.ndarray], classes: Sequence[np.ndarray], n_classes: int,
                   level: float = LEVEL) -> np.ndarray:
    """``band_factor`` inside each class; the overall factor where a class has few cells."""
    overall = band_factor(ratios, level)
    factors = np.full(n_classes, overall)
    for c in range(n_classes):
        inside = [r[k == c] for r, k in zip(ratios, classes, strict=True) if (k == c).any()]
        if sum(len(r) for r in inside) >= MIN_BIN_CELLS:
            factors[c] = band_factor(inside, level)
    return factors


def ensemble(
    kind: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str],
    classes: Sequence[int],
    *,
    members: int = 5,
    max_train_cells: int | None = None,
    seed: int = 1977,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Ensemble mean and spread of ``targets`` (n, targets) and mean type probabilities (n, classes).

    The members train without the cells of ``train`` within ``buffer_m`` of
    a cell of ``test`` on the ground (``validation.far_from``; ``crs_of``
    gives the CRS of each landscape, one CRS without it).
    """
    train = drop_near(train, test, buffer_m, crs_of)
    train = train[["landscape", *features, *targets, TYPE_TARGET]]
    names = list(dict.fromkeys(train["landscape"]))
    rng = np.random.default_rng(seed)
    predictions, probabilities = [], []
    for member in range(members):
        part = _bootstrap(train, names, rng, max_train_cells, seed + member)
        if kind == "net":
            from .netmodel import MultiTaskNet  # noqa: PLC0415

            net = MultiTaskNet(seed=seed + member).fit(
                part[list(features)].to_numpy(), part[list(targets)].to_numpy(float), part[TYPE_TARGET].to_numpy())
            x = test[list(features)].to_numpy()
            predictions.append(net.predict_targets(x))
            proba = np.zeros((len(test), len(classes)))
            column = {int(c): i for i, c in enumerate(classes)}
            fitted_proba = net.predict_proba(x)
            for j, c in enumerate(net.classes_):
                proba[:, column[int(c)]] = fitted_proba[:, j]
            probabilities.append(proba)
        else:
            fitted = fit_predict(kind, part, test, features, targets, with_types=False)
            predictions.append(np.column_stack([fitted[t] for t in targets]))
            probabilities.append(fit_type_probabilities(kind, part, test, features, classes)["proba"])
    stack = np.stack(predictions)
    return {"mean": stack.mean(0), "spread": stack.std(0), "proba": np.mean(probabilities, axis=0)}


def _bootstrap(train: pd.DataFrame, names: Sequence[str], rng: np.random.Generator, cap: int | None,
               seed: int) -> pd.DataFrame:
    """Landscapes drawn with replacement; a landscape drawn twice counts twice."""
    chosen = draw_landscapes(list(names), rng)
    part = pd.concat([train[train["landscape"] == n].assign(landscape=f"{n}#{i}")
                      for i, n in enumerate(chosen)], ignore_index=True)
    return cap_per_landscape(part, cap, seed=seed)


def fit_member(kind: str, part: pd.DataFrame, features: Sequence[str], targets: Sequence[str],
               seed: int) -> dict[str, Any]:
    """One fitted model per target (``net``: one network for all of them)."""
    x = part[list(features)].to_numpy()
    if kind == "net":
        from .netmodel import MultiTaskNet, NetOutput  # noqa: PLC0415

        net = MultiTaskNet(seed=seed).fit(x, part[list(targets)].to_numpy(float), None)
        return {t: NetOutput(net, i) for i, t in enumerate(targets)}
    return {t: make_regressor(kind).fit(x, part[t].to_numpy()) for t in targets}


@dataclass(frozen=True)
class Bands:
    """Ensemble members and what turns their spread into a band at ``level``.

    The band is the combined band of the calibration test: a width per class
    of predicted value (``class_widths``), stretched where the ensemble spread
    is above the usual spread of that class in the training landscapes
    (``usual_spread``).
    """

    targets: tuple[str, ...]
    members: tuple[dict[str, Any], ...]
    factors: dict[str, float]
    class_widths: dict[str, np.ndarray]
    usual_spread: dict[str, np.ndarray]
    level: float = LEVEL

    def half_widths(self, x: np.ndarray, predicted: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """Half-width of the band of each target, in the target's units.

        ``predicted`` holds the map's own prediction of each target, which
        picks the class; the ensemble mean is used when it is missing.
        """
        out = {}
        for target in self.targets:
            stack = np.stack([np.asarray(m[target].predict(x), float) for m in self.members])
            spread = stack.std(axis=0)
            value = predicted[target] if predicted is not None and target in predicted else stack.mean(axis=0)
            cls = band_classes(target, np.asarray(value, float))
            stretch = np.maximum(1.0, spread / self.usual_spread[target][cls])
            out[target] = self.class_widths[target][cls] * stretch
        return out


def fit_bands(
    data: pd.DataFrame,
    features: Sequence[str],
    kind: str,
    *,
    members: int = 5,
    targets: Sequence[str] = ("cover", "height"),
    max_train_cells: int | None = None,
    level: float = LEVEL,
    seed: int = 1977,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
) -> Bands:
    """Bands for a map: members on every landscape, factors from leaving each landscape out.

    When a landscape is left out, its single model and its members train on
    the others without their cells within ``buffer_m`` of it on the ground
    (``validation.drop_near``; ``crs_of`` gives the CRS of each landscape, one
    CRS without it), as the ensembles of the calibration experiment do.
    """
    if members < 2:
        raise ConfigError("a band needs at least two ensemble members")
    names = list(dict.fromkeys(data["landscape"]))
    if len(names) < 3:
        raise DataError("bands need at least three training landscapes")
    data = data[list(dict.fromkeys(["landscape", "x_center", "y_center", *features, *targets]))]
    ratios: dict[str, list[np.ndarray]] = {t: [] for t in targets}
    errors: dict[str, list[np.ndarray]] = {t: [] for t in targets}
    spreads: dict[str, list[np.ndarray]] = {t: [] for t in targets}
    classes: dict[str, list[np.ndarray]] = {t: [] for t in targets}
    for i, name in enumerate(names):
        test = data[data["landscape"] == name]
        others = drop_near(data[data["landscape"] != name], test, buffer_m, crs_of)
        x = test[list(features)].to_numpy()
        main = fit_member(kind, cap_per_landscape(others, max_train_cells, seed=seed), features, targets, seed)
        rng = np.random.default_rng(seed)
        fold = [fit_member(kind, _bootstrap(others, [n for n in names if n != name], rng, max_train_cells, seed + m),
                           features, targets, seed + m) for m in range(members)]
        for target in targets:
            spread = np.maximum(np.stack([np.asarray(f[target].predict(x), float) for f in fold]).std(axis=0), 1e-9)
            predicted = np.asarray(main[target].predict(x), float)
            error = np.abs(predicted - test[target].to_numpy())
            ratios[target].append(error / spread)
            errors[target].append(error)
            spreads[target].append(spread)
            classes[target].append(band_classes(target, predicted))
        if log:
            log(f"bands: {name} left out ({i + 1} of {len(names)})")
    rng = np.random.default_rng(seed)
    fitted = tuple(fit_member(kind, _bootstrap(data, names, rng, max_train_cells, seed + m), features, targets, seed + m)
                   for m in range(members))
    factors = {t: band_factor(ratios[t], level) for t in targets}
    usual, widths = {}, {}
    for t in targets:
        n_classes = len(class_labels(t))
        usual[t] = reference_spread(spreads[t], classes[t], n_classes)
        stretched = [e / np.maximum(1.0, s / usual[t][k]) for e, s, k in zip(errors[t], spreads[t], classes[t], strict=True)]
        widths[t] = binned_factors(stretched, classes[t], n_classes, level)
    if log:
        for t in targets:
            log(f"{t} band half-widths by class: " + ", ".join(
                f"{label} {w:.2f}" for label, w in zip(class_labels(t), widths[t], strict=True)))
    return Bands(targets=tuple(targets), members=fitted, factors=factors, level=level,
                 class_widths=widths, usual_spread=usual)


def calibration_error(confidence: np.ndarray, right: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Expected calibration error over ten confidence bins, and the bins."""
    which = np.clip(np.digitize(confidence, BINS[1:-1]), 0, len(BINS) - 2)
    rows = []
    for b in range(len(BINS) - 1):
        inside = which == b
        if inside.any():
            rows.append({"low": BINS[b], "high": BINS[b + 1], "cells": int(inside.sum()),
                         "confidence": float(confidence[inside].mean()), "accuracy": float(right[inside].mean())})
    bins = pd.DataFrame(rows)
    ece = float((bins["cells"] * (bins["confidence"] - bins["accuracy"]).abs()).sum() / len(confidence))
    return ece, bins


def band_factor(ratios: Sequence[np.ndarray], level: float = LEVEL) -> float:
    """Quantile of error over spread, each landscape weighted equally.

    The value at the first rank whose cumulative weight reaches ``level``:
    the 9th of 10 equally weighted values at 0.9. The cumulative weights are
    compared with ``level`` within a relative tolerance of 1e-9, so that a
    sum that falls just below an exact level (0.8999999999999999 for 9 of
    10) does not move the rank one up, and the rank stops at the last value.
    """
    if not ratios:
        raise DataError("no landscape to fit the band factor on")
    values = np.concatenate(ratios)
    weights = np.concatenate([np.full(len(r), 1.0 / len(r)) for r in ratios])
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    rank = min(int(np.searchsorted(cumulative, level * (1.0 - 1e-9))), len(values) - 1)
    return float(values[order][rank])


__all__ = [
    "BAND_EDGES",
    "BINS",
    "LEVEL",
    "MIN_BIN_CELLS",
    "Bands",
    "band_classes",
    "band_factor",
    "binned_factors",
    "calibration_error",
    "class_labels",
    "ensemble",
    "fit_bands",
    "fit_member",
    "reference_spread",
]
