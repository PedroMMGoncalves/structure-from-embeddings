"""Probes, the fits of every test and the fit runner.

Four probe families, all with fixed settings (no tuning):

- ``ridge``: standardised inputs and Ridge regression, the linear probe;
- ``trees``: histogram gradient-boosted trees;
- ``mlp``: a small neural network (128-64) on standardised inputs;
- ``net``: a larger network that fits every target and the structure type
  at once (``methods/netmodel.py``; needs torch).

``fit_predict`` and ``fit_type_probabilities`` are the fits of the tests,
``run_fits`` runs many of them, in parallel or not; ``fit_outputs`` and
``predict_outputs`` are the fit and the prediction of a map.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..base.errors import ConfigError, DataError
from ..data.targets import CONTINUOUS_TARGETS, TYPE_TARGET

if TYPE_CHECKING:
    from .confidence import Bands

MODEL_KINDS = ("ridge", "trees", "mlp", "net")
MISSING_VALUE_KINDS = ("trees",)  # the kinds whose models take a missing input value (NaN)
OUTPUT_COLUMNS = (*CONTINUOUS_TARGETS, TYPE_TARGET)
CONFIDENCE_COLUMNS = ("cover_band", "height_band", "type_probability")

T = TypeVar("T")


def make_regressor(kind: str) -> Any:
    """A fresh, unfitted regressor of the given kind."""
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "trees":
        return HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.1, max_leaf_nodes=15, random_state=0
        )
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=1977
            ),
        )
    if kind == "net":
        from .netmodel import NetRegressor  # noqa: PLC0415

        return NetRegressor()
    raise ConfigError(f"unknown model {kind!r}; choose one of {MODEL_KINDS}")


def make_classifier(kind: str, max_iter: int = 200) -> Any:
    """A fresh, unfitted classifier of the given kind."""
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
    if kind == "trees":
        return HistGradientBoostingClassifier(
            max_iter=max_iter, max_leaf_nodes=15, random_state=0
        )
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=1977
            ),
        )
    if kind == "net":
        from .netmodel import NetClassifier  # noqa: PLC0415

        return NetClassifier()
    raise ConfigError(f"unknown model {kind!r}; choose one of {MODEL_KINDS}")


@dataclass(frozen=True)
class RidgeStatistics:
    """Sums from which the linear probe can be fitted without the data.

    A standardised Ridge fit needs only ``n``, the sums of ``x`` and ``y`` and
    the cross-products ``x'x`` and ``x'y``. These add up across landscapes, so
    once each landscape's sums are known, the probe for any combination of
    landscapes is solved in milliseconds. The learning curve fits thousands of
    such combinations.

    The result equals ``make_regressor("ridge")`` up to rounding error.
    """

    n: int
    sum_x: np.ndarray
    sum_y: np.ndarray
    xx: np.ndarray
    xy: np.ndarray

    @classmethod
    def from_arrays(cls, x: np.ndarray, y: np.ndarray) -> RidgeStatistics:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if x.ndim != 2 or x.shape[0] != y.shape[0]:
            raise DataError(f"x {x.shape} and y {y.shape} do not match")
        return cls(int(x.shape[0]), x.sum(axis=0), y.sum(axis=0), x.T @ x, x.T @ y)

    def __add__(self, other: RidgeStatistics) -> RidgeStatistics:
        return RidgeStatistics(
            self.n + other.n,
            self.sum_x + other.sum_x,
            self.sum_y + other.sum_y,
            self.xx + other.xx,
            self.xy + other.xy,
        )

    def solve(self, alpha: float = 1.0) -> LinearProbe:
        """Fit the standardised Ridge probe for every target column at once."""
        if self.n < 2:
            raise DataError("need at least two samples to fit the probe")
        mean = self.sum_x / self.n
        variance = np.clip(np.diag(self.xx) / self.n - mean**2, 0.0, None)
        scale = np.sqrt(variance)
        # a constant column carries no information; scikit-learn scales it by 1
        scale[scale < 10 * np.finfo(np.float64).eps * np.maximum(np.abs(mean), 1.0)] = 1.0
        y_mean = self.sum_y / self.n
        gram = (self.xx - self.n * np.outer(mean, mean)) / np.outer(scale, scale)
        moment = (self.xy - self.n * np.outer(mean, y_mean)) / scale[:, None]
        gram[np.diag_indices_from(gram)] += alpha
        coefficients = np.linalg.solve(gram, moment)
        return LinearProbe(mean, scale, coefficients, y_mean)


@dataclass(frozen=True)
class LinearProbe:
    """A fitted standardised linear model with one column per target."""

    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predictions as ``(n, targets)``."""
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        return np.asarray(z @ self.coefficients + self.intercept)


def one_against_rest(labels: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    """``(n, classes)`` targets of +1 for the cell's class and -1 otherwise.

    These are the targets a Ridge classifier regresses on; the predicted class
    is the column with the highest score.
    """
    labels = np.asarray(labels)
    return np.where(labels[:, None] == np.asarray(list(classes))[None, :], 1.0, -1.0)


def fit_columns(frame: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Only the columns a fit needs, to keep what is sent to worker processes small."""
    wanted = [*features, *CONTINUOUS_TARGETS, TYPE_TARGET, "landscape"]
    return frame[[c for c in dict.fromkeys(wanted) if c in frame.columns]]


def learnable_types(classes: np.ndarray) -> tuple[np.ndarray, Any]:
    """The cells whose structure type can be learned, and the majority type.

    A type seen once cannot be learned, and the tree model's internal
    stratified split refuses it, so such cells are left out of a classifier
    fit. When fewer than two types are left, the classifier is replaced by
    the majority type (the first of the most frequent, in type order).
    """
    values, counts = np.unique(classes, return_counts=True)
    return np.isin(classes, values[counts >= 2]), values[np.argmax(counts)]


def fit_predict(
    kind: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str] = CONTINUOUS_TARGETS,
    *,
    with_types: bool = True,
    classifier_iterations: int = 200,
) -> dict[str, np.ndarray]:
    """Fit one model per target on ``train`` and predict ``test`` (``net``: one model for all)."""
    x_train, x_test = train[list(features)].to_numpy(), test[list(features)].to_numpy()
    predictions: dict[str, np.ndarray] = {}
    if kind == "net":
        from .netmodel import fit_joint  # noqa: PLC0415

        joint = fit_joint(x_train, train, list(targets), TYPE_TARGET if with_types else None)
        return {target: np.asarray(model.predict(x_test)) for target, model in joint.items()}
    for target in targets:
        model = make_regressor(kind).fit(x_train, train[target].to_numpy())
        predictions[target] = np.asarray(model.predict(x_test), dtype=float)
    if with_types:
        classes = train[TYPE_TARGET].to_numpy()
        learnable, majority = learnable_types(classes)
        if np.unique(classes[learnable]).size < 2:
            predictions[TYPE_TARGET] = np.full(len(test), majority)
        else:
            model = make_classifier(kind, classifier_iterations)
            model.fit(x_train[learnable], classes[learnable])
            predictions[TYPE_TARGET] = np.asarray(model.predict(x_test))
    return predictions


def fit_type_probabilities(
    kind: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    classes: Sequence[int],
    classifier_iterations: int = 200,
) -> dict[str, np.ndarray]:
    """Probability of every structure type for each test cell, as ``(n, len(classes))``.

    Types with fewer than two training cells cannot be learned and get
    probability zero, as in ``fit_predict``.
    """
    labels = train[TYPE_TARGET].to_numpy()
    values, counts = np.unique(labels, return_counts=True)
    learnable = np.isin(labels, values[counts >= 2])
    proba = np.zeros((len(test), len(classes)))
    column = {int(c): i for i, c in enumerate(classes)}
    seen = np.unique(labels[learnable])
    if seen.size < 2:
        proba[:, column[int(values[np.argmax(counts)])]] = 1.0
        return {"proba": proba}
    model = make_classifier(kind, classifier_iterations)
    model.fit(train[list(features)].to_numpy()[learnable], labels[learnable])
    fitted = model.predict_proba(test[list(features)].to_numpy())
    for j, c in enumerate(model.classes_):
        proba[:, column[int(c)]] = fitted[:, j]
    return {"proba": proba}


def run_calls(
    calls: Sequence[Callable[[], Mapping[str, Any]]],
    n_jobs: int,
    function: Callable[..., T],
) -> list[T]:
    """Run ``function`` for every call, optionally in parallel, and return the results in order.

    Each call is a function that builds the keyword arguments of one run.
    The arguments, which include a training table of up to hundreds of
    thousands of cells, are built only when that run is about to start and
    dropped after it: building them all first needs tens of GB.

    Runs are independent and seeded, so the results do not depend on
    ``n_jobs``. With more than one job each worker process is given a share
    of the processor's threads by joblib, so the tree model does not
    oversubscribe the machine.
    """
    if n_jobs == 1 or len(calls) < 2:
        return [function(**call()) for call in calls]
    from joblib import Parallel, delayed  # noqa: PLC0415

    # joblib consumes the generator a few runs ahead of the workers (pre_dispatch)
    return list(Parallel(n_jobs=n_jobs)(delayed(function)(**call()) for call in calls))


def run_fits(
    calls: Sequence[Callable[[], Mapping[str, Any]]],
    n_jobs: int,
    fit: Callable[..., Mapping[str, np.ndarray]] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Run ``fit`` (``fit_predict`` by default) for every call, optionally in parallel (``run_calls``)."""
    # looked up at call time, so a test can replace fit_predict
    fit = fit_predict if fit is None else fit
    return [dict(result) for result in run_calls(calls, n_jobs, fit)]


def fit_outputs(data: pd.DataFrame, features: Sequence[str], kind: str = "trees") -> dict[str, Any]:
    """Fit one model per output on every cell of ``data`` (``net``: one model for all).

    The type classifier follows the rule of ``fit_predict`` (``learnable_types``):
    a type seen once is left out of its fit, and with fewer than two types
    left it is a constant classifier of the majority type.
    """
    x = data[list(features)].to_numpy()
    if kind == "net":
        from .netmodel import fit_joint  # noqa: PLC0415

        return dict(fit_joint(x, data, list(CONTINUOUS_TARGETS), "stype"))
    models: dict[str, Any] = {
        target: make_regressor(kind).fit(x, data[target].to_numpy()) for target in CONTINUOUS_TARGETS
    }
    classes = data[TYPE_TARGET].to_numpy()
    learnable, majority = learnable_types(classes)
    if np.unique(classes[learnable]).size < 2:
        models[TYPE_TARGET] = DummyClassifier(strategy="constant", constant=majority).fit(x, classes)
    else:
        kept = slice(None) if learnable.all() else learnable  # every type learnable: the arrays as given, bit for bit
        models[TYPE_TARGET] = make_classifier(kind).fit(x[kept], classes[kept])
    return models


def predict_outputs(models: dict[str, Any], embeddings: pd.DataFrame, features: Sequence[str],
                    bands: Bands | None = None) -> pd.DataFrame:
    """Predict every output; cells with a missing embedding value stay NaN.

    With ``bands`` (``methods.confidence.Bands``) two more columns give the half-width
    of the 90% band of cover and height (``cover_band``, ``height_band``),
    and ``type_probability`` the probability of the predicted type.
    """
    x = embeddings[list(features)].to_numpy()
    valid = np.isfinite(x).all(axis=1)
    columns = [*OUTPUT_COLUMNS, *(CONFIDENCE_COLUMNS if bands is not None else ())]
    out = pd.DataFrame(np.nan, index=embeddings.index, columns=columns)
    if valid.any():
        for band in OUTPUT_COLUMNS:
            out.loc[valid, band] = models[band].predict(x[valid])
        if bands is not None:
            predicted = {t: out.loc[valid, t].to_numpy(float) for t in bands.targets}
            for target, width in bands.half_widths(x[valid], predicted).items():
                out.loc[valid, f"{target}_band"] = width
            if hasattr(models["stype"], "predict_proba"):
                out.loc[valid, "type_probability"] = models["stype"].predict_proba(x[valid]).max(axis=1)
    out["cover"] = out["cover"].clip(0.0, 1.0)
    out["height"] = out["height"].clip(lower=0.0)
    out["shrub"] = out["shrub"].clip(lower=0.0)
    return out


__all__ = [
    "CONFIDENCE_COLUMNS",
    "MISSING_VALUE_KINDS",
    "MODEL_KINDS",
    "OUTPUT_COLUMNS",
    "LinearProbe",
    "RidgeStatistics",
    "fit_columns",
    "fit_outputs",
    "fit_predict",
    "fit_type_probabilities",
    "learnable_types",
    "make_classifier",
    "make_regressor",
    "one_against_rest",
    "predict_outputs",
    "run_calls",
    "run_fits",
]
