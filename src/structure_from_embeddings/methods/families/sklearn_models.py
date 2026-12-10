"""The scikit-learn families: ridge, random forest, gradient boosting, nearest neighbours, and two older entries.

Each family is a pair of factories, a regressor and a classifier, fitted
either once per target (``joint`` False) or once for every target. The
fitted estimators are saved together in ``estimator.joblib``.

``trees`` and ``mlp-sk`` keep the estimators and settings of the model kinds
of the same behaviour in earlier versions (``trees``: gradient boosting with
200 iterations, rate 0.1, 15 leaves, early stopping when scikit-learn's rule
turns it on, seed 0; ``mlp-sk``: scikit-learn's 128-64 network), so that
the documented results of those kinds still describe them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .base import (
    Estimator,
    Family,
    FamilyError,
    FitCancelled,
    Setting,
    check_arrays,
    learnable,
    written,
)

ESTIMATOR_FILE = "estimator.joblib"
SAVE_FORMAT = 1
Factory = Callable[[int], Any]  # a fresh unfitted estimator for so many training rows


class SklearnEstimator:
    """Regressors and a classifier of scikit-learn, fitted together, saved with joblib."""

    def __init__(self, family: str, regressor: Factory | None = None, classifier: Factory | None = None, *,
                 joint: bool = False, threads: int = 1) -> None:
        self.family, self.joint, self.threads = family, joint, threads
        self._regressor, self._classifier = regressor, classifier
        self.regressors: list[Any] = []
        self.classifier: Any = None
        self.constant: int | None = None
        self.targets = 0

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None] = lambda done: None,
            cancelled: Callable[[], bool] = lambda: False) -> None:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415

        if self._regressor is None or self._classifier is None:
            raise FamilyError(f"this {self.family} estimator was loaded from a folder and cannot be fitted again")
        x, y, codes = check_arrays(X, Y, classes)
        columns = [y] if self.joint else [y[:, j] for j in range(y.shape[1])]
        steps = len(columns) + 1
        self.targets, self.regressors = y.shape[1], []
        with threadpool_limits(self.threads):
            for done, column in enumerate(columns):
                if cancelled():
                    raise FitCancelled(self.family)
                target = column[:, 0] if column.ndim == 2 and column.shape[1] == 1 else column
                self.regressors.append(self._regressor(len(x)).fit(x, target))
                progress((done + 1) / steps)
            if cancelled():
                raise FitCancelled(self.family)
            keep, majority = learnable(codes)
            if np.unique(codes[keep]).size < 2:
                self.classifier, self.constant = None, majority
            else:
                self.classifier = self._classifier(int(keep.sum())).fit(x[keep], codes[keep])
                self.constant = None
        progress(1.0)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415

        if not self.regressors:
            raise FamilyError(f"the {self.family} estimator is not fitted")
        x = np.asarray(X, dtype=np.float64)
        with threadpool_limits(self.threads):
            parts = [np.asarray(model.predict(x), dtype=np.float64).reshape(len(x), -1) for model in self.regressors]
            codes = (np.full(len(x), self.constant, dtype=np.int64) if self.classifier is None
                     else np.asarray(self.classifier.predict(x)).astype(np.int64))
        return np.hstack(parts), codes

    def save(self, folder: Path) -> list[Path]:
        import joblib  # noqa: PLC0415

        path = Path(folder) / ESTIMATOR_FILE
        payload = {"format": SAVE_FORMAT, "family": self.family, "targets": self.targets, "joint": self.joint,
                   "threads": self.threads, "regressors": self.regressors, "classifier": self.classifier,
                   "constant": self.constant}
        with written(path) as part:
            joblib.dump(payload, str(part), compress=3)
        return [path]

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> SklearnEstimator:
        """Read ``estimator.joblib`` (a pickle: the caller checks its sha256 first)."""
        import joblib  # noqa: PLC0415

        payload = joblib.load(Path(folder) / ESTIMATOR_FILE)
        if not isinstance(payload, dict) or payload.get("format") != SAVE_FORMAT:
            raise FamilyError(f"{folder} does not hold a scikit-learn estimator of format {SAVE_FORMAT}")
        estimator = cls(str(payload["family"]), joint=bool(payload["joint"]), threads=int(payload["threads"]))
        estimator.targets, estimator.regressors = int(payload["targets"]), list(payload["regressors"])
        estimator.classifier, estimator.constant = payload["classifier"], payload["constant"]
        return estimator


def _ridge(settings: Mapping[str, object], device: str, seed: int, threads: int) -> Estimator:
    from sklearn.linear_model import Ridge, RidgeClassifier  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    alpha = float(settings["alpha"])  # type: ignore[arg-type]
    return SklearnEstimator("ridge", lambda n: make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
                            lambda n: make_pipeline(StandardScaler(), RidgeClassifier(alpha=alpha)), threads=threads)


def _boosting(family: str, early_stopping: str | bool) -> Callable[[Mapping[str, object], str, int, int], Estimator]:
    def make(settings: Mapping[str, object], device: str, seed: int, threads: int) -> Estimator:
        from sklearn.ensemble import (  # noqa: PLC0415
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        options: dict[str, Any] = {
            "max_iter": settings["max_iter"], "learning_rate": settings["learning_rate"],
            "max_leaf_nodes": settings["max_leaf_nodes"], "l2_regularization": settings["l2"],
            "early_stopping": early_stopping, "random_state": seed,
        }
        return SklearnEstimator(family, lambda n: HistGradientBoostingRegressor(**options),
                                lambda n: HistGradientBoostingClassifier(**options), threads=threads)

    return make


def _forest(settings: Mapping[str, object], device: str, seed: int, threads: int) -> Estimator:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: PLC0415

    options: dict[str, Any] = {
        "n_estimators": settings["n_estimators"], "min_samples_leaf": settings["min_samples_leaf"],
        "max_features": settings["max_features"], "n_jobs": threads, "random_state": seed,
    }
    return SklearnEstimator("rf", lambda n: RandomForestRegressor(**options),
                            lambda n: RandomForestClassifier(**options), joint=True, threads=threads)


def _neighbours(settings: Mapping[str, object], device: str, seed: int, threads: int) -> Estimator:
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    k, weights = int(settings["k"]), str(settings["weights"])  # type: ignore[call-overload]
    return SklearnEstimator(
        "knn",
        lambda n: make_pipeline(StandardScaler(), KNeighborsRegressor(min(k, n), weights=weights, n_jobs=threads)),
        lambda n: make_pipeline(StandardScaler(), KNeighborsClassifier(min(k, n), weights=weights, n_jobs=threads)),
        joint=True, threads=threads,
    )


def _sklearn_mlp(settings: Mapping[str, object], device: str, seed: int, threads: int) -> Estimator:
    from sklearn.neural_network import MLPClassifier, MLPRegressor  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    options: dict[str, Any] = {"hidden_layer_sizes": (128, 64), "max_iter": settings["max_iter"],
                               "early_stopping": True, "random_state": seed}
    return SklearnEstimator("mlp-sk", lambda n: make_pipeline(StandardScaler(), MLPRegressor(**options)),
                            lambda n: make_pipeline(StandardScaler(), MLPClassifier(**options)), threads=threads)


def _boosting_settings(max_iter: int, rate: float, leaves: int) -> tuple[Setting, ...]:
    return (
        Setting("max_iter", int, max_iter, low=1, high=100_000, help="boosting iterations"),
        Setting("learning_rate", float, rate, low=1e-6, high=1.0, help="shrinkage of each iteration"),
        Setting("max_leaf_nodes", int, leaves, low=2, high=65_536, help="leaves of each tree"),
        Setting("l2", float, 0.0, low=0.0, help="L2 regularisation of the leaf values"),
    )


SKLEARN_FAMILIES = (
    Family("ridge", "linear (ridge regression)", "cpu",
           (Setting("alpha", float, 1.0, low=0.0, help="ridge penalty on standardised inputs"),),
           "joblib", _ridge, SklearnEstimator.load,
           note="standardised inputs; one ridge regression per target and a ridge classifier for the types"),
    Family("rf", "random forest", "cpu",
           (Setting("n_estimators", int, 300, low=1, high=10_000, help="trees"),
            Setting("min_samples_leaf", int, 5, low=1, help="rows in each leaf at least"),
            Setting("max_features", float, 0.33, low=0.01, high=1.0, help="share of the inputs tried at each split")),
           "joblib", _forest, SklearnEstimator.load),
    Family("hgb", "gradient boosting (histogram)", "cpu", _boosting_settings(300, 0.06, 31), "joblib",
           _boosting("hgb", False), SklearnEstimator.load, note="no early stopping"),
    Family("knn", "nearest neighbours", "cpu",
           (Setting("k", int, 15, low=1, high=1000, help="neighbours"),
            Setting("weights", str, "distance", choices=("distance", "uniform"), help="how neighbours count")),
           "joblib (keeps the training rows)", _neighbours, SklearnEstimator.load, note="standardised inputs"),
    Family("trees", "gradient boosting (histogram), as the trees kind of earlier versions", "cpu",
           _boosting_settings(200, 0.1, 15), "joblib", _boosting("trees", "auto"), SklearnEstimator.load,
           fixed_seed=0, alias_of="hgb",
           note="the estimator and settings of the trees kind; early stopping when scikit-learn turns it on"),
    Family("mlp-sk", "scikit-learn network 128-64, as the mlp kind of earlier versions", "cpu",
           (Setting("max_iter", int, 300, low=1, high=100_000, help="training epochs at most"),),
           "joblib", _sklearn_mlp, SklearnEstimator.load,
           note="standardised inputs, early stopping; one network per target and one for the types"),
)

__all__ = ["ESTIMATOR_FILE", "SKLEARN_FAMILIES", "SklearnEstimator"]
