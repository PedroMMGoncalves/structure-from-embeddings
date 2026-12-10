"""The gradient boosting libraries: ``xgb`` (XGBoost) and ``lgbm`` (LightGBM), each an optional extra.

Each family fits one booster per continuous target and one classifier of the
class codes with the library's own scikit-learn estimators, then predicts
with the fitted boosters themselves, so that a booster read back from its
file predicts exactly what it predicted when it was fitted. Both libraries
need classes numbered 0..K-1: the classifier learns the position of each
code, and the record maps positions back to codes. A class seen once is left
out of the classifier (``base.learnable``); with fewer than two learnable
classes every row gets the most common code.

Saved in the library's own format, written and read by Python (no pickle,
and no path handed to the library): ``estimator.json`` (format, family,
library and its version, settings, seed, threads, targets, codes and the
file of each booster) and one model per target plus one for the classes,
XGBoost's JSON (``estimator.target0.json`` ... ``estimator.types.json``) or
LightGBM's text (``estimator.target0.txt`` ... ``estimator.types.txt``).

Threads are the family's ``threads`` (``n_jobs`` when fitting, and every
prediction). XGBoost trains on the device it is given (``cuda`` or the
CPU) and always predicts on the CPU.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .base import (
    SEED,
    Estimator,
    Family,
    FamilyError,
    FitCancelled,
    Setting,
    check_arrays,
    learnable,
    written,
)

BOOSTER_RECORD = "estimator.json"  # the record of a booster set; the boosters are estimator.<part><suffix>
BOOSTER_FORMAT = 1
TYPES_PART = "types"  # the part name of the classifier's file


class BoosterSet:
    """Boosters of one library: one per target and a classifier, fitted together, saved in the library's format.

    A subclass names the family, the library module and the file suffix, and
    gives the library's estimators and how a booster predicts, is written
    and is read.
    """

    family: ClassVar[str] = ""
    module: ClassVar[str] = ""
    suffix: ClassVar[str] = ""

    def __init__(self, settings: Mapping[str, object], *, device: str = "cpu", seed: int = SEED,
                 threads: int = 1) -> None:
        self.settings: dict[str, Any] = dict(settings)
        self.device, self.seed, self.threads = device, seed, max(1, threads)
        self.targets = 0
        self.boosters: list[Any] = []
        self.classifier: Any = None
        self.codes = np.array([], dtype=np.int64)  # the code of each classifier position
        self.constant: int | None = None

    # what a library gives -------------------------------------------------------------------------------------

    def _library(self) -> Any:
        """The library's module (imported here, so that the registry loads without it)."""
        raise NotImplementedError

    def _regressor(self, library: Any) -> Any:
        raise NotImplementedError

    def _classifier(self, library: Any) -> Any:
        raise NotImplementedError

    def _booster(self, fitted: Any) -> Any:
        """The booster of a fitted estimator, ready to predict."""
        raise NotImplementedError

    def _values(self, booster: Any, x: np.ndarray) -> np.ndarray:
        """A booster's prediction: values (n,), or the probability of class 1 (n,) or of each class (n, K)."""
        raise NotImplementedError

    def _dump(self, booster: Any) -> bytes:
        raise NotImplementedError

    def _read(self, library: Any, data: bytes) -> Any:
        raise NotImplementedError

    # the estimator --------------------------------------------------------------------------------------------

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None] = lambda done: None,
            cancelled: Callable[[], bool] = lambda: False) -> None:
        x, y, codes = check_arrays(X, Y, classes)
        library = self._library()
        steps = y.shape[1] + 1
        boosters = []
        for j in range(y.shape[1]):
            if cancelled():
                raise FitCancelled(self.family)
            boosters.append(self._booster(self._regressor(library).fit(x, y[:, j])))
            progress((j + 1) / steps)
        if cancelled():
            raise FitCancelled(self.family)
        keep, majority = learnable(codes)
        learned = np.unique(codes[keep])
        if learned.size < 2:
            classifier, constant, learned = None, majority, np.array([], dtype=np.int64)
        else:
            positions = np.searchsorted(learned, codes[keep])
            classifier, constant = self._booster(self._classifier(library).fit(x[keep], positions)), None
        self.targets, self.boosters, self.classifier = y.shape[1], boosters, classifier
        self.codes, self.constant = learned.astype(np.int64), constant
        progress(1.0)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.boosters:
            raise FamilyError(f"the {self.family} estimator is not fitted")
        x = np.asarray(X, dtype=np.float64)
        if len(x) == 0:
            return np.zeros((0, self.targets)), np.zeros(0, dtype=np.int64)
        continuous = np.column_stack([np.asarray(self._values(booster, x), dtype=np.float64).reshape(len(x))
                                      for booster in self.boosters])
        if self.classifier is None:
            return continuous, np.full(len(x), self.constant, dtype=np.int64)
        scores = np.asarray(self._values(self.classifier, x), dtype=np.float64)
        positions = (scores > 0.5).astype(np.int64) if scores.ndim == 1 else scores.argmax(axis=1)
        return continuous, self.codes[positions]

    def save(self, folder: Path) -> list[Path]:
        if not self.boosters:
            raise FamilyError(f"the {self.family} estimator is not fitted")
        folder = Path(folder)
        named = {f"target{j}": booster for j, booster in enumerate(self.boosters)}
        if self.classifier is not None:
            named[TYPES_PART] = self.classifier
        paths, files = [], {}
        for name, booster in named.items():
            path = folder / f"estimator.{name}{self.suffix}"
            with written(path) as part:
                part.write_bytes(self._dump(booster))
            files[name] = path.name
            paths.append(path)
        record = {"format": BOOSTER_FORMAT, "family": self.family, "library": self.module,
                  "library_version": getattr(self._library(), "__version__", None), "settings": self.settings,
                  "seed": self.seed, "threads": self.threads, "targets": self.targets,
                  "codes": [int(c) for c in self.codes], "constant": self.constant, "files": files}
        path = folder / BOOSTER_RECORD
        with written(path) as part:
            part.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return [*paths, path]

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> BoosterSet:
        """Read what ``save`` wrote (the caller checks the files' sha256 first)."""
        folder = Path(folder)
        record = json.loads((folder / BOOSTER_RECORD).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("format") != BOOSTER_FORMAT or record.get("family") != cls.family:
            raise FamilyError(f"{folder} does not hold a {cls.family} estimator of format {BOOSTER_FORMAT}")
        files = {str(part): str(name) for part, name in dict(record["files"]).items()}
        if any(Path(name).name != name for name in files.values()):
            raise FamilyError(f"{folder / BOOSTER_RECORD} names a file outside its folder")
        estimator = cls(record["settings"], device=device, seed=int(record["seed"]), threads=int(record["threads"]))
        library = estimator._library()
        estimator.targets = int(record["targets"])
        estimator.boosters = [estimator._read(library, (folder / files[f"target{j}"]).read_bytes())
                              for j in range(estimator.targets)]
        if TYPES_PART in files:
            estimator.classifier = estimator._read(library, (folder / files[TYPES_PART]).read_bytes())
        estimator.codes = np.asarray(record["codes"], dtype=np.int64)
        estimator.constant = None if record["constant"] is None else int(record["constant"])
        return estimator


class XGBoostSet(BoosterSet):
    """XGBoost: ``XGBRegressor`` per target and ``XGBClassifier``; boosters saved as XGBoost JSON."""

    family, module, suffix = "xgb", "xgboost", ".json"

    def _library(self) -> Any:
        import xgboost  # noqa: PLC0415

        return xgboost

    def _options(self) -> dict[str, Any]:
        s = self.settings
        return {"n_estimators": int(s["n_estimators"]), "learning_rate": float(s["learning_rate"]),
                "max_depth": int(s["max_depth"]), "tree_method": str(s["tree_method"]),
                "device": "cuda" if self.device == "cuda" else "cpu", "n_jobs": self.threads,
                "random_state": self.seed}

    def _regressor(self, library: Any) -> Any:
        return library.XGBRegressor(**self._options())

    def _classifier(self, library: Any) -> Any:
        return library.XGBClassifier(**self._options())

    def _ready(self, booster: Any) -> Any:
        booster.set_param({"device": "cpu", "nthread": self.threads})  # predictions on the CPU, on the family's threads
        return booster

    def _booster(self, fitted: Any) -> Any:
        return self._ready(fitted.get_booster())

    def _values(self, booster: Any, x: np.ndarray) -> np.ndarray:
        return np.asarray(booster.inplace_predict(x))

    def _dump(self, booster: Any) -> bytes:
        return bytes(booster.save_raw(raw_format="json"))

    def _read(self, library: Any, data: bytes) -> Any:
        booster = library.Booster()
        booster.load_model(bytearray(data))
        return self._ready(booster)


class LightGBMSet(BoosterSet):
    """LightGBM: ``LGBMRegressor`` per target and ``LGBMClassifier``; boosters saved as LightGBM text."""

    family, module, suffix = "lgbm", "lightgbm", ".txt"

    def _library(self) -> Any:
        import lightgbm  # noqa: PLC0415

        return lightgbm

    def _options(self) -> dict[str, Any]:
        s = self.settings
        return {"n_estimators": int(s["n_estimators"]), "learning_rate": float(s["learning_rate"]),
                "num_leaves": int(s["num_leaves"]), "random_state": self.seed, "n_jobs": self.threads,
                "verbose": -1}

    def _regressor(self, library: Any) -> Any:
        return library.LGBMRegressor(**self._options())

    def _classifier(self, library: Any) -> Any:
        return library.LGBMClassifier(**self._options())

    def _booster(self, fitted: Any) -> Any:
        return fitted.booster_

    def _values(self, booster: Any, x: np.ndarray) -> np.ndarray:
        return np.asarray(booster.predict(x, num_threads=self.threads))

    def _dump(self, booster: Any) -> bytes:
        return str(booster.model_to_string()).encode("utf-8")

    def _read(self, library: Any, data: bytes) -> Any:
        return library.Booster(model_str=data.decode("utf-8"))


def _maker(kind: type[BoosterSet]) -> Callable[[Mapping[str, object], str, int, int], Estimator]:
    def make(settings: Mapping[str, object], device: str, seed: int, threads: int) -> Estimator:
        return kind(settings, device=device, seed=seed, threads=threads)

    return make


def _loader(kind: type[BoosterSet]) -> Callable[[Path, str], Estimator]:
    def load(folder: Path, device: str) -> Estimator:
        return kind.load(folder, device)

    return load


def _rounds(trees: int, rate: float) -> tuple[Setting, ...]:
    return (Setting("n_estimators", int, trees, low=1, high=100_000, help="boosting rounds (trees per target)"),
            Setting("learning_rate", float, rate, low=1e-6, high=1.0, help="shrinkage of each round"))


XGB_FAMILY = Family(
    "xgb", "gradient boosting (XGBoost)", "gpu-optional",
    (*_rounds(600, 0.05),
     Setting("max_depth", int, 6, low=1, high=32, help="depth of each tree"),
     Setting("tree_method", str, "hist", choices=("hist", "approx", "exact"),
             help="how splits are found; exact runs on the CPU only")),
    "native JSON (a booster per target and one for the types, and estimator.json)",
    _maker(XGBoostSet), _loader(XGBoostSet), requires=(("xgboost", "xgboost"),),
    note="one booster per target and a classifier for the types; trains on the GPU when chosen, predicts on the CPU",
)
LGBM_FAMILY = Family(
    "lgbm", "gradient boosting (LightGBM)", "cpu",
    (*_rounds(600, 0.05),
     Setting("num_leaves", int, 31, low=2, high=131_072, help="leaves of each tree")),
    "native text (a booster per target and one for the types, and estimator.json)",
    _maker(LightGBMSet), _loader(LightGBMSet), requires=(("lightgbm", "lightgbm"),),
    note="one booster per target and a classifier for the types",
)
BOOSTING_FAMILIES = (XGB_FAMILY, LGBM_FAMILY)

__all__ = ["BOOSTER_FORMAT", "BOOSTER_RECORD", "BOOSTING_FAMILIES", "LGBM_FAMILY", "TYPES_PART", "XGB_FAMILY",
           "BoosterSet", "LightGBMSet", "XGBoostSet"]
