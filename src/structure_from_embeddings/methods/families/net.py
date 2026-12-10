"""The ``net`` family: the multi-task network of ``methods.netmodel``, with its settings of earlier versions.

One network fits every target and the classes at once (``MultiTaskNet``).
The fitted weights are NumPy arrays, saved with joblib in
``estimator.joblib`` as the ``net`` model kind saves them. It trains on the
device the caller chooses (``MultiTaskNet.fit_device``); the ``net`` kind
of the experiments still takes the GPU whenever torch sees one. During the
fit it reports progress and looks for a cancel every
``netmodel.CHECK_STEPS`` optimiser steps.

This is the one family that imports a module of this package: the network
it wraps.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .base import Family, FamilyError, FitCancelled, Setting, check_arrays, written

ESTIMATOR_FILE = "estimator.joblib"
SAVE_FORMAT = 1


class NetEstimator:
    """``MultiTaskNet`` behind the estimator protocol."""

    def __init__(self, settings: Mapping[str, object], seed: int = 1977, threads: int = 1,
                 device: str = "cpu") -> None:
        self.settings, self.seed, self.threads, self.device = dict(settings), seed, threads, device
        self.net: Any = None

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None] = lambda done: None,
            cancelled: Callable[[], bool] = lambda: False) -> None:
        from ..netmodel import FitStopped, MultiTaskNet, torch_module  # noqa: PLC0415

        x, y, codes = check_arrays(X, Y, classes)
        if cancelled():
            raise FitCancelled("net")
        torch = torch_module("Family net")
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            s = self.settings
            net = MultiTaskNet(steps=int(s["steps"]), batch=int(s["batch"]),  # type: ignore[call-overload]
                               width=int(s["width"]), dropout=float(s["dropout"]),  # type: ignore[call-overload, arg-type]
                               seed=self.seed)
            net.fit_device = "cuda" if self.device == "cuda" else "cpu"
            # a cancel is seen, and progress told, every netmodel.CHECK_STEPS optimiser steps
            self.net = net.fit(x, y, codes, progress=progress, cancelled=cancelled)
        except FitStopped as exc:
            raise FitCancelled("net") from exc
        finally:
            torch.set_num_threads(threads)
        progress(1.0)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.net is None:
            raise FamilyError("the net estimator is not fitted")
        x = np.asarray(X, dtype=np.float64)
        return self.net.predict_targets(x), np.asarray(self.net.predict_types(x), dtype=np.int64)

    def save(self, folder: Path) -> list[Path]:
        import joblib  # noqa: PLC0415

        path = Path(folder) / ESTIMATOR_FILE
        with written(path) as part:
            joblib.dump({"format": SAVE_FORMAT, "family": "net", "settings": self.settings, "seed": self.seed,
                         "threads": self.threads, "net": self.net}, str(part), compress=3)
        return [path]

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> NetEstimator:
        import joblib  # noqa: PLC0415

        payload = joblib.load(Path(folder) / ESTIMATOR_FILE)
        if not isinstance(payload, dict) or payload.get("format") != SAVE_FORMAT:
            raise FamilyError(f"{folder} does not hold a net estimator of format {SAVE_FORMAT}")
        estimator = cls(payload["settings"], seed=int(payload["seed"]), threads=int(payload["threads"]), device=device)
        estimator.net = payload["net"]
        return estimator


def _make(settings: Mapping[str, object], device: str, seed: int, threads: int) -> NetEstimator:
    return NetEstimator(settings, seed=seed, threads=threads, device=device)


NET_FAMILY = Family(
    "net", "multi-task network (torch), as the net kind of earlier versions", "gpu-optional",
    (Setting("steps", int, 3000, low=1, high=1_000_000, help="optimiser steps"),
     Setting("batch", int, 16384, low=1, high=1_000_000, help="rows per step, drawn with replacement"),
     Setting("width", int, 128, low=1, high=8192, help="units of each of the three hidden layers"),
     Setting("dropout", float, 0.1, low=0.0, high=0.9, help="dropout before the output layer")),
    "joblib (NumPy weights, as the net kind)", _make, NetEstimator.load,
    requires=(("torch", "nn"),), alias_of=None,
    note="one network for every target and the types; GPU when chosen",
)

__all__ = ["ESTIMATOR_FILE", "NET_FAMILY", "NetEstimator"]
