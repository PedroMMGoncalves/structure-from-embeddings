"""Stand-ins for the optional libraries of the model families that may not be installed: xgboost and tabm.

Each stand-in has only the part of the library's API that a family calls,
with the rules of the real library that the family depends on: the
parameters each call takes (an unknown one is a TypeError, so a misspelt
option fails), classes numbered 0..K-1 for XGBoost's classifier, models
written and read as raw JSON, and TabM's output of k predictions per row,
(rows, k, d_out). They learn for real, with small linear models or a small
torch network, so a family fitted on them must predict what it learned, and
a model read back must predict the same. Every estimator or network made is
recorded in ``made`` with its parameters, so a test can check what the
family asked of the library.

``install(monkeypatch, name)`` puts one into ``sys.modules`` for one test;
``importlib.util.find_spec`` then finds it, so the family counts as
available.
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

XGB_PARAMETERS = {"n_estimators", "learning_rate", "max_depth", "tree_method", "device", "n_jobs", "random_state"}
XGB_BOOSTER_PARAMETERS = {"device", "nthread"}
TABM_PARAMETERS = {"n_num_features", "cat_cardinalities", "d_out", "num_embeddings", "arch_type", "k", "n_blocks",
                   "d_block", "dropout"}
TABM_DEFAULTS = {"k": 32, "n_blocks": 3, "d_block": 512, "dropout": 0.1}


def _module(name: str, version: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__version__ = version  # type: ignore[attr-defined]
    module.made = []  # type: ignore[attr-defined]
    return module


def _least_squares(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ridge weights and intercepts of y (n,) or (n, m) on x."""
    mean_x, mean_y = x.mean(0), y.mean(0)
    xc = x - mean_x
    weights = np.linalg.solve(xc.T @ xc + 1e-3 * np.eye(x.shape[1]), xc.T @ (y - mean_y))
    return weights, mean_y - mean_x @ weights


def xgboost_module() -> types.ModuleType:
    """XGBRegressor, XGBClassifier and Booster: fit, get_booster, set_param, inplace_predict, save_raw, load_model."""
    module = _module("xgboost", "2.1.0+standin")

    class Booster:
        def __init__(self) -> None:
            self.model: dict[str, Any] | None = None
            self.params: dict[str, object] = {}

        def set_param(self, params: dict[str, object]) -> None:
            unknown = set(params) - XGB_BOOSTER_PARAMETERS
            if unknown:
                raise TypeError(f"stand-in Booster.set_param: unknown parameters {sorted(unknown)}")
            if params.get("device", "cpu") not in ("cpu", "cuda"):
                raise ValueError(params["device"])
            self.params.update(params)

        def inplace_predict(self, data: Any) -> np.ndarray:
            if self.model is None:
                raise ValueError("stand-in Booster: no model")
            x = np.asarray(data, dtype=np.float64)
            score = x @ np.asarray(self.model["w"]) + np.asarray(self.model["b"])
            if self.model["kind"] == "binary":
                score = 1.0 / (1.0 + np.exp(-score))
            elif self.model["kind"] == "multi":
                score = np.exp(score - score.max(axis=1, keepdims=True))
                score = score / score.sum(axis=1, keepdims=True)
            return score.astype(np.float32)  # XGBoost predicts in float32

        def save_raw(self, raw_format: str = "ubj") -> bytearray:
            if raw_format != "json":
                raise ValueError(f"stand-in Booster.save_raw: raw_format {raw_format!r}")
            return bytearray(json.dumps({"learner": {"standin": self.model}}).encode("utf-8"))

        def load_model(self, fname: Any) -> None:
            if isinstance(fname, bytearray):
                text = bytes(fname)
            elif isinstance(fname, (str, os.PathLike)):
                text = Path(fname).read_bytes()
            else:
                raise TypeError(f"stand-in Booster.load_model: {type(fname).__name__}")
            self.model = json.loads(text)["learner"]["standin"]

    class _Model:
        def __init__(self, **params: object) -> None:
            unknown = set(params) - XGB_PARAMETERS
            if unknown:
                raise TypeError(f"stand-in {type(self).__name__}: unknown parameters {sorted(unknown)}")
            if params.get("device", "cpu") not in ("cpu", "cuda") or \
                    params.get("tree_method", "hist") not in ("hist", "approx", "exact"):
                raise ValueError(params)
            self.params = params
            module.made.append((type(self).__name__, dict(params)))  # type: ignore[attr-defined]
            self._booster: Booster | None = None

        def _fitted(self, model: dict[str, Any]) -> Any:
            booster = Booster()
            booster.model = model
            booster.set_param({"device": self.params.get("device", "cpu"), "nthread": self.params.get("n_jobs", 0)})
            self._booster = booster
            return self

        def get_booster(self) -> Booster:
            if self._booster is None:
                raise ValueError("need to call fit first")
            return self._booster

    class XGBRegressor(_Model):
        def fit(self, X: Any, y: Any) -> Any:
            target = np.asarray(y, dtype=np.float64)
            if target.ndim != 1:
                raise ValueError("stand-in XGBRegressor: one target")
            weights, intercept = _least_squares(np.asarray(X, dtype=np.float64), target)
            return self._fitted({"kind": "reg", "w": weights.tolist(), "b": float(intercept)})

    class XGBClassifier(_Model):
        def fit(self, X: Any, y: Any) -> Any:
            labels = np.asarray(y)
            found = np.unique(labels)
            if not np.array_equal(found, np.arange(found.size)):
                raise ValueError(f"Invalid classes inferred from unique values of `y`.  Expected: "
                                 f"{np.arange(found.size)}, got {found}")
            x = np.asarray(X, dtype=np.float64)
            if found.size == 2:
                weights, intercept = _least_squares(x, 4.0 * labels - 2.0)
                return self._fitted({"kind": "binary", "w": weights.tolist(), "b": float(intercept)})
            weights, intercept = _least_squares(x, 4.0 * np.eye(found.size)[labels])
            return self._fitted({"kind": "multi", "w": weights.tolist(), "b": intercept.tolist()})

    module.Booster = Booster  # type: ignore[attr-defined]
    module.XGBRegressor = XGBRegressor  # type: ignore[attr-defined]
    module.XGBClassifier = XGBClassifier  # type: ignore[attr-defined]
    return module


def tabm_module() -> types.ModuleType:
    """TabM.make(n_num_features=, d_out=, k=, n_blocks=, d_block=, dropout=): a torch module giving (rows, k, d_out)."""
    import torch

    module = _module("tabm", "0.0.3+standin")

    class TabM(torch.nn.Module):
        def __init__(self, *, n_num_features: int, d_out: int, k: int, n_blocks: int, d_block: int,
                     dropout: float) -> None:
            super().__init__()
            layers: list[torch.nn.Module] = []
            size = n_num_features
            for _ in range(n_blocks):
                layers += [torch.nn.Linear(size, d_block), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
                size = d_block
            self.backbone = torch.nn.Sequential(*layers)
            self.members = torch.nn.Parameter(1.0 + 0.1 * torch.randn(k, size))  # one scaling per member
            self.head = torch.nn.Linear(size, d_out)

        def forward(self, x_num: torch.Tensor | None = None, x_cat: torch.Tensor | None = None) -> torch.Tensor:
            if x_num is None or x_cat is not None:
                raise ValueError("stand-in TabM: numerical inputs only")
            hidden = self.backbone(x_num)[:, None, :] * self.members[None]
            return self.head(hidden)

        @classmethod
        def make(cls, **kwargs: Any) -> TabM:
            unknown = set(kwargs) - TABM_PARAMETERS
            if unknown:
                raise TypeError(f"stand-in TabM.make: unknown parameters {sorted(unknown)}")
            if kwargs.get("cat_cardinalities") or kwargs.get("num_embeddings") is not None:
                raise ValueError("stand-in TabM.make: no categorical inputs and no embeddings")
            module.made.append(dict(kwargs))  # type: ignore[attr-defined]
            options = {**TABM_DEFAULTS, **kwargs}
            return cls(n_num_features=int(options["n_num_features"]), d_out=int(options["d_out"]),
                       k=int(options["k"]), n_blocks=int(options["n_blocks"]), d_block=int(options["d_block"]),
                       dropout=float(options["dropout"]))

    module.TabM = TabM  # type: ignore[attr-defined]
    return module


MAKERS = {"xgboost": xgboost_module, "tabm": tabm_module}


def install(monkeypatch: Any, name: str) -> types.ModuleType:
    """The stand-in of ``name`` in ``sys.modules`` for the rest of one test."""
    module = MAKERS[name]()
    monkeypatch.setitem(sys.modules, name, module)
    return module
