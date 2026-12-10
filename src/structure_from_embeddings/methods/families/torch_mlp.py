"""The ``mlp`` family: a multilayer perceptron in torch with one head for the targets and one for the classes.

Inputs and targets are standardised; the loss is the mean squared error of
the standardised targets plus the cross-entropy of the classes. AdamW,
fixed epochs and batches drawn in a seeded order; no tuning. It runs on the
GPU when the caller gives ``device="cuda"``, else on the CPU.

Saved as ``estimator.pt`` (the state dict, read back with
``torch.load(weights_only=True)``, so loading runs no pickled code) and
``estimator.json`` (shapes, classes, standardisation and settings).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .base import Family, FamilyError, FitCancelled, Setting, check_arrays, written

WEIGHTS_FILE = "estimator.pt"
SHAPE_FILE = "estimator.json"
SAVE_FORMAT = 1
PREDICT_BATCH = 65_536


def _torch() -> Any:
    import torch  # noqa: PLC0415

    return torch


def _network(torch: Any, n_in: int, n_out: int, width: int, layers: int, dropout: float) -> Any:
    nn = torch.nn
    parts: list[Any] = []
    size = n_in
    for _ in range(layers):
        parts += [nn.Linear(size, width), nn.GELU(), nn.Dropout(dropout)]
        size = width
    parts.append(nn.Linear(size, n_out))
    return nn.Sequential(*parts)


class TorchMLP:
    """The fitted or unfitted network, with what is needed to predict in the units of the targets."""

    def __init__(self, settings: Mapping[str, object], device: str = "cpu", seed: int = 1977, threads: int = 1) -> None:
        self.settings = dict(settings)
        self.device, self.seed, self.threads = device, seed, threads
        self.n_in = self.targets = 0
        self.classes = np.array([], dtype=np.int64)
        self.stats: dict[str, np.ndarray] = {}
        self.state: dict[str, Any] = {}
        self._net: Any = None

    def _build(self, torch: Any) -> Any:
        s = self.settings
        return _network(torch, self.n_in, self.targets + len(self.classes), int(s["width"]),  # type: ignore[call-overload]
                        int(s["layers"]), float(s["dropout"]))  # type: ignore[call-overload, arg-type]

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None] = lambda done: None,
            cancelled: Callable[[], bool] = lambda: False) -> None:
        torch = _torch()
        x, y, codes = check_arrays(X, Y, classes)
        self.n_in, self.targets = x.shape[1], y.shape[1]
        self.classes, index = np.unique(codes, return_inverse=True)
        x_mean, x_std = x.mean(0), x.std(0)
        y_mean, y_std = y.mean(0), y.std(0)
        x_std[x_std == 0] = 1.0
        y_std[y_std == 0] = 1.0
        self.stats = {"x_mean": x_mean.astype(np.float32), "x_std": x_std.astype(np.float32),
                      "y_mean": y_mean, "y_std": y_std}
        s = self.settings
        epochs, batch = int(s["epochs"]), int(s["batch_size"])  # type: ignore[call-overload]
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            torch.manual_seed(self.seed)
            device = torch.device("cuda" if self.device == "cuda" else "cpu")
            xs = torch.from_numpy(((x - x_mean) / x_std).astype(np.float32)).to(device)
            ys = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32)).to(device)
            cs = torch.from_numpy(index.astype(np.int64)).to(device)
            net = self._build(torch).to(device)
            optimiser = torch.optim.AdamW(net.parameters(), lr=float(s["learning_rate"]),  # type: ignore[arg-type]
                                          weight_decay=float(s["weight_decay"]))  # type: ignore[arg-type]
            rng = np.random.default_rng(self.seed)
            net.train()
            for epoch in range(epochs):
                if cancelled():
                    raise FitCancelled("mlp")
                order = torch.from_numpy(rng.permutation(len(x))).to(device)
                for start in range(0, len(x), batch):
                    pick = order[start:start + batch]
                    out = net(xs[pick])
                    loss = torch.zeros((), device=device)
                    if self.targets:
                        loss = loss + torch.mean((out[:, : self.targets] - ys[pick]) ** 2)
                    if len(self.classes) > 1:
                        loss = loss + torch.nn.functional.cross_entropy(out[:, self.targets:], cs[pick])
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                progress((epoch + 1) / epochs)
            net.eval()
            self.state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
            self._net = None
        finally:
            torch.set_num_threads(threads)

    def _module(self, torch: Any) -> Any:
        if not self.state:
            raise FamilyError("the mlp estimator is not fitted")
        if self._net is None:
            net = self._build(torch)
            net.load_state_dict(self.state)
            self._net = net.eval()
        return self._net

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = _torch()
        net = self._module(torch)
        z = ((np.asarray(X, dtype=np.float32) - self.stats["x_mean"]) / self.stats["x_std"]).astype(np.float32)
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            with torch.no_grad():
                chunks = [net(torch.from_numpy(z[i:i + PREDICT_BATCH])).numpy() for i in range(0, len(z), PREDICT_BATCH)]
        finally:
            torch.set_num_threads(threads)
        out = np.concatenate(chunks) if chunks else np.zeros((0, self.targets + len(self.classes)), np.float32)
        continuous = out[:, : self.targets].astype(np.float64) * self.stats["y_std"] + self.stats["y_mean"]
        codes = self.classes[out[:, self.targets:].argmax(axis=1)] if len(self.classes) else np.zeros(len(z), np.int64)
        return continuous, np.asarray(codes, dtype=np.int64)

    def save(self, folder: Path) -> list[Path]:
        torch = _torch()
        folder = Path(folder)
        weights, shape = folder / WEIGHTS_FILE, folder / SHAPE_FILE
        with written(weights) as part:
            torch.save(self.state, str(part))
        record = {"format": SAVE_FORMAT, "family": "mlp", "n_in": self.n_in, "targets": self.targets,
                  "classes": [int(c) for c in self.classes], "settings": self.settings, "seed": self.seed,
                  "threads": self.threads, "stats": {key: [float(v) for v in value] for key, value in self.stats.items()}}
        with written(shape) as part:
            part.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return [weights, shape]

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> TorchMLP:
        torch = _torch()
        folder = Path(folder)
        record = json.loads((folder / SHAPE_FILE).read_text(encoding="utf-8"))
        if record.get("format") != SAVE_FORMAT:
            raise FamilyError(f"{folder} does not hold an mlp estimator of format {SAVE_FORMAT}")
        model = cls(record["settings"], device=device, seed=int(record["seed"]), threads=int(record["threads"]))
        model.n_in, model.targets = int(record["n_in"]), int(record["targets"])
        model.classes = np.asarray(record["classes"], dtype=np.int64)
        model.stats = {key: np.asarray(value, dtype=np.float32 if key.startswith("x_") else np.float64)
                       for key, value in record["stats"].items()}
        model.state = torch.load(str(folder / WEIGHTS_FILE), map_location="cpu", weights_only=True)
        return model


def _make(settings: Mapping[str, object], device: str, seed: int, threads: int) -> TorchMLP:
    return TorchMLP(settings, device=device, seed=seed, threads=threads)


MLP_FAMILY = Family(
    "mlp", "multilayer perceptron (torch)", "gpu-optional",
    (Setting("width", int, 256, low=1, high=8192, help="units of each hidden layer"),
     Setting("layers", int, 2, low=1, high=16, help="hidden layers"),
     Setting("dropout", float, 0.1, low=0.0, high=0.9, help="dropout after each hidden layer"),
     Setting("learning_rate", float, 1e-3, low=1e-6, high=1.0, help="AdamW learning rate"),
     Setting("weight_decay", float, 1e-4, low=0.0, high=1.0, help="AdamW weight decay"),
     Setting("epochs", int, 60, low=1, high=10_000, help="passes over the training rows"),
     Setting("batch_size", int, 1024, low=1, high=1_000_000, help="rows per step")),
    "state dict and JSON (loaded with weights_only=True)", _make, TorchMLP.load,
    requires=(("torch", "nn"),), note="standardised inputs and targets; a type head; GPU when chosen",
)

__all__ = ["MLP_FAMILY", "SHAPE_FILE", "WEIGHTS_FILE", "TorchMLP"]
