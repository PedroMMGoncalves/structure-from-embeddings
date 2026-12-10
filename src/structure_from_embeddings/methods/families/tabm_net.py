"""The ``tabm`` family: TabM (the optional extra ``tabm``), an ensemble of k multilayer perceptrons in one network.

``tabm.TabM.make`` builds the network with the library's defaults (k 32,
3 blocks of 512, dropout 0.1); it gives k predictions per row, shape
``(rows, k, outputs)``. The outputs are the standardised targets and one
logit per class (a type head). Each of the k predictions is trained on its
own, as the library recommends: the loss is the mean squared error of the
targets plus the cross-entropy of the classes over every member, with
AdamW (learning rate 2e-3, weight decay 3e-4, the library's recommended
optimiser), fixed epochs and seeded batches. A prediction is the mean of the
k members for the targets and the class of the mean of their probabilities.
It trains on the GPU when the caller gives ``device="cuda"``; it predicts on
the CPU. A cancel is looked for before every batch.

Saved as ``estimator.pt`` (the state dict, read back with
``torch.load(weights_only=True)``, so loading runs no pickled code) and
``estimator.json`` (the network's shape, classes, standardisation,
settings and the library's version).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .base import SEED, Family, FamilyError, FitCancelled, Setting, check_arrays, written

TABM_WEIGHTS = "estimator.pt"
TABM_RECORD = "estimator.json"
TABM_FORMAT = 1
TABM_PREDICT_ROWS = 2048  # rows per prediction batch: k members of 512 units each take about 130 MB


def _libraries() -> tuple[Any, Any]:
    import tabm  # noqa: PLC0415
    import torch  # noqa: PLC0415

    return torch, tabm


class TabMEstimator:
    """The TabM network, fitted or not, with what is needed to predict in the units of the targets."""

    def __init__(self, settings: Mapping[str, object], *, device: str = "cpu", seed: int = SEED,
                 threads: int = 1) -> None:
        self.settings: dict[str, Any] = dict(settings)
        self.device, self.seed, self.threads = device, seed, max(1, threads)
        self.n_in = self.targets = 0
        self.classes = np.array([], dtype=np.int64)
        self.stats: dict[str, np.ndarray] = {}
        self.state: dict[str, Any] = {}
        self._net: Any = None

    def _build(self, tabm: Any) -> Any:
        s = self.settings
        try:
            return tabm.TabM.make(n_num_features=self.n_in, d_out=self.targets + len(self.classes), k=int(s["k"]),
                                  n_blocks=int(s["n_blocks"]), d_block=int(s["d_block"]), dropout=float(s["dropout"]))
        except TypeError as exc:
            version = getattr(tabm, "__version__", "?")
            raise FamilyError(f"tabm {version} does not build TabM as this family asks ({exc}); the family is "
                              "written for TabM.make of tabm 0.0.3") from exc

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None] = lambda done: None,
            cancelled: Callable[[], bool] = lambda: False) -> None:
        torch, tabm = _libraries()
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
        epochs, batch, t = int(s["epochs"]), int(s["batch_size"]), self.targets
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            torch.manual_seed(self.seed)
            device = torch.device("cuda" if self.device == "cuda" else "cpu")
            xs = torch.from_numpy(((x - x_mean) / x_std).astype(np.float32)).to(device)
            ys = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32)).to(device)
            cs = torch.from_numpy(index.astype(np.int64)).to(device)
            net = self._build(tabm).to(device)
            optimiser = torch.optim.AdamW(net.parameters(), lr=float(s["learning_rate"]),
                                          weight_decay=float(s["weight_decay"]))
            rng = np.random.default_rng(self.seed)
            net.train()
            for epoch in range(epochs):
                order = torch.from_numpy(rng.permutation(len(x))).to(device)
                for start in range(0, len(x), batch):
                    if cancelled():
                        raise FitCancelled("tabm")
                    pick = order[start:start + batch]
                    out = net(xs[pick])  # (rows, k, outputs): each member is trained on its own
                    loss = torch.zeros((), device=device)
                    if t:
                        loss = loss + torch.mean((out[:, :, :t] - ys[pick][:, None, :]) ** 2)
                    if len(self.classes) > 1:
                        members = out.shape[1]
                        loss = loss + torch.nn.functional.cross_entropy(out[:, :, t:].flatten(0, 1),
                                                                        cs[pick].repeat_interleave(members))
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                progress((epoch + 1) / epochs)
            net.eval()
            self.state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
            self._net = None
        finally:
            torch.set_num_threads(threads)

    def _module(self, tabm: Any) -> Any:
        if not self.state:
            raise FamilyError("the tabm estimator is not fitted")
        if self._net is None:
            net = self._build(tabm)
            net.load_state_dict(self.state)
            self._net = net.eval()
        return self._net

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch, tabm = _libraries()
        net = self._module(tabm)
        z = ((np.asarray(X, dtype=np.float32) - self.stats["x_mean"]) / self.stats["x_std"]).astype(np.float32)
        t = self.targets
        means, picked = [], []
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            with torch.no_grad():
                for i in range(0, len(z), TABM_PREDICT_ROWS):
                    out = net(torch.from_numpy(z[i:i + TABM_PREDICT_ROWS]))
                    means.append(out[:, :, :t].mean(dim=1).numpy())
                    if len(self.classes):
                        picked.append(out[:, :, t:].softmax(dim=-1).mean(dim=1).argmax(dim=1).numpy())
        finally:
            torch.set_num_threads(threads)
        mean = np.concatenate(means) if means else np.zeros((0, t), np.float32)
        continuous = mean.astype(np.float64) * self.stats["y_std"] + self.stats["y_mean"]
        positions = np.concatenate(picked) if picked else np.zeros(len(z), np.int64)
        codes = self.classes[positions] if len(self.classes) else np.zeros(len(z), np.int64)
        return continuous, np.asarray(codes, dtype=np.int64)

    def save(self, folder: Path) -> list[Path]:
        torch, tabm = _libraries()
        if not self.state:
            raise FamilyError("the tabm estimator is not fitted")
        folder = Path(folder)
        weights, shape = folder / TABM_WEIGHTS, folder / TABM_RECORD
        with written(weights) as part:
            torch.save(self.state, str(part))
        record = {"format": TABM_FORMAT, "family": "tabm", "library_version": getattr(tabm, "__version__", None),
                  "n_in": self.n_in, "targets": self.targets, "classes": [int(c) for c in self.classes],
                  "settings": self.settings, "seed": self.seed, "threads": self.threads,
                  "stats": {key: [float(v) for v in value] for key, value in self.stats.items()}}
        with written(shape) as part:
            part.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return [weights, shape]

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> TabMEstimator:
        torch, _tabm = _libraries()
        folder = Path(folder)
        record = json.loads((folder / TABM_RECORD).read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("format") != TABM_FORMAT or record.get("family") != "tabm":
            raise FamilyError(f"{folder} does not hold a tabm estimator of format {TABM_FORMAT}")
        model = cls(record["settings"], device=device, seed=int(record["seed"]), threads=int(record["threads"]))
        model.n_in, model.targets = int(record["n_in"]), int(record["targets"])
        model.classes = np.asarray(record["classes"], dtype=np.int64)
        model.stats = {key: np.asarray(value, dtype=np.float32 if key.startswith("x_") else np.float64)
                       for key, value in record["stats"].items()}
        model.state = torch.load(str(folder / TABM_WEIGHTS), map_location="cpu", weights_only=True)
        return model


def _make(settings: Mapping[str, object], device: str, seed: int, threads: int) -> TabMEstimator:
    return TabMEstimator(settings, device=device, seed=seed, threads=threads)


def _load(folder: Path, device: str) -> TabMEstimator:
    return TabMEstimator.load(folder, device)


TABM_FAMILY = Family(
    "tabm", "modern tabular network (TabM)", "gpu-optional",
    (Setting("k", int, 32, low=1, high=256, help="members of the ensemble"),
     Setting("n_blocks", int, 3, low=1, high=16, help="hidden blocks"),
     Setting("d_block", int, 512, low=1, high=8192, help="units of each block"),
     Setting("dropout", float, 0.1, low=0.0, high=0.9, help="dropout in each block"),
     Setting("learning_rate", float, 2e-3, low=1e-6, high=1.0, help="AdamW learning rate"),
     Setting("weight_decay", float, 3e-4, low=0.0, high=1.0, help="AdamW weight decay"),
     Setting("epochs", int, 30, low=1, high=10_000, help="passes over the training rows"),
     Setting("batch_size", int, 256, low=1, high=1_000_000, help="rows per step")),
    "state dict and JSON (loaded with weights_only=True)", _make, _load,
    requires=(("tabm", "tabm"), ("torch", "tabm")),
    note="standardised inputs and targets; a type head; GPU when chosen (slow on a CPU)",
)

__all__ = ["TABM_FAMILY", "TABM_FORMAT", "TABM_PREDICT_ROWS", "TABM_RECORD", "TABM_WEIGHTS", "TabMEstimator"]
