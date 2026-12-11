"""The ``temporal`` family: the network the study retained, a transformer over the yearly embeddings and a trunk.

The yearly embeddings of a cell (``data.context``, block ``years``: the year
and the 8 before it, ordered back from the year, each with a usable flag)
pass through a linear embedding to ``d`` units plus a learned embedding of
the offset to the year, a transformer encoder of ``layers`` layers over the
usable years (pre-norm, GELU, dropout 0.1), and a masked mean. The trunk
reads that history beside every other input (the embeddings and the other
context blocks): 1024-1024-512 units with GELU and dropout 0.1 after the
first two, then the targets and the class scores.

Training as in the study: inputs standardised with the training rows (the
other inputs per column, the yearly embeddings per dimension over the usable
years), targets divided by their spread; loss: weight x Huber(0.5) of each
target plus ``class_weight`` x the cross-entropy of the classes, a cell
weighted ``low_weight`` when it is closed and low (cover at least
``low_cover`` and height below ``low_height``) and 1 otherwise. AdamW
(learning rate 1e-3, weight decay 1e-4), OneCycle to 2e-3 over every step,
30 epochs, batches of 8192 rows (smaller with fewer rows, so that an epoch
has at least 16 steps). The study's third output, closed-and-low, is not
kept: the classes here are the typology's.

The family needs the columns of its inputs (``describe_inputs``, called by
``maps.train`` before the fit) to find the yearly block, and the names of
its targets to find cover and height for the weight. Saved as
``estimator.pt`` (the state dict, loaded with ``weights_only=True``) and
``estimator.json`` (layout, standardisation, classes and settings).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .base import Family, FamilyError, FitCancelled, Setting, written

WEIGHTS_FILE = "estimator.pt"
SHAPE_FILE = "estimator.json"
SAVE_FORMAT = 1
PREDICT_BATCH = 16_384
MIN_STEPS = 16  # an epoch has at least this many steps: the batch shrinks with few rows
POSITIONS = 9  # the year and the 8 before it
# the names of the yearly block (data.context): y<p>_<column> for the year minus p, yok<p> its usable flag
_YEARS_COLUMN = re.compile(r"^y(\d)_(.+)$")
_OK_COLUMN = re.compile(r"^yok(\d)$")


def sequence_layout(columns: Sequence[str]) -> dict[str, Any]:
    """Where the yearly block lies among the input columns: the other columns, the yearly ones by position and
    dimension, and the usable flags by position; FamilyError when the block is missing or incomplete."""
    years: dict[int, list[int]] = {}
    ok: dict[int, int] = {}
    other = []
    for j, name in enumerate(columns):
        if (m := _YEARS_COLUMN.match(name)) is not None:
            years.setdefault(int(m.group(1)), []).append(j)
        elif (m := _OK_COLUMN.match(name)) is not None:
            ok[int(m.group(1))] = j
        else:
            other.append(j)
    if sorted(years) != list(range(POSITIONS)) or sorted(ok) != list(range(POSITIONS)) or \
            len({len(v) for v in years.values()}) != 1:
        raise FamilyError("the yearly inputs (block years) are missing or incomplete")
    return {"other": other, "years": [years[p] for p in range(POSITIONS)], "ok": [ok[p] for p in range(POSITIONS)]}


def _torch() -> Any:
    import torch  # noqa: PLC0415

    return torch


def build_network(torch: Any, n_other: int, positions: int, dims: int, n_out: int, s: Mapping[str, Any]) -> Any:
    """The temporal network of the study for ``n_other`` other inputs and ``positions`` years of ``dims`` values."""
    nn = torch.nn
    d, heads, layers, ff = int(s["d"]), int(s["heads"]), int(s["layers"]), int(s["ff"])

    class TemporalNet(nn.Module):  # type: ignore[name-defined,misc]
        def __init__(self) -> None:
            super().__init__()
            self.year = nn.Linear(dims, d)
            self.offset = nn.Embedding(positions, d)  # position p: the year minus p
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1, activation="gelu", batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.trunk = nn.Sequential(nn.Linear(n_other + d, 1024), nn.GELU(), nn.Dropout(0.1),
                                       nn.Linear(1024, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 512),
                                       nn.GELU(), nn.Linear(512, n_out))

        def forward(self, seq: Any, valid: Any, other: Any) -> Any:
            seq = torch.where(valid[..., None], seq, torch.zeros((), dtype=seq.dtype, device=seq.device))
            h = self.year(seq) + self.offset.weight[None]
            none = ~valid.any(dim=1)
            pad = ~valid & ~none[:, None]  # a cell without usable years attends to empty tokens; its history is 0
            h = self.norm(self.encoder(h, src_key_padding_mask=pad))
            w = valid.to(h.dtype)[..., None]
            pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            return self.trunk(torch.cat([other, pooled], dim=1))

    return TemporalNet()


class TemporalEstimator:
    """The temporal network behind the estimator protocol."""

    def __init__(self, settings: Mapping[str, object], device: str = "cpu", seed: int = 1977, threads: int = 1) -> None:
        self.settings = dict(settings)
        self.device, self.seed, self.threads = device, seed, threads
        self.layout: dict[str, Any] = {}
        self.target_names: list[str] = []
        self.targets = 0
        self.classes = np.array([], dtype=np.int64)
        self.stats: dict[str, np.ndarray] = {}
        self.state: dict[str, Any] = {}
        self._net: Any = None

    def describe_inputs(self, columns: Sequence[str], targets: Sequence[str]) -> None:
        """The names of the input columns (to find the yearly block) and of the targets."""
        self.layout = sequence_layout(list(columns))
        self.layout["width"] = len(columns)
        self.target_names = list(targets)

    def _split(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Other inputs (n, k), yearly embeddings (n, positions, dims) and usable flags (n, positions)."""
        if not self.layout:
            raise FamilyError("the temporal family needs the names of its input columns (describe_inputs)")
        x = np.asarray(X, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.layout["width"]:
            raise FamilyError(f"inputs {x.shape} do not have the {self.layout['width']} columns described")
        other = x[:, self.layout["other"]]
        seq = np.stack([x[:, index] for index in self.layout["years"]], axis=1)
        valid = x[:, self.layout["ok"]] > 0.5
        return other, seq, valid

    def _weights(self, y: np.ndarray) -> np.ndarray:
        s = self.settings
        if "cover" not in self.target_names or "height" not in self.target_names:
            return np.ones(len(y), dtype=np.float32)
        cover, height = y[:, self.target_names.index("cover")], y[:, self.target_names.index("height")]
        low = (cover >= float(s["low_cover"])) & (height < float(s["low_height"]))  # type: ignore[arg-type]
        return np.where(low, float(s["low_weight"]), 1.0).astype(np.float32)  # type: ignore[arg-type]

    def _build(self, torch: Any) -> Any:
        positions, dims = len(self.layout["years"]), len(self.layout["years"][0])
        return build_network(torch, len(self.layout["other"]), positions, dims, self.targets + len(self.classes),
                             self.settings)

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None] = lambda done: None,
            cancelled: Callable[[], bool] = lambda: False) -> None:
        torch = _torch()
        other, seq, valid = self._split(X)
        y = np.asarray(Y, dtype=np.float64)
        y = y[:, None] if y.ndim == 1 else y
        codes = np.asarray(classes).astype(np.int64)
        if len(other) < 2 or y.shape[0] != len(other) or codes.shape != (len(other),):
            raise FamilyError(f"inputs {np.shape(X)}, targets {y.shape} and classes {codes.shape} do not match")
        if not (np.isfinite(other).all() and np.isfinite(y).all() and np.isfinite(seq).all()):
            raise FamilyError("inputs and targets must be finite")
        self.targets = y.shape[1]
        self.classes, index = np.unique(codes, return_inverse=True)
        o_mean, o_std = other.mean(0), other.std(0)
        o_std[o_std < 1e-6] = 1.0
        used = valid[..., None]
        count = np.maximum(used.sum(axis=(0, 1)), 1)
        s_mean = (seq * used).sum(axis=(0, 1)) / count
        s_std = np.sqrt(np.maximum(((seq - s_mean) ** 2 * used).sum(axis=(0, 1)) / count, 0.0))
        s_std[s_std < 1e-6] = 1.0
        y_mean, y_std = y.mean(0), y.std(0)
        y_std[y_std == 0] = 1.0
        self.stats = {"o_mean": o_mean.astype(np.float32), "o_std": o_std.astype(np.float32),
                      "s_mean": s_mean.astype(np.float32), "s_std": s_std.astype(np.float32),
                      "y_mean": y_mean, "y_std": y_std}
        weight = self._weights(y)
        s = self.settings
        epochs = int(s["epochs"])  # type: ignore[call-overload]
        batch = max(1, min(int(s["batch"]), len(other) // MIN_STEPS or 1))  # type: ignore[call-overload]
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            torch.manual_seed(self.seed)
            device = torch.device("cuda" if self.device == "cuda" else "cpu")
            os_ = torch.from_numpy(np.clip((other - o_mean) / o_std, -30, 30).astype(np.float32)).to(device)
            ss = torch.from_numpy(np.clip((seq - s_mean) / s_std, -30, 30).astype(np.float32)).to(device)
            vs = torch.from_numpy(valid).to(device)
            ys = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32)).to(device)
            ws = torch.from_numpy(weight).to(device)
            cs = torch.from_numpy(index.astype(np.int64)).to(device)
            net = self._build(torch).to(device)
            steps = max(1, epochs * (len(other) // batch))
            optimiser = torch.optim.AdamW(net.parameters(), lr=float(s["learning_rate"]),  # type: ignore[arg-type]
                                          weight_decay=float(s["weight_decay"]))  # type: ignore[arg-type]
            plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=float(s["max_learning_rate"]),  # type: ignore[arg-type]
                                                       total_steps=steps)
            huber = torch.nn.HuberLoss(reduction="none", delta=0.5)
            rng = np.random.default_rng(self.seed)
            done = 0
            net.train()
            for epoch in range(epochs):
                if cancelled():
                    raise FitCancelled("temporal")
                order = torch.from_numpy(rng.permutation(len(other))).to(device)
                for start in range(0, (len(other) // batch) * batch, batch):
                    pick = order[start:start + batch]
                    out = net(ss[pick], vs[pick], os_[pick])
                    loss = (ws[pick] * huber(out[:, : self.targets], ys[pick]).sum(dim=1)).mean()
                    if len(self.classes) > 1:
                        loss = loss + float(s["class_weight"]) * torch.nn.functional.cross_entropy(  # type: ignore[arg-type]
                            out[:, self.targets:], cs[pick])
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    optimiser.step()
                    if done < steps:
                        plan.step()
                        done += 1
                progress((epoch + 1) / epochs)
            net.eval()
            self.state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
            self._net = None
        finally:
            torch.set_num_threads(threads)

    def _module(self, torch: Any) -> Any:
        if not self.state:
            raise FamilyError("the temporal estimator is not fitted")
        if self._net is None:
            net = self._build(torch)
            net.load_state_dict(self.state)
            self._net = net.eval()
        return self._net

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = _torch()
        net = self._module(torch)
        other, seq, valid = self._split(X)
        st = self.stats
        o = np.nan_to_num(np.clip((other - st["o_mean"]) / st["o_std"], -30, 30)).astype(np.float32)
        q = np.nan_to_num(np.clip((seq - st["s_mean"]) / st["s_std"], -30, 30)).astype(np.float32)
        threads = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            with torch.no_grad():
                chunks = [net(torch.from_numpy(q[i:i + PREDICT_BATCH]), torch.from_numpy(valid[i:i + PREDICT_BATCH]),
                              torch.from_numpy(o[i:i + PREDICT_BATCH])).numpy()
                          for i in range(0, len(o), PREDICT_BATCH)]
        finally:
            torch.set_num_threads(threads)
        out = np.concatenate(chunks) if chunks else np.zeros((0, self.targets + len(self.classes)), np.float32)
        continuous = out[:, : self.targets].astype(np.float64) * st["y_std"] + st["y_mean"]
        codes = self.classes[out[:, self.targets:].argmax(axis=1)] if len(self.classes) else np.zeros(len(o), np.int64)
        return continuous, np.asarray(codes, dtype=np.int64)

    def save(self, folder: Path) -> list[Path]:
        torch = _torch()
        folder = Path(folder)
        weights, shape = folder / WEIGHTS_FILE, folder / SHAPE_FILE
        with written(weights) as part:
            torch.save(self.state, str(part))
        record = {"format": SAVE_FORMAT, "family": "temporal", "layout": self.layout, "target_names": self.target_names,
                  "targets": self.targets, "classes": [int(c) for c in self.classes], "settings": self.settings,
                  "seed": self.seed, "threads": self.threads,
                  "stats": {key: [float(v) for v in value] for key, value in self.stats.items()}}
        with written(shape) as part:
            part.write_text(json.dumps(record), encoding="utf-8")
        return [weights, shape]

    @classmethod
    def load(cls, folder: Path, device: str = "cpu") -> TemporalEstimator:
        torch = _torch()
        folder = Path(folder)
        record = json.loads((folder / SHAPE_FILE).read_text(encoding="utf-8"))
        if record.get("format") != SAVE_FORMAT or record.get("family") != "temporal":
            raise FamilyError(f"{folder} does not hold a temporal estimator of format {SAVE_FORMAT}")
        model = cls(record["settings"], device=device, seed=int(record["seed"]), threads=int(record["threads"]))
        model.layout, model.target_names = dict(record["layout"]), list(record["target_names"])
        model.targets = int(record["targets"])
        model.classes = np.asarray(record["classes"], dtype=np.int64)
        model.stats = {key: np.asarray(value, dtype=np.float64 if key.startswith("y_") else np.float32)
                       for key, value in record["stats"].items()}
        model.state = torch.load(str(folder / WEIGHTS_FILE), map_location="cpu", weights_only=True)
        return model


def _make(settings: Mapping[str, object], device: str, seed: int, threads: int) -> TemporalEstimator:
    return TemporalEstimator(settings, device=device, seed=seed, threads=threads)


TEMPORAL_FAMILY = Family(
    "temporal", "temporal network over the yearly embeddings (torch), the model the study retained", "gpu-optional",
    (Setting("d", int, 128, low=8, high=1024, help="units of the yearly embedding and of the encoder"),
     Setting("heads", int, 4, low=1, high=16, help="attention heads (d must be a multiple)"),
     Setting("layers", int, 2, low=1, high=8, help="encoder layers"),
     Setting("ff", int, 256, low=8, high=4096, help="units of the feed-forward part of each encoder layer"),
     Setting("epochs", int, 30, low=1, high=1000, help="passes over the training rows"),
     Setting("batch", int, 8192, low=16, high=1_000_000, help="rows per step (fewer when an epoch would have "
                                                                 f"less than {MIN_STEPS} steps)"),
     Setting("learning_rate", float, 1e-3, low=1e-6, high=1.0, help="AdamW learning rate"),
     Setting("max_learning_rate", float, 2e-3, low=1e-6, high=1.0, help="peak of the OneCycle schedule"),
     Setting("weight_decay", float, 1e-4, low=0.0, high=1.0, help="AdamW weight decay"),
     Setting("class_weight", float, 0.2, low=0.0, high=10.0, help="weight of the cross-entropy of the classes"),
     Setting("low_weight", float, 8.0, low=1.0, high=100.0, help="weight of a closed and low cell"),
     Setting("low_cover", float, 0.5, low=0.0, high=1.0, help="cover from which a cell is closed"),
     Setting("low_height", float, 8.0, low=0.0, high=100.0, help="height (m) below which a cell is low")),
    "state dict and JSON (loaded with weights_only=True)", _make, TemporalEstimator.load,
    requires=(("torch", "nn"),), sequence=True,
    note="needs the yearly inputs (--inputs study, or a list with years); GPU when chosen",
)

__all__ = ["POSITIONS", "SHAPE_FILE", "TEMPORAL_FAMILY", "WEIGHTS_FILE", "TemporalEstimator", "build_network",
           "sequence_layout"]
