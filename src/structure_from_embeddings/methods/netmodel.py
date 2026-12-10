"""The ``net`` model kind: one network for cover, height, shrub layer and type.

The network of the spatial test (``experiments.spatial``) that sees one cell beat the
tree model in 23 to 24 of 25 unseen landscapes, and beat scikit-learn's small
network (``mlp``, one fit per target) on height, type and shrub layer. This
module makes it a model kind like ``ridge``, ``trees`` and ``mlp``:

- ``MultiTaskNet`` fits every continuous target and the structure type at
  once (mean squared error on standardised targets plus cross-entropy), with
  fixed settings and no tuning;
- ``NetRegressor`` and ``NetClassifier`` wrap it for one target, so that every
  test that fits one model per target accepts ``net``; ``fit_predict`` and
  ``fit_outputs`` (``methods/models.py``) fit the joint network instead.

The fitted weights are kept as NumPy arrays, so a saved model loads without a
GPU. Needs ``torch`` (``pip install structure-from-embeddings[nn]``); a GPU is used when there
is one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..base.errors import DataError
from ..base.optional import require

# a fit given callbacks looks for a cancel every CHECK_STEPS steps (well under the 5 s of SPEC_v1 5.9 on one
# CPU thread) and reports its progress PROGRESS_REPORTS times
CHECK_STEPS = 5
PROGRESS_REPORTS = 100


class FitStopped(Exception):  # noqa: N818 - it names what happened, as base.errors.Cancelled does
    """``MultiTaskNet.fit`` stopped because its ``cancelled`` callback returned True."""


def torch_module(feature: str = "the net model") -> Any:
    """The torch module, or a MissingDependencyError naming ``feature``."""
    return require("torch", extra="nn", feature=feature)


def device(torch: Any) -> Any:
    """The GPU when there is one, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _layers(torch: Any, n_in: int, n_out: int, width: int, dropout: float) -> Any:
    nn = torch.nn
    return nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                         nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, n_out))


class MultiTaskNet:
    """A three-layer network with one output per continuous target and per type."""

    fit_device: str | None = None  # "cpu" or "cuda" pins the device of a fit; None: the GPU when there is one

    def __init__(self, *, steps: int = 3000, batch: int = 16384, width: int = 128, dropout: float = 0.1,
                 seed: int = 1977) -> None:
        self.steps, self.batch, self.width, self.dropout, self.seed = steps, batch, width, dropout, seed
        self.n_targets = 0
        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self._state: dict[str, np.ndarray] = {}
        self._stats: tuple[np.ndarray, ...] = ()
        self._net: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_net"] = None  # rebuilt from the NumPy weights on first use
        return state

    def fit(self, x: np.ndarray, y: np.ndarray | None = None, types: np.ndarray | None = None, *,
            progress: Callable[[float], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> MultiTaskNet:
        """Fit on ``x`` (n, features), ``y`` (n, targets) and integer ``types`` (n,); either may be None.

        Every ``CHECK_STEPS`` steps the fit stops with ``FitStopped`` when
        ``cancelled`` returns True, and ``PROGRESS_REPORTS`` times it calls
        ``progress`` with the share of steps done; neither changes what is
        fitted.
        """
        torch = torch_module()
        x = np.asarray(x, np.float32)
        y = np.zeros((len(x), 0), np.float32) if y is None else np.asarray(y, np.float32).reshape(len(x), -1)
        if len(x) < 2 or not np.isfinite(x).all():
            raise DataError("the net model needs at least two cells with finite inputs")
        if types is None:
            index = np.zeros(len(x), np.int64)
            self.classes_ = np.array([], dtype=np.int64)
        else:
            self.classes_, index = np.unique(np.asarray(types), return_inverse=True)
        self.n_targets = y.shape[1]
        n_out = self.n_targets + len(self.classes_)
        if n_out == 0:
            raise DataError("the net model needs a target or types to fit")
        x_mean, x_std = x.mean(0), x.std(0) + 1e-6
        y_mean = np.nanmean(y, 0) if self.n_targets else np.zeros(0, np.float32)
        y_std = (np.nanstd(y, 0) + 1e-6) if self.n_targets else np.ones(0, np.float32)
        self._stats = (x_mean, x_std, y_mean, y_std)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        device = torch.device(self.fit_device or ("cuda" if torch.cuda.is_available() else "cpu"))
        xs = torch.from_numpy((x - x_mean) / x_std).to(device)
        z = (y - y_mean) / y_std
        ys = torch.from_numpy(np.nan_to_num(z)).to(device)
        known = torch.from_numpy(np.isfinite(z)).to(device)
        ss = torch.from_numpy(index.astype(np.int64)).to(device)
        net = _layers(torch, x.shape[1], n_out, self.width, self.dropout).to(device)
        optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=self.steps)
        batch = min(self.batch, len(x))
        report = max(1, self.steps // PROGRESS_REPORTS)
        net.train()
        for step in range(self.steps):
            if cancelled is not None and step % CHECK_STEPS == 0 and cancelled():
                raise FitStopped(f"stopped after {step} of {self.steps} steps")
            if progress is not None and step and step % report == 0:
                progress(step / self.steps)
            pick = torch.from_numpy(rng.integers(0, len(x), batch)).to(device)
            out = net(xs[pick])
            loss = torch.zeros((), device=device)
            if self.n_targets:
                mask = known[pick]
                loss = loss + (((out[:, : self.n_targets] - ys[pick]) ** 2) * mask).sum() / mask.sum().clamp(min=1)
            if len(self.classes_):
                loss = loss + torch.nn.functional.cross_entropy(out[:, self.n_targets:], ss[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        net.eval()
        self._state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        self._net = None
        return self

    def _module(self) -> Any:
        if not self._state:
            raise DataError("the net model is not fitted")
        if self._net is None:
            torch = torch_module()
            n_in = self._stats[0].shape[0]
            net = _layers(torch, n_in, self.n_targets + len(self.classes_), self.width, self.dropout)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in self._state.items()})
            self._net = net.eval()
        return self._net

    def _outputs(self, x: np.ndarray) -> np.ndarray:
        torch = torch_module()
        x_mean, x_std, _, _ = self._stats
        z = ((np.asarray(x, np.float32) - x_mean) / x_std).astype(np.float32)
        net = self._module()
        with torch.no_grad():
            return np.concatenate([net(torch.from_numpy(z[i:i + 65536])).numpy() for i in range(0, len(z), 65536)]
                                  or [np.zeros((0, self.n_targets + len(self.classes_)), np.float32)])

    def predict_targets(self, x: np.ndarray) -> np.ndarray:
        """Continuous targets as (n, targets), in the units of the training targets."""
        _, _, y_mean, y_std = self._stats
        return np.asarray(self._outputs(x)[:, : self.n_targets].astype(np.float64) * y_std + y_mean)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Type probabilities as (n, classes), columns in the order of ``classes_``."""
        logits = self._outputs(x)[:, self.n_targets:].astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return np.asarray(p / p.sum(axis=1, keepdims=True))

    def predict_types(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.classes_[self.predict_proba(x).argmax(axis=1)])


class NetOutput:
    """One output of a fitted joint network, with the ``predict`` of a single model."""

    def __init__(self, net: MultiTaskNet, target: int | None) -> None:
        self.net, self.target = net, target  # target None means the structure type

    @property
    def classes_(self) -> np.ndarray:
        return self.net.classes_

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.target is None:
            return self.net.predict_types(x)
        return self.net.predict_targets(x)[:, self.target]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.net.predict_proba(x)


class NetRegressor(NetOutput):
    """The network for one continuous target, for tests that fit a model per target."""

    def __init__(self) -> None:
        super().__init__(MultiTaskNet(), 0)

    def fit(self, x: np.ndarray, y: np.ndarray) -> NetRegressor:
        self.net.fit(x, np.asarray(y, float)[:, None], None)
        return self


class NetClassifier(NetOutput):
    """The network for the structure type alone."""

    def __init__(self) -> None:
        super().__init__(MultiTaskNet(), None)

    def fit(self, x: np.ndarray, types: np.ndarray) -> NetClassifier:
        self.net.fit(x, None, types)
        return self


def fit_joint(x: np.ndarray, frame: Any, targets: Sequence[str], types: str | None) -> dict[str, NetOutput]:
    """One network for ``targets`` (columns of ``frame``) and, unless None, the type column."""
    net = MultiTaskNet().fit(x, frame[list(targets)].to_numpy(float) if targets else None,
                             frame[types].to_numpy() if types else None)
    outputs = {target: NetOutput(net, i) for i, target in enumerate(targets)}
    if types:
        outputs[types] = NetOutput(net, None)
    return outputs


__all__ = [
    "CHECK_STEPS",
    "PROGRESS_REPORTS",
    "FitStopped",
    "MultiTaskNet",
    "NetClassifier",
    "NetOutput",
    "NetRegressor",
    "device",
    "fit_joint",
    "torch_module",
]
