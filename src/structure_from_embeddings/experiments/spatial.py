"""A convolutional network on the embedding grid: is the per-cell model leaving skill behind?

A network on the 40 m embedding grid of a landscape, which sees a
neighbourhood of 15 x 15 cells (600 m), against the same network with 1 x 1
convolutions, which sees one cell, and both against the tree model of the
main tests. Leave-one-landscape-out. The encoders stay frozen: only these
heads are trained. Needs ``torch`` (``pip install
structure-from-embeddings[nn]``); a GPU is used when there is one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..data.embeddings import embedding_columns
from ..data.landscapes import Landscape
from ..data.loading import load_landscapes
from ..data.subsample import cap_per_landscape
from ..data.targets import CONTINUOUS_TARGETS, COVER_GROUPS
from ..methods.models import make_classifier, make_regressor
from ..methods.netmodel import device as torch_device
from ..methods.netmodel import torch_module
from ..methods.results import RESULT_COLUMNS
from ..methods.stats import regression_scores

if TYPE_CHECKING:
    from ..base.runs import Run


def landscape_grids(data: pd.DataFrame, features: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    """Each landscape's cells as dense arrays on its 40 m grid (missing cells masked)."""
    grids = {}
    for name, part in data.groupby("landscape", sort=False):
        rows = part["row"].to_numpy() - part["row"].min()
        cols = part["col"].to_numpy() - part["col"].min()
        shape = (rows.max() + 1, cols.max() + 1)
        x = np.zeros((len(features), *shape), np.float32)
        x[:, rows, cols] = part[list(features)].to_numpy(np.float32).T
        y = np.zeros((len(CONTINUOUS_TARGETS), *shape), np.float32)
        y[:, rows, cols] = part[list(CONTINUOUS_TARGETS)].to_numpy(np.float32).T
        s = np.full(shape, -1, np.int64)
        s[rows, cols] = part["stype"].to_numpy()
        mask = np.zeros(shape, bool)
        mask[rows, cols] = True
        grids[str(name)] = {"x": x, "y": y, "s": s, "mask": mask, "rows": rows, "cols": cols,
                            "index": part.index.to_numpy()}
    if not grids:
        raise DataError("no landscape to grid")
    return grids


def _conv_net(torch: Any, channels: int, n_types: int, spatial: bool, width: int = 128) -> Any:
    nn = torch.nn
    if spatial:
        layers = [nn.Conv2d(channels + 1, width, 3, padding=1), nn.GELU(),
                  nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.GELU(),
                  nn.Conv2d(width, width, 3, padding=4, dilation=4), nn.GELU()]
    else:
        layers = [nn.Conv2d(channels + 1, width, 1), nn.GELU(),
                  nn.Conv2d(width, width, 1), nn.GELU(),
                  nn.Conv2d(width, width, 1), nn.GELU()]
    return nn.Sequential(*layers, nn.Dropout2d(0.1), nn.Conv2d(width, len(CONTINUOUS_TARGETS) + n_types, 1))


def _fit_grid_net(train: list[dict[str, np.ndarray]], n_types: int, spatial: bool, *, steps: int,
                  crop: int, batch: int, seed: int) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    torch = torch_module("the neural heads")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch_device(torch)
    cells = np.concatenate([g["x"][:, g["mask"]] for g in train], axis=1)
    x_mean, x_std = cells.mean(1), cells.std(1) + 1e-6
    targets = np.concatenate([g["y"][:, g["mask"]] for g in train], axis=1)
    y_mean, y_std = targets.mean(1), targets.std(1) + 1e-6
    net = _conv_net(torch, len(x_mean), n_types, spatial).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps)
    sizes = np.array([g["mask"].sum() for g in train], float)
    prepared = [_prepare(g, x_mean, x_std, y_mean, y_std) for g in train]
    net.train()
    for _ in range(steps):
        xs, ys, ss = [], [], []
        for i in rng.choice(len(train), batch, p=sizes / sizes.sum()):
            x, y, s = prepared[i]
            h, w = s.shape
            r = rng.integers(0, max(1, h - crop + 1))
            c = rng.integers(0, max(1, w - crop + 1))
            x, y, s = (_pad(a[..., r:r + crop, c:c + crop], crop) for a in (x, y, s))
            if rng.random() < 0.5:
                x, y, s = x[..., ::-1], y[..., ::-1], s[..., ::-1]
            if rng.random() < 0.5:
                x, y, s = x[..., ::-1, :], y[..., ::-1, :], s[..., ::-1, :]
            xs.append(x.copy())
            ys.append(y.copy())
            ss.append(s.copy())
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        s = torch.from_numpy(np.stack(ss)).to(device)
        out = net(x)
        valid = (s >= 0).unsqueeze(1)
        mse = (((out[:, : len(CONTINUOUS_TARGETS)] - y) ** 2) * valid).sum() / (valid.sum() * len(CONTINUOUS_TARGETS) + 1)
        ce = torch.nn.functional.cross_entropy(out[:, len(CONTINUOUS_TARGETS):], s, ignore_index=-1)
        loss = mse + ce
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    net.eval()
    return net, x_mean, x_std, y_mean, y_std


def _prepare(g: dict[str, np.ndarray], x_mean: np.ndarray, x_std: np.ndarray, y_mean: np.ndarray,
             y_std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = (g["x"] - x_mean[:, None, None]) / x_std[:, None, None]
    x = np.where(g["mask"][None], x, 0.0).astype(np.float32)
    x = np.concatenate([x, g["mask"][None].astype(np.float32)])
    y = ((g["y"] - y_mean[:, None, None]) / y_std[:, None, None]).astype(np.float32)
    s = np.where(g["mask"], g["s"], -1)
    return x, y, s


def _pad(a: np.ndarray, size: int) -> np.ndarray:
    h, w = a.shape[-2:]
    if h >= size and w >= size:
        return a
    widths = [(0, 0)] * (a.ndim - 2) + [(0, size - h), (0, size - w)]
    return np.pad(a, widths, constant_values=-1 if a.dtype == np.int64 else 0)


def _predict_grid(net: Any, g: dict[str, np.ndarray], stats: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    torch = torch_module("the neural heads")
    x, _, _ = _prepare(g, *stats)
    with torch.no_grad():
        out = net(torch.from_numpy(x[None]).to(torch_device(torch)))[0].cpu().numpy()
    x_mean, x_std, y_mean, y_std = stats
    regression = out[: len(CONTINUOUS_TARGETS)] * y_std[:, None, None] + y_mean[:, None, None]
    types = out[len(CONTINUOUS_TARGETS):].argmax(0)
    rows, cols = g["rows"], g["cols"]
    return regression[:, rows, cols].T, types[rows, cols]


def _rows(name: str, label: str, model: str, k: int, truth: pd.DataFrame, regression: np.ndarray,
          types: np.ndarray) -> list[dict[str, Any]]:
    base = {"experiment": "spatial", "test": name, "predictors": label, "model": model, "k": k,
            "low": np.nan, "high": np.nan}
    rows = []
    for i, target in enumerate(CONTINUOUS_TARGETS):
        scores = regression_scores(truth[target].to_numpy(), regression[:, i])
        rows += [{**base, "target": target, "metric": m, "value": v} for m, v in scores.items()
                 if m in ("rmse", "bias", "r2")]
    rows.append({**base, "target": "stype", "metric": "exact",
                 "value": float((types == truth["stype"].to_numpy()).mean())})
    groups = np.digitize(regression[:, 0], list(COVER_GROUPS)) == np.digitize(truth["cover"], list(COVER_GROUPS))
    rows.append({**base, "target": "cover groups", "metric": "exact", "value": float(groups.mean())})
    return rows


def spatial_test(
    data: pd.DataFrame,
    *,
    n_types: int = 6,
    steps: int = 1500,
    crop: int = 48,
    batch: int = 16,
    max_train_cells: int = 6000,
    seed: int = 1977,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Leave-one-landscape-out: CNN, per-cell network and trees on the same cells."""
    features = embedding_columns(data)
    grids = landscape_grids(data, features)
    names = list(grids)
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        started = time.time()
        train = [grids[n] for n in names if n != name]
        truth = data.loc[grids[name]["index"]]
        k = len(train)
        for label, spatial in (("cnn 15x15 cells", True), ("per-cell network", False)):
            net, *stats = _fit_grid_net(train, n_types, spatial, steps=steps, crop=crop, batch=batch, seed=seed)
            regression, types = _predict_grid(net, grids[name], tuple(stats))
            rows += _rows(name, label, "neural", k, truth, regression, types)
        part = data[data["landscape"] != name]
        part = cap_per_landscape(part, max_train_cells, seed=seed)
        x_train, x_test = part[features].to_numpy(), truth[features].to_numpy()
        regression = np.column_stack([
            make_regressor("trees").fit(x_train, part[t].to_numpy()).predict(x_test) for t in CONTINUOUS_TARGETS
        ])
        types = make_classifier("trees").fit(x_train, part["stype"].to_numpy()).predict(x_test)
        rows += _rows(name, "embeddings", "trees", k, truth, regression, types)
        if log:
            log(f"spatial: {name} done ({i + 1} of {len(names)}, {time.time() - started:.0f} s)")
    return pd.DataFrame(rows)[list(RESULT_COLUMNS)]


def run_spatial(
    landscapes: list[Landscape],
    data_root: str | Path,
    run: Run,
    *,
    steps: int,
    log: Callable[[str], None],
) -> pd.DataFrame:
    """``sfe evaluate spatial``: the spatial test on ``landscapes``, written to ``results.csv`` of ``run``."""
    data = load_landscapes(landscapes, data_root)
    log(f"{len(landscapes)} landscape(s), {len(data)} cells")
    results = spatial_test(data, steps=steps, log=log)
    results.to_csv(run.path("results.csv"), index=False)
    return results


__all__ = ["landscape_grids", "run_spatial", "spatial_test"]
