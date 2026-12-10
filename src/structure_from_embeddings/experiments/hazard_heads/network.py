"""The network head: a multilayer perceptron with three outputs, cover, height / 10 and closed-and-low (logit).

Per fold (or once, for a confirmation): torch seed ``2027 + fold + 1000 x
seed``; the predictors standardised with the mean and spread of the training
cells, computed in pieces of 500 000 rows in float64 (missing values left
out of both and set to 0 after); a wide base (``half``) kept standardised in
16-bit floats and clipped to +-30, else in float32 (on the GPU when it
takes less than 6 GB). Network: 1024-1024-512 with GELU, dropout 0.1 after
the first two layers. Loss: weight x (Huber(0.5) of cover + Huber(0.5) of
height / 10, or the pinball loss of ``pinball``) + ``bce`` (0.2) x the
binary cross-entropy of closed and low. AdamW (learning rate 1e-3, weight
decay 1e-4), OneCycle to 2e-3 over every step, batches of 8192, 30 epochs.

A confirmation (``holdout``) fits one model and scores the last reserve
landscapes of the fixed order; a transfer (``transfer``) fits one model on
every cell of the base and scores every cell of another base, refused when
the training holds a landscape of that base unless the run is diagnostic
(``check_transfer``). Cells are scored in pieces of 200 000 rows.

torch is optional (the ``nn`` extra): without it a network variant stops
with a message naming the extra, and the tree variants still run.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import ConfigError
from ...base.files import write_text_atomic
from ...base.optional import require
from .base import FOLDS, SEED, HeadBase, first_reserve, holdout_landscapes, read_rows, write_frame
from .variants import hat_name

PIECE = 500_000  # rows standardised at a time: whole-matrix temporaries doubled and tripled the memory
BATCH = 8192
SCORE_PIECE = 200_000  # rows scored at a time: the scored cells can be millions of rows
GPU_LIMIT = 6 * 2**30  # bytes of float32 predictors kept on the GPU; larger: batches are moved one by one
BCE_WEIGHT = 0.2
EPOCHS = 30


def load_torch() -> Any:
    """The torch module; MissingDependencyError naming the ``nn`` extra when it is not installed."""
    return require("torch", extra="nn", feature="the network variants of the hazard heads")


def check_transfer(base: HeadBase, used: np.ndarray, other: HeadBase, spec: Mapping[str, Any]) -> None:
    """Refuse a transfer whose training holds a landscape of the base it is scored on, unless it is diagnostic.

    A base built from the transfer regions (Canary Islands, Spain, Navarra)
    must never give training rows to a run whose transfer is reported: the
    Navarra pilot base ``bn_`` is diagnostic only.
    """
    shared = sorted(set(base.meta.loc[used, "landscape"]) & set(other.meta["landscape"]))
    if shared and not spec.get("diagnostic"):
        raise ConfigError(f"the training base {base.prefix} holds {len(shared)} landscapes of the transfer base "
                          f"{other.prefix} ({', '.join(shared[:5])}): mark the run diagnostic: true, or train elsewhere")


def training_rows(base: HeadBase, spec: Mapping[str, Any], log: Callable[[str], None]) -> tuple[np.ndarray, list[int], pd.DataFrame | None]:
    """The cells a variant may train on, its folds, and for a confirmation the table of the cells it scores."""
    used = np.ones(len(base.meta), dtype=bool)
    if spec.get("reserve"):  # only the first reserve landscapes of the fixed order (nested subsets, as the base)
        chosen = first_reserve(base.reserve_pool(), int(spec["reserve"]))
        used = base.panel | base.meta["landscape"].isin(chosen).to_numpy()
        log(f"{len(chosen)} reserve landscapes, {int(used.sum())} cells")
    if not spec.get("holdout"):
        return used, list(range(FOLDS)), None
    # confirmation: one model, scored on reserve landscapes kept out of every training and never used to
    # choose anything (the last of the fixed order); no panel fold is left out
    kept_out = holdout_landscapes(base.reserve_pool(), int(spec["holdout"]))
    confirm = base.meta["landscape"].isin(kept_out).to_numpy()
    hat = pd.DataFrame(index=np.flatnonzero(confirm & base.meta["type"].notna().to_numpy() & base.finite))
    log(f"confirmation on {len(kept_out)} reserve landscapes, {len(hat)} forest cells")
    return used & ~confirm, [-2], hat


def pieces(torch: Any, read: Callable[[np.ndarray], np.ndarray], rows: np.ndarray, x: Any) -> Iterator[Any]:
    """The predictors of ``rows`` in pieces of ``PIECE`` rows: read from the base (``x`` None) or sliced from ``x``."""
    if x is None:
        for i in range(0, len(rows), PIECE):
            yield torch.from_numpy(read(rows[i: i + PIECE]))
    else:
        for i in range(0, len(x), PIECE):
            yield x[i: i + PIECE]


def standardise(torch: Any, read: Callable[[np.ndarray], np.ndarray], rows: np.ndarray, half: bool) -> tuple[Any, Any, Any]:
    """The predictors of ``rows`` standardised, with the mean and the spread used.

    Mean and spread in float64 over the finite values, in pieces; missing
    values become 0 after. ``half``: the matrix is filled piece by piece as
    16-bit floats clipped to +-30 and is never whole in 32 bits; else it is
    read whole as float32 and standardised in place, in pieces.
    """
    x: Any = None
    if half:  # wide matrices: kept standardised as 16-bit floats, never whole as 32-bit
        width = read(rows[:1]).shape[1]
    else:
        x = torch.from_numpy(read(rows))
        width = x.shape[1]
    total, square, count = (torch.zeros(1, width, dtype=torch.float64) for _ in range(3))
    for piece in pieces(torch, read, rows, x):
        piece = piece.double()
        ok = torch.isfinite(piece)
        piece = torch.where(ok, piece, 0.0)
        total += piece.sum(0, keepdim=True)
        square += (piece * piece).sum(0, keepdim=True)
        count += ok.sum(0, keepdim=True)
    count = count.clamp_min(1)
    mean = (total / count).float()
    std = torch.sqrt((square / count - (total / count) ** 2).clamp_min(0)).float().clamp_min(1e-6)
    if half:
        x = torch.empty((len(rows), width), dtype=torch.float16)
        for j, piece in enumerate(pieces(torch, read, rows, None)):
            x[j * PIECE: j * PIECE + len(piece)] = torch.nan_to_num((piece - mean) / std, nan=0.0).clamp(-30, 30).half()
    else:
        for i in range(0, len(x), PIECE):
            x[i: i + PIECE] = torch.nan_to_num((x[i: i + PIECE] - mean) / std, nan=0.0)
    return x, mean, std


def fit_network(work: Path, name: str, spec: Mapping[str, Any], log: Callable[[str], None] = print, *,
                late: Iterable[str] = ()) -> Path:
    """Fit a network variant; write ``hat_<name>.parquet`` and ``.json``, or ``confirm_<name>.parquet``.
    ``late``: the late reserve landscapes (trained on, never in the fixed order)."""
    torch = load_torch()
    nn = torch.nn
    base = HeadBase(work, spec.get("base", "b_"), late=late)
    parts = base.columns(spec.get("x", ("emb",)))

    def read(rows: np.ndarray) -> np.ndarray:
        return read_rows(parts, rows, np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight = base.weights(spec.get("weight", 8))
    quantile, low_weight = spec.get("pinball"), spec.get("bce", BCE_WEIGHT)  # losses aimed at the height cut
    used, folds, confirm_hat = training_rows(base, spec, lambda text: log(f"{name}: {text}"))
    hat = confirm_hat if confirm_hat is not None else pd.DataFrame(index=np.arange(base.n_panel))
    score_read = read
    if spec.get("transfer"):  # one model on every cell of the base, scored on the cells of another base
        other = HeadBase(work, spec["transfer"], base.folders)
        check_transfer(base, used, other, spec)
        other_parts = other.columns(spec.get("x", ("emb",)))

        def score_read(rows: np.ndarray) -> np.ndarray:
            return read_rows(other_parts, rows, np.float32)

        folds = [-2]
        hat = pd.DataFrame(index=np.arange(len(other.meta)))
        log(f"{name}: transfer to {len(hat)} cells of {other.meta['landscape'].nunique()} landscapes")
    one_model = bool(spec.get("holdout") or spec.get("transfer"))
    t0 = time.time()
    for k in folds:
        torch.manual_seed(SEED + k + 1000 * spec.get("seed", 0))
        rows = np.flatnonzero((base.fold != k) & base.finite & used)
        half = bool(spec.get("half"))
        x, mean, std = standardise(torch, read, rows, half)
        y =torch.from_numpy(np.column_stack([base.cover[rows], base.height[rows] / 10.0,
                                              base.closed_low[rows]]).astype(np.float32))
        w = torch.from_numpy(weight[rows].astype(np.float32))
        on_gpu = device == "cuda" and not half and x.numel() * 4 < GPU_LIMIT
        if on_gpu:
            x, y, w = x.to(device), y.to(device), w.to(device)
        net = nn.Sequential(nn.Linear(x.shape[1], 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 1024), nn.GELU(),
                            nn.Dropout(0.1), nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 3)).to(device)
        epochs, batch = spec.get("epochs", EPOCHS), BATCH
        steps = epochs * (len(rows) // batch)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        huber, bce = nn.HuberLoss(reduction="none", delta=0.5), nn.BCEWithLogitsLoss(reduction="none")
        for _epoch in range(epochs):
            net.train()
            order = torch.randperm(len(rows), device=x.device)
            for a in range(0, len(rows) - batch + 1, batch):
                idx = order[a: a + batch]
                xb, yb, wb = x[idx].to(device).float(), y[idx].to(device), w[idx].to(device)
                o = net(xb)
                if quantile:  # height as a quantile below the median: errors above count more than errors below
                    err = yb[:, 1] - o[:, 1]
                    tall = torch.maximum(quantile * err, (quantile - 1.0) * err)
                else:
                    tall = huber(o[:, 1], yb[:, 1])
                loss = (wb * (huber(o[:, 0], yb[:, 0]) + tall)).mean() + low_weight * bce(o[:, 2], yb[:, 2]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                plan.step()
        net.eval()
        held = hat.index.to_numpy() if one_model else np.flatnonzero(base.forest & (base.fold == k))
        with torch.no_grad():  # in pieces: the scored cells can be millions of rows
            scored = []
            for a in range(0, len(held), SCORE_PIECE):
                xh = torch.nan_to_num((torch.from_numpy(score_read(held[a: a + SCORE_PIECE])) - mean) / std,
                                      nan=0.0).to(device)
                scored.append(torch.cat([net(xh[b: b + 65536]) for b in range(0, len(xh), 65536)]).cpu())
            o = torch.cat(scored).numpy()
        hat.loc[held, "cover_hat"], hat.loc[held, "height_hat"] = o[:, 0], o[:, 1] * 10.0
        hat.loc[held, "p_closed_low"] = 1.0 / (1.0 + np.exp(-o[:, 2]))
        del x, y, w, net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"{name} fold {k}: {(time.time() - t0) / 60:.1f} min on {device}")
    if one_model:
        path = work / hat_name(name, spec)
        write_frame(hat, path)
        log(f"{name} done")
        return path
    path = work / f"hat_{name}.parquet"
    write_text_atomic(work / f"hat_{name}.json", json.dumps({"minutes": round((time.time() - t0) / 60, 1),
                                                         "device": device, "spec": dict(spec)}))
    write_frame(hat, path)  # last: its file marks the variant done
    log(f"{name} done")
    return path


__all__ = ["BATCH", "BCE_WEIGHT", "EPOCHS", "GPU_LIMIT", "PIECE", "SCORE_PIECE", "check_transfer", "fit_network", "load_torch", "pieces", "standardise",
           "training_rows"]
