"""The temporal head of #103: a small transformer over the yearly embeddings up to the survey year.

The yearly 10 m embeddings of each landscape are reduced to the 40 m cells of
a base (the means of ``prepare_extra.prepare_traj``) and kept as one
192-vector per year and cell. The head reads, for every cell, the years up
to and including the flight year only, ordered relative to the flight year
(position p holds the year flight - p), and joins what the encoder makes of
them with the context block of the network head. Years after the flight
year never reach the head: they are marked unusable when the sequence is
prepared, and the reader takes only the years at or before the flight year
of the cell.

Files (``prepare_seq``, into the work folder or a store folder):

- ``<prefix>seq.npy``: float16 (cells, 9, 192), the yearly vectors 2017 to
  2025 in calendar order, NaN where missing (never filled in);
- ``<prefix>seqmask.npy``: bool (cells, 9), the year is usable: present, every
  value finite, not after the flight year;
- ``<prefix>seqflight.npy``: int8 (cells,), the index of the flight year (0 for
  2017 to 8 for 2025), -1 when it is not known.

The fit (``fit_temporal``): per fold the seed 2027 + fold + 1000 x seed;
standardisation from the training rows in one streamed pass (the context per
column, the yearly vectors per dimension over the usable years); training in
shuffled buffers of whole chunks of rows (sequential reads), batches of
8192, the losses and OneCycle settings of the network head; scoring in
pieces of 200 000 rows. torch is optional (the ``nn`` extra).

A confirmation (``holdout``) fits one model, as the network head does
(``network.training_rows``): the last reserve landscapes of the fixed order
(random reserve only) are kept out of the training and scored, and the
predictions go to ``confirm_<name>.parquet``.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import DataError, ResourceError
from ...base.files import write_text_atomic
from .base import SEED, HeadBase, Reader, write_frame
from .network import load_torch, training_rows
from .prepare_extra import YEARS as YEAR_RANGE
from .roots import HeadRoots, base_file
from .variants import hat_name

YEARS = list(YEAR_RANGE)  # 2017 .. 2025
NY, D = len(YEARS), 192
CONTEXT = ("emb", "type", "ctx", "fire", "terrain")
SCORE_PIECE = 200_000
FLOOR_GB = 50.0  # nothing more is written to the store's disk below this free space (GiB), by default
Log = Callable[[str], None]


# ---------------------------------------------------------------- preparation

def flight_of(folder: Path) -> tuple[int | None, list[int], list[int]]:
    """The flight year of a landscape (the one year the yearly run wrote neither a grid nor a missing file, as
    ``prepare_traj`` reads it), the years with a grid and the years marked missing."""
    have = [y for y in YEARS if (folder / f"embeddings_10m_{y}.npz").exists()]
    gone = [y for y in YEARS if (folder / f"missing_{y}.txt").exists()]
    flight = [y for y in YEARS if y not in have and y not in gone]
    return (flight[0] if len(flight) == 1 else None), have, gone


def landscape_sequence(flight_values: np.ndarray, read_year: Callable[[int], np.ndarray], flight: int | None,
                       have: Sequence[int]) -> tuple[np.ndarray, np.ndarray, int]:
    """The yearly vectors of the cells of one landscape in calendar order, their usable mask and the flight index.

    ``flight_values``: (n, 192) embeddings of the flight year (those of the
    base); ``read_year(y)``: (n, 192) for a year with a grid. A missing year
    stays NaN; a year after the flight year is kept but never usable.
    """
    n = len(flight_values)
    seq = np.full((n, NY, D), np.nan, dtype=np.float32)
    if flight is None:  # no flight year: nothing is usable, the head sees the context only
        return seq, np.zeros((n, NY), dtype=bool), -1
    for j, y in enumerate(YEARS):
        if y == flight:
            seq[:, j] = flight_values
        elif y in have:
            seq[:, j] = read_year(y)
    f = YEARS.index(flight)
    mask = np.asarray(np.isfinite(seq).all(axis=2), dtype=bool)
    mask[:, f + 1:] = False  # after the survey: never usable
    return seq, mask, f


def _free_gib(folder: Path) -> float:
    return shutil.disk_usage(folder).free / 2**30


def _starts(names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.flatnonzero(np.r_[True, names[1:] != names[:-1]])
    return starts, np.r_[starts[1:], len(names)]


def prepare_seq(work: Path, roots: HeadRoots, prefix: str = "b_", store_folder: Path | None = None, workers: int = 3,
                floor_gb: float = FLOOR_GB, log: Log = print) -> Path:
    """``<prefix>seq.npy``, ``seqmask.npy`` and ``seqflight.npy``, one landscape at a time into memory maps.

    Nothing is overwritten; a run that stopped resumes after the last
    landscape it recorded (``<prefix>seq.progress``). The store's disk keeps
    ``floor_gb`` free; the decoding threads wait for their memory.
    """
    from ...data.embedding_product import kept_embedding_table
    from .work import default_free, wait_for_memory

    roots.require_yearly()
    store = Path(store_folder) if store_folder is not None else work
    store.mkdir(parents=True, exist_ok=True)
    final = [store / f"{prefix}{k}.npy" for k in ("seq", "seqmask", "seqflight")]
    if any(p.exists() for p in final):
        raise DataError(f"{final[0]} (or its mask) exists: nothing is overwritten")
    meta = pd.read_parquet(base_file(work, f"{prefix}meta.parquet"), columns=["landscape", "row", "col"])
    emb = np.load(base_file(work, f"{prefix}emb.npy"), mmap_mode="r")
    n = len(meta)
    tmp = [store / f"{prefix}{k}.tmp.npy" for k in ("seq", "seqmask", "seqflight")]
    progress = store / f"{prefix}seq.progress"
    done = int(progress.read_text(encoding="utf-8")) if (progress.exists() and all(p.exists() for p in tmp)) else 0
    if done:
        seq, mask, flight = (np.load(p, mmap_mode="r+") for p in tmp)
        log(f"resuming after {done} landscapes")
    else:
        size_gb = n * NY * D * 2 / 2**30
        if _free_gib(store) - size_gb < floor_gb:
            raise ResourceError(f"{store} has {_free_gib(store):.0f} GB free; {size_gb:.0f} GB more would leave "
                                f"less than {floor_gb:g} (--disk-floor)")
        seq = np.lib.format.open_memmap(tmp[0], mode="w+", dtype=np.float16, shape=(n, NY, D))
        mask = np.lib.format.open_memmap(tmp[1], mode="w+", dtype=bool, shape=(n, NY))
        flight = np.lib.format.open_memmap(tmp[2], mode="w+", dtype=np.int8, shape=(n,))
    wait_for_memory(1.5 * workers + 2, free=default_free, sleep=time.sleep, stop=lambda: False, log=log,
                    label=f"{prefix}seq")  # about 1.3 GB per decoding thread, and some to spare
    names = meta["landscape"].to_numpy()
    starts, ends = _starts(names)
    pool = ThreadPoolExecutor(workers)
    t0, unknown, usable = time.time(), [], np.zeros(NY)
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        if i < done:
            continue
        if _free_gib(store) < floor_gb:
            raise ResourceError(f"{store} below {floor_gb:g} GB free: stopped after {i} landscapes (resume later)")
        name = str(names[a])
        rows, cols = meta["row"].to_numpy()[a:b], meta["col"].to_numpy()[a:b]
        folder = roots.yearly_folder(name)
        year, have, _gone = flight_of(folder)
        if year is None:
            unknown.append(name)

        def one_year(y: int, folder: Path = folder, rows: np.ndarray = rows, cols: np.ndarray = cols) -> np.ndarray:
            found: np.ndarray = kept_embedding_table(folder / f"embeddings_10m_{y}.npz", rows, cols, 40.0).to_numpy(
                np.float32)
            return found

        # the years of a landscape decoded in a few threads (inflating the files releases the interpreter lock)
        read = dict(zip(have, pool.map(one_year, have), strict=True)) if year is not None else {}
        s, m, f = landscape_sequence(np.asarray(emb[a:b], dtype=np.float32), read.__getitem__, year, have)
        seq[a:b] = s.astype(np.float16)
        mask[a:b] = m
        flight[a:b] = f
        usable += m.sum(axis=0)
        if i % 10 == 0 or i == len(starts) - 1:
            seq.flush(), mask.flush(), flight.flush()
            write_text_atomic(progress, str(i + 1))
            log(f"{i + 1} of {len(starts)} landscapes, {name}: flight {year}, {len(have)} other years, "
                f"{(time.time() - t0) / 60:.1f} min")
    pool.shutdown()
    for arr in (seq, mask, flight):
        arr.flush()
    del seq, mask, flight, arr  # every reference: Windows refuses to rename an open map
    for old, new in zip(tmp, final, strict=True):
        old.replace(new)
    progress.unlink(missing_ok=True)
    log(f"sequences prepared: {n} cells; flight year unknown in {len(unknown)} landscapes ({' '.join(unknown)}); "
        f"usable cells per year {dict(zip(YEARS, usable.astype(int).tolist(), strict=True))}")
    return final[0]


# ---------------------------------------------------------------- the head

def relative(seq: np.ndarray, mask: np.ndarray, flight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The years ordered relative to the flight year: position p holds the year flight - p, p = 0..8.

    Only the years at or before the flight year are read; positions before
    2017 are empty (zeros, not usable). ``seq`` (n, 9, d) in calendar order,
    ``mask`` (n, 9), ``flight`` (n,) -> x (n, 9, d), valid (n, 9).
    """
    flight = np.asarray(flight, dtype=int)
    idx = flight[:, None] - np.arange(NY)[None, :]  # calendar index of each position
    inside = (idx >= 0) & (flight[:, None] >= 0)
    take = np.clip(idx, 0, NY - 1)
    x = np.take_along_axis(np.asarray(seq), take[:, :, None], axis=1)
    valid = np.take_along_axis(np.asarray(mask, dtype=bool), take, axis=1) & inside
    x[~inside] = 0  # in place: x is a new array
    return x, valid


def make_net(n_ctx: int, spec: Mapping[str, Any]) -> Any:
    """The temporal network: per-year linear embedding 192 -> d plus a learned embedding of the offset to the
    flight year, a transformer encoder over the usable years (key-padding mask), masked mean pooling, then the
    trunk of the network head on [context, pooled history]."""
    torch = load_torch()
    nn = torch.nn
    d, heads, layers, ff = spec.get("d", 128), spec.get("heads", 4), spec.get("layers", 2), spec.get("ff", 256)

    class TemporalNet(nn.Module):  # type: ignore[name-defined,misc]
        def __init__(self) -> None:
            super().__init__()
            self.year = nn.Linear(D, d)
            self.offset = nn.Embedding(NY, d)  # position p = offset -p (0, -1, ..., -8)
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1, activation="gelu", batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.trunk = nn.Sequential(nn.Linear(n_ctx + d, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 1024),
                                       nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 3))

        def forward(self, seq: Any, valid: Any, ctx: Any) -> Any:
            seq = torch.where(valid[..., None], seq, torch.zeros((), dtype=seq.dtype, device=seq.device))  # never NaN
            h = self.year(seq) + self.offset.weight[None]
            none = ~valid.any(dim=1)
            pad = ~valid & ~none[:, None]  # a cell without usable years attends to empty tokens; its pooled vector is 0
            h = self.norm(self.encoder(h, src_key_padding_mask=pad))
            w = valid.to(h.dtype)[..., None]
            pooled = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
            return self.trunk(torch.cat([ctx, pooled], dim=1))

    return TemporalNet()


class SequenceReader:
    """Rows of a base as the head takes them: context (float32), years relative to the flight (float16), usable
    mask, targets and weights; read from the memory maps, never whole."""

    def __init__(self, parts: Sequence[Reader], seq: Any, mask: np.ndarray, flight: np.ndarray, target: np.ndarray,
                 weight: np.ndarray) -> None:
        self.parts, self.seq, self.mask, self.flight = parts, seq, mask, flight
        self.target, self.weight = target, weight

    def __call__(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        rows = np.sort(rows)
        x, valid = relative(self.seq[rows], self.mask[rows], self.flight[rows])
        return {"rows": rows, "ctx": np.hstack([p(rows) for p in self.parts]).astype(np.float32), "seq": x,
                "valid": valid, "y": self.target[rows], "w": self.weight[rows]}


def prefetch(iterator: Iterator[Any], depth: int = 1) -> Iterator[Any]:
    """Run an iterator in a thread, ``depth`` items ahead (disk reading beside the GPU work); its errors are raised
    in the consumer."""
    items: queue.Queue[Any] = queue.Queue(maxsize=depth)
    end = object()

    def run() -> None:
        try:
            for item in iterator:
                items.put(item)
        except BaseException as exc:  # noqa: BLE001 - given to the consumer
            items.put(exc)
        items.put(end)

    threading.Thread(target=run, daemon=True).start()
    while (item := items.get()) is not end:
        if isinstance(item, BaseException):
            raise item
        yield item


def buffers(read: SequenceReader, rows: np.ndarray, rng: np.random.Generator, chunk: int,
            per_buffer: int) -> Iterator[dict[str, np.ndarray]]:
    """Shuffled training buffers: the rows in chunks of consecutive rows (sequential reads), the chunks in a random
    order, ``per_buffer`` chunks read together and shuffled inside the buffer."""
    groups = [rows[i: i + chunk] for i in range(0, len(rows), chunk)]
    order = rng.permutation(len(groups))
    for s in range(0, len(order), per_buffer):
        part = read(np.concatenate([groups[j] for j in order[s: s + per_buffer]]))
        perm = rng.permutation(len(part["rows"]))
        yield {k: v[perm] for k, v in part.items()}


def fit_temporal(work: Path, name: str, spec: Mapping[str, Any], log: Log = print, *, folds: Sequence[int] | None = None,
                 epochs: int | None = None, max_rows: int | None = None, late: Iterable[str] = ()) -> Path:
    """Fit the temporal head fold by fold, or once for a confirmation; ``hat_<name>.parquet`` (or
    ``confirm_<name>.parquet``) and its ``.json``. ``epochs`` or ``max_rows``, or ``folds`` outside a
    confirmation, make a smoke run, written as ``smoke_<name>.parquet``."""
    torch = load_torch()
    nn = torch.nn
    holdout = bool(spec.get("holdout"))
    smoke = (folds is not None and not holdout) or epochs is not None or max_rows is not None
    prefix = spec.get("base", "b_")
    base = HeadBase(work, prefix, late=late)
    parts = base.columns(tuple(spec.get("x", CONTEXT)))
    seq = base.stored("seq")
    mask = np.load(base.file(f"{prefix}seqmask.npy"))
    flight = np.load(base.file(f"{prefix}seqflight.npy"))
    if not len(seq) == len(mask) == len(flight) == len(base.meta):
        raise DataError(f"the sequence files of {prefix} do not have the rows of its meta")
    target = np.nan_to_num(np.column_stack([base.cover, base.height / 10.0, base.closed_low]).astype(np.float32))
    weight = base.weights(spec.get("weight", 8)).astype(np.float32)
    read = SequenceReader(parts, seq, mask, flight, target, weight)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    used, run_folds, confirm_hat = training_rows(base, spec, lambda text: log(f"{name}: {text}"))
    scored_rows = confirm_hat.index if confirm_hat is not None else np.arange(base.n_panel)
    hat = pd.DataFrame(index=scored_rows, columns=["cover_hat", "height_hat", "p_closed_low"], dtype=float)
    if holdout or folds is None:
        folds = run_folds
    quantile, low_weight = spec.get("pinball"), spec.get("bce", 0.2)
    epochs = epochs if epochs is not None else spec.get("epochs", 30)
    batch, chunk = 8192, spec.get("chunk", 16_384)
    per_buffer = max(1, spec.get("buffer_rows", 300_000) // chunk)
    n_ctx = sum(p(np.array([0])).shape[1] for p in parts)
    huber, bce = nn.HuberLoss(reduction="none", delta=0.5), nn.BCEWithLogitsLoss(reduction="none")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    record: dict[str, dict[Any, Any]] = {"loss": {}, "rows": {}}
    for k in folds:
        seed = SEED + k + 1000 * spec.get("seed", 0)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        rows = np.flatnonzero((base.fold != k) & base.finite & used)
        if max_rows and len(rows) > max_rows:  # smoke runs: whole chunks at random (disk reads as in a full run)
            chosen = np.random.default_rng(SEED + k).permutation(int(np.ceil(len(rows) / chunk)))[
                : int(np.ceil(max_rows / chunk))]
            rows = np.concatenate([rows[p * chunk: (p + 1) * chunk] for p in np.sort(chosen)])[:max_rows]
        record["rows"][k] = int(len(rows))
        # standardisation from the training rows in one streamed pass: the context per column, the yearly vectors
        # per dimension over the usable years; NaN and masked values left out
        acc = {key: [torch.zeros(width, dtype=torch.float64, device=device) for _ in range(3)]
               for key, width in (("ctx", n_ctx), ("seq", D))}
        for part in prefetch(read(rows[i: i + chunk * 4]) for i in range(0, len(rows), chunk * 4)):
            for a in range(0, len(part["rows"]), batch):
                c = torch.from_numpy(part["ctx"][a: a + batch]).to(device).double()
                ok = torch.isfinite(c)
                c = torch.where(ok, c, 0.0)
                s = torch.from_numpy(part["seq"][a: a + batch]).to(device).double()
                sok = torch.from_numpy(part["valid"][a: a + batch]).to(device)[..., None] & torch.isfinite(s)
                s = torch.where(sok, s, 0.0)
                for key, x, okk, dims in (("ctx", c, ok, (0,)), ("seq", s, sok, (0, 1))):
                    acc[key][0] += x.sum(dims)
                    acc[key][1] += (x * x).sum(dims)
                    acc[key][2] += okk.sum(dims)
        scale = {}
        for key, (total, square, count) in acc.items():
            count = count.clamp_min(1)
            mean = total / count
            scale[key] = (mean.float(), torch.sqrt((square / count - mean**2).clamp_min(0)).float().clamp_min(1e-6))
        del acc

        def tensors(part: dict[str, np.ndarray], a: int, b: int, scale: dict[str, Any] = scale) -> tuple[Any, Any, Any]:
            """Rows a:b of a buffer on the device, standardised (NaN and masked values -> 0)."""
            (cm, cs), (sm, ss) = scale["ctx"], scale["seq"]
            ctx = torch.nan_to_num((torch.from_numpy(part["ctx"][a:b]).to(device) - cm) / cs, nan=0.0).clamp(-30, 30)
            s = torch.from_numpy(part["seq"][a:b]).to(device).float()
            s = torch.nan_to_num((s - sm) / ss, nan=0.0).clamp(-30, 30)
            return s, torch.from_numpy(part["valid"][a:b]).to(device), ctx

        net = make_net(n_ctx, spec).to(device)
        steps = epochs * (len(rows) // batch)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        for epoch in range(epochs):
            net.train()
            carry: dict[str, np.ndarray] | None = None
            total_loss, count_batches = 0.0, 0
            for part in prefetch(buffers(read, rows, rng, chunk, per_buffer)):
                if carry is not None:  # the rows left over from the last buffer: every batch is full
                    part = {key: np.concatenate([carry[key], v]) for key, v in part.items()}
                full = (len(part["rows"]) // batch) * batch
                carry = {key: v[full:] for key, v in part.items()}
                for a in range(0, full, batch):
                    s, valid, ctx = tensors(part, a, a + batch)
                    o = net(s, valid, ctx)
                    yb = torch.from_numpy(part["y"][a: a + batch]).to(device)
                    wb = torch.from_numpy(part["w"][a: a + batch]).to(device)
                    if quantile:
                        err = yb[:, 1] - o[:, 1]
                        tall = torch.maximum(quantile * err, (quantile - 1.0) * err)
                    else:
                        tall = huber(o[:, 1], yb[:, 1])
                    loss = (wb * (huber(o[:, 0], yb[:, 0]) + tall)).mean() + low_weight * bce(o[:, 2], yb[:, 2]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    plan.step()
                    total_loss, count_batches = total_loss + float(loss.detach()), count_batches + 1
                del part
            record["loss"][f"{k} {epoch}"] = round(total_loss / max(count_batches, 1), 5)
            log(f"{name} fold {k} epoch {epoch}: loss {total_loss / max(count_batches, 1):.4f} over {count_batches} "
                f"batches, {(time.time() - t0) / 60:.1f} min")
        net.eval()
        held = hat.index.to_numpy() if holdout else np.flatnonzero(base.forest & (base.fold == k))
        with torch.no_grad():
            scored = []
            for a in range(0, len(held), SCORE_PIECE):
                part = read(held[a: a + SCORE_PIECE])
                scored.append(torch.cat([net(*tensors(part, b, b + 16_384)).cpu()
                                         for b in range(0, len(part["rows"]), 16_384)]))
            o = torch.cat(scored).numpy() if scored else np.zeros((0, 3), np.float32)
        hat.loc[held, "cover_hat"], hat.loc[held, "height_hat"] = o[:, 0], o[:, 1] * 10.0
        hat.loc[held, "p_closed_low"] = 1.0 / (1.0 + np.exp(-o[:, 2]))
        del net, opt
        if device == "cuda":
            torch.cuda.empty_cache()
        log(f"{name} fold {k}: {(time.time() - t0) / 60:.1f} min on {device}")
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    reserved = torch.cuda.max_memory_reserved() / 2**30 if device == "cuda" else 0.0
    info: dict[str, Any] = {"minutes": round((time.time() - t0) / 60, 2), "device": device,
                            "peak_gpu_gb": round(peak, 3), "peak_gpu_reserved_gb": round(reserved, 3),
                            "spec": dict(spec), **record}
    stem = f"smoke_{name}" if smoke else hat_name(name, spec).removesuffix(".parquet")
    if smoke:
        info["smoke"] = {"folds": list(folds) if folds is not None else None, "epochs": epochs, "max_rows": max_rows}
    write_text_atomic(work / f"{stem}.json", json.dumps(info, indent=1 if smoke else None))
    path = write_frame(hat, work / f"{stem}.parquet")  # last: its file marks the variant done
    log(f"{name} done: {info['minutes']} min, peak GPU {peak:.2f} GB allocated / {reserved:.2f} GB reserved")
    return path


__all__ = [
    "CONTEXT",
    "FLOOR_GB",
    "SequenceReader",
    "buffers",
    "fit_temporal",
    "flight_of",
    "landscape_sequence",
    "make_net",
    "prefetch",
    "prepare_seq",
    "relative",
]
