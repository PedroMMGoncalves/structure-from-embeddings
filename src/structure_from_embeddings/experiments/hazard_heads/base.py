"""The base of the battery: folds of the panel, order of the reserve, and the cells with their predictor blocks.

The folds deal the 25 panel landscapes, sorted by name, in the order of
``np.random.default_rng(2027).permutation``: the k-th landscape of that order
goes to fold ``k % 5``. The reserve landscapes are taken in one fixed order,
the same permutation of their sorted names: the first N enter a training
(nested subsets), the last N are kept out for the confirmation.

A base is a folder of files with one prefix (``b_``: panel and 150 reserve
landscapes; ``c_``: panel and every reserve landscape; ``bt_`` and ``ct_``:
``b_`` and ``c_`` followed by the targeted landscapes of #104):
``<prefix>meta.parquet`` (one row per cell, the panel cells first) and the
predictor blocks ``<prefix>emb.npy``, ``<prefix>ctx.npy`` and
``<prefix>traj.npy``.

The targeted landscapes (``t001`` to ``t182``) are training cells only: the
nested reserve subsets and the held-out confirmation landscapes are drawn
from the random reserve alone (``HeadBase.reserve_pool``), so a base with
the targeted landscapes holds out the same 100 landscapes as ``c_``.

The late reserve landscapes (``reserve_late`` of the variants file: built
after the fixed order was drawn) are training cells only in the same way:
they enter the full bases, never the fixed order, so the nested subsets
(``b_``) and the held-out landscapes stay those drawn from the reserve of
that time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import ConfigError, DataError
from ...base.files import atomic_path
from .roots import base_file

SEED = 2027
FOLDS = 5
RESERVE = 150  # reserve landscapes of the base b_
TYPES = ("diverse", "cork_oak", "deciduous_oak", "maritime_pine", "eucalypt", "acacia")
RISKY = ("maritime_pine", "eucalypt", "acacia")
TERRAIN = ("ter_elevation", "ter_slope", "ter_northness", "ter_eastness")
SHAPES = ("open_tall", "closed_tall", "closed_low", "open_low")
# the blocks kept as .npy files; type, fire and terrain come from the meta. trajpast: the trajectory from the years
# up to the survey only (``prepare_traj`` with ``past_only``)
STORED_BLOCKS = ("emb", "ctx", "traj", "trajpast")
# one embedding product only: the columns of <prefix>emb.npy
EMBEDDING_SLICES = {"ae": slice(0, 64), "te": slice(64, 192)}  # AlphaEarth (64), TESSERA (128)
# the columns of <prefix>baselines.npy: Sentinel-2 summary (39), ETH 2020 height (2), S2 mean of the 8 neighbours (39)
BASELINE_SLICES = {"s2": slice(0, 39), "chm": slice(39, 41), "s2ctx": slice(41, 80)}
BASELINE_WIDTH = 80
STEP = 400_000  # rows read at a time from a block
TARGETED_NAME = r"t\d{3}"  # names of the targeted landscapes (configs/landscapes_pool_targeted.yaml)

Reader = Callable[[np.ndarray], np.ndarray]


def panel_folds(names: Iterable[str], seed: int = SEED, folds: int = FOLDS) -> dict[str, int]:
    """The fold of each panel landscape: sorted names in the order of the seed's permutation, ``k % folds``."""
    ordered = sorted(set(names))
    order = np.random.default_rng(seed).permutation(len(ordered))
    return {ordered[i]: k % folds for k, i in enumerate(order)}


def reserve_order(pool: Iterable[str], seed: int = SEED) -> list[str]:
    """The reserve landscapes, sorted by name, in the order of the seed's permutation."""
    ordered = sorted(set(pool))
    return [ordered[i] for i in np.random.default_rng(seed).permutation(len(ordered))]


def first_reserve(pool: Iterable[str], count: int | None, seed: int = SEED) -> list[str]:
    """The first ``count`` landscapes of the fixed order (all when ``count`` is 0 or None)."""
    order = reserve_order(pool, seed)
    return order[: count or len(order)]


def holdout_landscapes(pool: Iterable[str], count: int, seed: int = SEED) -> list[str]:
    """The last ``count`` landscapes of the fixed order: kept out of every training of a confirmation."""
    if count <= 0:
        raise ConfigError(f"the hold-out must be a positive number of landscapes, not {count}")
    order = reserve_order(pool, seed)
    if count >= len(order):
        raise ConfigError(f"a hold-out of {count} landscapes leaves none of the {len(order)} for training")
    return order[-count:]


def block_reader(block: np.ndarray) -> Reader:
    """A reader of the rows of ``block`` (an array or a memory-mapped .npy file)."""

    def read(rows: np.ndarray) -> np.ndarray:
        found: np.ndarray = block[rows]
        return found

    return read


def slice_reader(block: np.ndarray, cut: slice) -> Reader:
    """A reader of the rows of ``block`` restricted to the columns ``cut``."""

    def read(rows: np.ndarray) -> np.ndarray:
        return np.asarray(block[rows, cut])

    return read


def write_frame(frame: pd.DataFrame, path: Path, *, index: bool = True) -> Path:
    """Write ``frame`` as Parquet through ``<name>.part`` and a rename: a file that exists is whole."""
    with atomic_path(path) as part:
        frame.to_parquet(part, index=index)
    return path


def save_array(path: Path, array: np.ndarray) -> Path:
    """Save ``array`` as ``.npy`` through ``<name>.part`` and a rename."""
    with atomic_path(path) as part, part.open("wb") as part_handle:
        np.save(part_handle, array)
    return path


def read_rows(parts: Sequence[Reader], rows: np.ndarray, dtype: Any) -> np.ndarray:
    """The blocks of ``parts`` side by side for ``rows``, filled ``STEP`` rows at a time."""
    width = sum(p(rows[:1]).shape[1] for p in parts)
    block = np.empty((len(rows), width), dtype=dtype)
    for a in range(0, len(rows), STEP):
        block[a: a + STEP] = np.hstack([p(rows[a: a + STEP]) for p in parts])
    return block


class HeadBase:
    """The cells of one base: targets, folds, the forest cells of the panel and the readers of the blocks."""

    def __init__(self, work: Path, prefix: str = "b_", folders: Sequence[Path] | None = None,
                 late: Iterable[str] = ()) -> None:
        self.work, self.prefix = Path(work), prefix
        self.folders = folders  # extra folders of base files; None: those of the settings (roots.base_file)
        self.late = frozenset(late)  # late reserve landscapes: trained on, never in the fixed order
        path = self.file(f"{prefix}meta.parquet")
        if not path.is_file():
            raise DataError(f"{path} is missing: run `sfe evaluate hazard-heads prepare` first")
        self.meta = meta = pd.read_parquet(path)
        self.panel = meta["panel"].to_numpy()
        self.n_panel = int(self.panel.sum())
        if not self.panel[: self.n_panel].all():
            raise DataError(f"{path}: the panel cells are not the first rows")
        fold_of = panel_folds(meta.loc[self.panel, "landscape"].unique())
        self.fold = meta["landscape"].map(fold_of).fillna(-1).to_numpy().astype(int)  # reserve: -1, always trained on
        self.cover, self.height = meta["cover"].to_numpy(float), meta["height"].to_numpy(float)
        self.forest = meta["type"].notna().to_numpy() & self.panel
        self.closed_low = (self.cover >= 0.5) & (self.height < 8.0)
        # the index of SHAPES: closed and tall 1, closed and low 2, open and tall 0, open and low 3
        self.klass = np.where(self.cover >= 0.5, np.where(self.height >= 8.0, 1, 2), np.where(self.height >= 8.0, 0, 3))
        self.finite = np.isfinite(self.cover) & np.isfinite(self.height)

    def file(self, name: str) -> Path:
        """A file of the base: in the work folder, else in an extra folder of base files."""
        return base_file(self.work, name, self.folders)

    def stored(self, name: str) -> Any:
        """The memory-mapped block ``<prefix><name>.npy``; DataError when it is missing."""
        path = self.file(f"{self.prefix}{name}.npy")
        if not path.is_file():
            raise DataError(f"{path} is missing: prepare it first (`sfe evaluate hazard-heads prepare`)")
        return np.load(path, mmap_mode="r")

    def reserve_pool(self) -> list[str]:
        """The names of the random reserve landscapes of this base in the fixed order's pool: the targeted and the
        late landscapes are left out, so the nested subsets and the held-out landscapes are drawn from the random
        reserve of the fixed order only."""
        names = self.meta["landscape"]
        other = names.str.fullmatch(TARGETED_NAME).to_numpy(dtype=bool) | names.isin(self.late).to_numpy()
        return sorted(self.meta.loc[~self.panel & ~other, "landscape"].unique())

    def columns(self, names: Sequence[str]) -> list[Reader]:
        """Readers of the predictor blocks: each returns the rows asked for, as float32."""
        meta, parts = self.meta, list[Reader]()
        for b in names:
            if b in STORED_BLOCKS:
                parts.append(block_reader(self.stored(b)))
                continue
            if b in EMBEDDING_SLICES:
                parts.append(slice_reader(self.stored("emb"), EMBEDDING_SLICES[b]))
                continue
            if b in BASELINE_SLICES:
                parts.append(slice_reader(self.stored("baselines"), BASELINE_SLICES[b]))
                continue
            if b == "type":
                block = np.column_stack([(meta["type"] == k).to_numpy(np.float32) for k in TYPES])
            elif b == "fire":
                block = meta[[c for c in meta.columns if c.startswith("fire_")]].to_numpy(np.float32)
            elif b == "terrain":
                block = meta[list(TERRAIN)].to_numpy(np.float32)
            else:
                raise ConfigError(f"unknown predictor block {b!r}")
            parts.append(block_reader(block))
        return parts

    def matrix(self, parts: Sequence[Reader], rows: np.ndarray) -> np.ndarray:
        """The predictors of the sorted ``rows`` as float64, the type the trees work in."""
        return read_rows(parts, np.sort(rows), np.float64)

    def weights(self, how: object) -> np.ndarray:
        """Cell weights: closed and low x8 (the default), ``balanced``, ``boundary`` or ``none``."""
        if how == "balanced":  # the four structures of equal total weight
            share = np.bincount(self.klass[self.finite], minlength=4) / self.finite.sum()
            return np.asarray((0.25 / share)[self.klass])
        if how == "boundary":  # the closed stands on either side of the height cut: low x8, 8 to 12 m x4
            return np.where(self.closed_low, 8.0, np.where((self.cover >= 0.5) & (self.height < 12.0), 4.0, 1.0))
        if how == "none":
            return np.ones(len(self.meta))
        return np.where(self.closed_low, 8.0, 1.0)


__all__ = [
    "BASELINE_SLICES",
    "BASELINE_WIDTH",
    "EMBEDDING_SLICES",
    "FOLDS",
    "RESERVE",
    "RISKY",
    "SEED",
    "SHAPES",
    "STEP",
    "STORED_BLOCKS",
    "TARGETED_NAME",
    "TERRAIN",
    "TYPES",
    "HeadBase",
    "Reader",
    "block_reader",
    "first_reserve",
    "holdout_landscapes",
    "panel_folds",
    "read_rows",
    "reserve_order",
    "save_array",
    "slice_reader",
    "write_frame",
]
