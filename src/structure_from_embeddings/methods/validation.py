"""Spatial validation geometry and the landscape folds and draws.

- ``spatial_block_folds``: square blocks assigned to folds, with an optional
  buffer that removes training cells near the test cells;
- ``block_labels``: the block of each cell, used as the resampling unit of the
  block bootstrap;
- ``far_from`` and ``drop_near``: the training cells of a held-out test that
  lie at least ``BUFFER_M`` from every held-out cell on the ground, the
  distance rule of ``spatial_block_folds`` across landscapes; held-out cells
  of another CRS are carried into the training cells' CRS first
  (``crs_identities``, ``to_crs``).

Block fold functions return ``list[(train_idx, test_idx)]``.

- ``landscape_order`` and ``landscape_folds``: the landscapes of a table in
  order of first appearance, and landscape folds from a seeded permutation;
- ``landscape_clusters`` and ``cluster_folds``: clusters of nearby landscapes
  (single linkage of the separation of their boxes, ``CLUSTER_GAP_KM``), and
  folds that deal whole clusters;
- ``held_out``: each landscape with the landscapes that train its model, its
  role (``unseen`` or ``test-only``) and their number ``k``;
- ``draw_landscapes``: landscapes drawn with replacement.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from ..base.constants import BUFFER_M
from ..base.errors import ConfigError, DataError
from ..base.optional import require

if TYPE_CHECKING:
    import pandas as pd

FOLD_SEED = 1977
CLUSTER_GAP_KM = 5.0  # boxes closer than this are linked into one cluster of nearby landscapes


def _coords(coords: Iterable[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ConfigError(f"coords must have shape (n, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise DataError("coords contain NaN or infinite values")
    return arr


def block_labels(coords: Iterable[Sequence[float]], block_size_m: float) -> np.ndarray:
    """Integer label of the square block containing each point."""
    if block_size_m <= 0:
        raise ConfigError(f"block_size_m must be positive, got {block_size_m}")
    xy = _coords(coords)
    bx = np.floor(xy[:, 0] / block_size_m).astype(np.int64)
    by = np.floor(xy[:, 1] / block_size_m).astype(np.int64)
    _, labels = np.unique(np.column_stack([bx, by]), axis=0, return_inverse=True)
    return labels.ravel()


def spatial_block_folds(
    coords: Iterable[Sequence[float]],
    *,
    block_size_m: float = 1000.0,
    n_folds: int = 5,
    seed: int = 1977,
    buffer_m: float = 500.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign square blocks to folds and return train/test indices.

    Every sample is in exactly one test fold. Training samples closer than
    ``buffer_m`` to any test sample are removed, so the score measures
    prediction across a gap, not interpolation between neighbouring cells.
    A fold left without training samples raises instead of being returned.
    """
    if buffer_m < 0:
        raise ConfigError(f"buffer_m must be non-negative, got {buffer_m}")
    if n_folds < 2:
        raise ConfigError(f"n_folds must be >= 2, got {n_folds}")
    xy = _coords(coords)
    blocks = block_labels(xy, block_size_m)
    n_blocks = int(blocks.max()) + 1 if blocks.size else 0
    if n_blocks < n_folds:
        raise DataError(
            f"only {n_blocks} spatial block(s) for n_folds={n_folds}; "
            "reduce n_folds or the block size"
        )
    fold_of_block = np.random.default_rng(seed).permutation(n_blocks) % n_folds
    labels = fold_of_block[blocks]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(n_folds):
        test = np.flatnonzero(labels == fold)
        train = np.flatnonzero(labels != fold)
        if buffer_m > 0:
            distance, _ = cKDTree(xy[test]).query(xy[train], k=1)
            train = train[distance >= buffer_m]
        if train.size == 0:
            raise DataError(f"buffer_m={buffer_m:g} removed all training cells in fold {fold}")
        folds.append((train.astype(np.intp), test.astype(np.intp)))
    return folds


def _crs_column(frame: pd.DataFrame, crs_of: Mapping[str, str] | None) -> np.ndarray:
    """The CRS of each row by its landscape; one CRS for all rows without ``crs_of``."""
    if crs_of is None:
        return np.zeros(len(frame), dtype=object)
    names = frame["landscape"].to_numpy()
    unknown = sorted({str(n) for n in names} - set(crs_of))
    if unknown:
        raise DataError(f"no CRS given for landscape(s) {unknown}")
    return np.array([crs_of[n] for n in names], dtype=object)


def crs_identities(values: Iterable[Any]) -> dict[Any, Any]:
    """Each CRS as given mapped to one name per CRS (``geo.area.crs_text``): ``epsg:3763`` and its WKT are
    ``EPSG:3763``. One value maps to itself, and needs no pyproj."""
    distinct = list(dict.fromkeys(values))
    if len(distinct) <= 1:
        return {value: value for value in distinct}
    require("pyproj", extra="geo", feature="the buffer between landscapes given in several CRS")
    from ..geo.area import crs_text  # noqa: PLC0415

    return {value: crs_text(value) for value in distinct}


def to_crs(xy: np.ndarray, source: str, target: str) -> np.ndarray:
    """Points ``(n, 2)`` carried from ``source`` to ``target``; a point the target cannot hold is NaN."""
    pyproj = require("pyproj", extra="geo", feature="the buffer between landscapes given in several CRS")
    x, y = pyproj.Transformer.from_crs(source, target, always_xy=True).transform(xy[:, 0], xy[:, 1])
    moved = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    moved[~np.isfinite(moved).all(axis=1)] = np.nan
    return moved


def far_from(
    train: pd.DataFrame,
    test: pd.DataFrame,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Mask of the rows of ``train`` whose cell centre lies at least ``buffer_m`` from every cell of ``test``.

    Both tables have ``x_center``, ``y_center`` and ``landscape``; ``crs_of``
    gives the CRS of each landscape, and without it every landscape is taken
    to be in one CRS. Distances are measured on the ground, in the CRS of the
    training cells: held-out cells of another CRS are carried into it first,
    and two spellings of one CRS (``epsg:3763``, ``EPSG:3763``, its WKT) are
    one CRS. The rule is that of ``spatial_block_folds``: a training cell at
    exactly ``buffer_m`` is kept. With ``buffer_m`` 0 every row is kept.
    """
    if buffer_m < 0:
        raise ConfigError(f"buffer_m must be non-negative, got {buffer_m}")
    keep = np.ones(len(train), dtype=bool)
    if buffer_m == 0 or train.empty or test.empty:
        return keep
    xy_train = _coords(train[["x_center", "y_center"]].to_numpy())
    xy_test = _coords(test[["x_center", "y_center"]].to_numpy())
    crs_train, crs_test = _crs_column(train, crs_of), _crs_column(test, crs_of)
    names = crs_identities([*dict.fromkeys(crs_train), *dict.fromkeys(crs_test)])
    crs_train = np.array([names[c] for c in crs_train], dtype=object)
    crs_test = np.array([names[c] for c in crs_test], dtype=object)
    for target in dict.fromkeys(crs_train):
        # every held-out cell, in the CRS of these training cells
        parts = [xy_test[crs_test == source] if source == target else to_crs(xy_test[crs_test == source], source,
                                                                             target)
                 for source in dict.fromkeys(crs_test)]
        mine = np.concatenate(parts)
        mine = mine[np.isfinite(mine).all(axis=1)]  # a cell the training CRS cannot hold is far from its cells
        if not len(mine):
            continue
        low, high = mine.min(axis=0) - buffer_m, mine.max(axis=0) + buffer_m
        rows = np.flatnonzero((crs_train == target) & (xy_train >= low).all(axis=1) & (xy_train <= high).all(axis=1))
        if rows.size:
            distance, _ = cKDTree(mine).query(xy_train[rows], k=1)
            keep[rows[distance < buffer_m]] = False
    return keep


def drop_near(
    train: pd.DataFrame,
    test: pd.DataFrame,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """``train`` without its rows within ``buffer_m`` of ``test`` (``far_from``); ``train`` itself when none is."""
    keep = far_from(train, test, buffer_m, crs_of)
    return train if keep.all() else train[keep]


def landscape_order(data: pd.DataFrame) -> list[str]:
    """The landscapes of ``data`` in order of first appearance."""
    return list(dict.fromkeys(data["landscape"]))


def landscape_folds(names: Sequence[str] | np.ndarray, folds: int, seed: int) -> dict[Any, int]:
    """Fold of each landscape: a seeded permutation of ``names`` dealt round the folds."""
    return dict(zip(np.random.default_rng(seed).permutation(names), np.arange(len(names)) % folds, strict=True))


def landscape_clusters(landscapes: Iterable[Any], gap_km: float = CLUSTER_GAP_KM) -> dict[str, int]:
    """The cluster of each landscape: single linkage of boxes closer than ``gap_km`` km.

    ``landscapes`` have ``name`` and ``bbox`` (WGS84); the separation of two
    boxes is ``data.sampling.separation_km`` (0 when they touch or overlap),
    from the boxes alone, so the rule applies to any region. Clusters are
    numbered 0, 1, ... in the order of their first landscape; with ``gap_km``
    0 every landscape is its own cluster.
    """
    from ..data.sampling import separation_km  # noqa: PLC0415

    if gap_km < 0:
        raise ConfigError(f"the cluster gap must be non-negative, got {gap_km}")
    chosen = list(landscapes)
    parent = list(range(len(chosen)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            if separation_km(chosen[i].bbox, chosen[j].bbox) < gap_km:
                parent[root(j)] = root(i)
    numbers: dict[int, int] = {}
    return {ls.name: numbers.setdefault(root(i), len(numbers)) for i, ls in enumerate(chosen)}


def cluster_record(clusters: Mapping[str, Any], gap_km: float | None) -> dict[str, Any]:
    """The clusters as a manifest records them: the gap (None: given with the cells) and each cluster's landscapes."""
    members: dict[Any, list[str]] = {}
    for name, cluster in clusters.items():
        members.setdefault(cluster, []).append(str(name))
    return {"cluster_km": gap_km, "clusters": list(members.values())}


def cluster_folds(names: Sequence[str], folds: int, seed: int,
                  clusters: Mapping[str, Any] | None = None) -> dict[Any, int]:
    """Fold of each landscape when whole clusters are dealt to the folds, as evenly as the clusters allow.

    The clusters are taken in a seeded order (the permutation of
    ``landscape_folds``), the largest first (a stable sort, so clusters of one
    size keep the seeded order), and each goes to the fold that holds the
    fewest landscapes so far, the lowest fold on a tie. Clusters of one
    landscape are therefore dealt round in the seeded order, which is the rule
    of ``landscape_folds``: without ``clusters``, or with every landscape its
    own, the folds are exactly those of ``landscape_folds(names, folds,
    seed)``. Every landscape takes its cluster's fold. Fewer clusters than
    folds is a ConfigError naming both counts.
    """
    if clusters is None:
        return landscape_folds(names, folds, seed)
    units = list(dict.fromkeys(clusters[name] for name in names))
    if len(units) < folds:
        raise ConfigError(f"{len(names)} landscapes form {len(units)} cluster(s) of landscapes closer than the "
                          f"cluster gap, fewer than the {folds} folds: lower --folds or the cluster gap")
    size = {unit: 0 for unit in units}
    for name in names:
        size[clusters[name]] += 1
    seeded = [units[i] for i in np.random.default_rng(seed).permutation(len(units))]
    load = [0] * folds
    fold_of_unit: dict[Any, int] = {}
    for unit in sorted(seeded, key=lambda u: -size[u]):
        fold = min(range(folds), key=lambda f: (load[f], f))
        fold_of_unit[unit] = fold
        load[fold] += size[unit]
    return {name: fold_of_unit[clusters[name]] for name in names}


class HeldOut(NamedTuple):
    """A held-out landscape, the landscapes its model trains on, its role and their number."""

    name: str
    train: list[str]
    role: str
    k: int


def held_out(names: Sequence[str], test_only: Iterable[str]) -> Iterator[HeldOut]:
    """Each landscape in ``names`` order, held out once.

    A landscape that may train (not in ``test_only``) is ``unseen`` and is
    predicted by the other trainable landscapes; a ``test-only`` landscape by
    all of them.
    """
    excluded = set(test_only)
    trainable = [n for n in names if n not in excluded]
    for name in names:
        only = name in excluded
        yield HeldOut(name, [n for n in trainable if n != name], "test-only" if only else "unseen",
                      len(trainable) - (0 if only else 1))


def draw_landscapes(names: Sequence[str], rng: np.random.Generator) -> list[Any]:
    """As many landscapes as ``names``, drawn with replacement from them with ``rng``."""
    return list(rng.choice(names, size=len(names), replace=True))


__all__ = [
    "BUFFER_M",
    "CLUSTER_GAP_KM",
    "FOLD_SEED",
    "HeldOut",
    "block_labels",
    "cluster_folds",
    "cluster_record",
    "crs_identities",
    "draw_landscapes",
    "drop_near",
    "far_from",
    "held_out",
    "landscape_clusters",
    "landscape_folds",
    "landscape_order",
    "spatial_block_folds",
    "to_crs",
]
