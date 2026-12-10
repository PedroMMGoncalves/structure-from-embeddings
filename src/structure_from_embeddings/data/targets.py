"""Structure targets derived from the per-cell LiDAR counts.

From the return counts by height layer this module derives, per cell:

- ``height``: 95th percentile of the canopy height model (m);
- ``cover``: share of first returns above 2 m (0-1);
- ``share_<layer>``: share of all returns in each vegetation layer;
- ``dens_<layer>``: occlusion-corrected density of each vegetation layer,
  ``-ln(returns below the layer / returns below or in the layer)``;
- ``shrub``: the density of the 0.5-2 m layer;
- ``stype``: a structure type, from k-means on the layer shares, cover and
  height of all landscapes pooled, numbered by increasing mean height.

It also holds the labels the experiments report the targets under: the
height classes, the layer names and the three cover groups of the
structure types.

These are LiDAR-derived descriptors. None of them is a fuel variable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ..base.errors import DataError
from ..lidar.layers import LAYER_NAMES
from .embeddings import embedding_columns
from .landscapes import DEFAULT_MIN_RETURNS

VEGETATION_LAYERS = LAYER_NAMES[1:]
MAX_DENSITY = 5.0
N_TYPES = 6
TYPOLOGY_SEED = 0
CONTINUOUS_TARGETS = ("cover", "height", "shrub")
TYPE_TARGET = "stype"
HEIGHT_CLASSES = (
    (0.0, 2.0, "below 2 m"),
    (2.0, 5.0, "2-5 m"),
    (5.0, 10.0, "5-10 m"),
    (10.0, 20.0, "10-20 m"),
    (20.0, float("inf"), "above 20 m"),
)
LAYER_LABELS = dict(
    zip(VEGETATION_LAYERS, ("0.5-2 m", "2-4 m", "4-8 m", "8-16 m", "above 16 m"), strict=True)
)


def scaled_min_returns(min_returns: float, cell_m: float) -> float:
    """The minimum of returns of a cell of ``cell_m`` with the density per square metre of ``min_returns`` on
    40 m cells: 2,000 on 40 m cells are 500 on 20 m cells and 125 on 10 m cells (issue #93)."""
    from .tables import DEFAULT_CELL_M  # noqa: PLC0415

    scaled = min_returns * (float(cell_m) / DEFAULT_CELL_M) ** 2
    return int(scaled) if float(scaled).is_integer() else scaled


def derive_targets(table: pd.DataFrame, min_returns: float = DEFAULT_MIN_RETURNS) -> pd.DataFrame:
    """Add the structure targets and drop cells that cannot be scored.

    A cell is dropped when it has fewer than ``min_returns`` returns or a
    missing embedding value.
    """
    all_cols = [f"n_all_{k}" for k in LAYER_NAMES]
    first_cols = [f"n_first_{k}" for k in LAYER_NAMES]
    missing = [c for c in [*all_cols, *first_cols, "height_p95"] if c not in table.columns]
    if missing:
        raise DataError(f"table is missing columns: {missing}")
    emb = embedding_columns(table)
    n_all = table[all_cols].to_numpy(dtype=float)
    keep = n_all.sum(axis=1) >= min_returns
    if emb:
        keep &= np.isfinite(table[emb].to_numpy()).all(axis=1)
    out = table.loc[keep].reset_index(drop=True).copy()
    n_all = n_all[keep]
    total = n_all.sum(axis=1)
    below = np.cumsum(n_all, axis=1)[:, :-1]
    derived: dict[str, np.ndarray] = {}
    for i, layer in enumerate(VEGETATION_LAYERS):
        n = n_all[:, i + 1]
        derived[f"share_{layer}"] = n / total
        ratio = np.maximum(below[:, i], 1.0) / np.maximum(below[:, i] + n, 1.0)
        derived[f"dens_{layer}"] = np.clip(-np.log(ratio), 0.0, MAX_DENSITY)
    first = out[first_cols].to_numpy(dtype=float)
    derived["cover"] = first[:, 2:].sum(axis=1) / np.maximum(first.sum(axis=1), 1.0)
    derived["height"] = out["height_p95"].to_numpy(dtype=float)
    derived["shrub"] = derived["dens_0p5_2"]
    joined: pd.DataFrame = pd.concat([out, pd.DataFrame(derived)], axis=1)
    return joined


def _profile(data: pd.DataFrame) -> np.ndarray:
    """The values the types cluster, in double precision whatever the precision of the table.

    A table read in single precision (``load_landscapes(float32=True)``)
    would otherwise fit k-means in single precision, which gives some cells
    another type than a double-precision fit does.
    """
    return np.column_stack(
        [
            data[[f"share_{k}" for k in VEGETATION_LAYERS]].to_numpy(dtype=np.float64),
            data["cover"].to_numpy(dtype=np.float64),
            np.log1p(data["height"].to_numpy(dtype=np.float64)),
        ]
    )


@dataclass(frozen=True)
class Typology:
    """Structure types fitted on a set of cells, applicable to any other cells."""

    scaler: StandardScaler
    clusters: KMeans
    rank: np.ndarray

    def assign(self, data: pd.DataFrame) -> np.ndarray:
        """Type of each cell: the nearest cluster, numbered by increasing mean height."""
        labels = self.clusters.predict(self.scaler.transform(_profile(data)))
        return np.asarray(self.rank[labels])


def fit_typology(data: pd.DataFrame, n_types: int = N_TYPES, seed: int = TYPOLOGY_SEED) -> Typology:
    """Cluster cells into structure types numbered by increasing mean height."""
    profile = _profile(data)
    if len(profile) < n_types:
        raise DataError(f"need at least {n_types} cells to define {n_types} structure types")
    scaler = StandardScaler().fit(profile)
    clusters = KMeans(n_clusters=n_types, n_init=10, random_state=seed).fit(
        scaler.transform(profile)
    )
    mean_height = pd.Series(data["height"].to_numpy()).groupby(clusters.labels_).mean().to_numpy()
    rank = np.empty(n_types, dtype=int)
    rank[np.argsort(mean_height)] = np.arange(n_types)
    return Typology(scaler, clusters, rank)


def type_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Mean height, cover and shrub density of each structure type."""
    return data.groupby("stype").agg(
        cells=("height", "size"),
        height=("height", "mean"),
        cover=("cover", "mean"),
        shrub=("shrub", "mean"),
    )


COVER_GROUPS = (0.10, 0.40)
GROUP_NAMES = ("open", "sparse", "closed")


def type_groups(data: pd.DataFrame, thresholds: Sequence[float] = COVER_GROUPS) -> np.ndarray:
    """Group of each structure type by its mean LiDAR cover: open, sparse, closed.

    The thresholds (10% and 40% cover) are the usual limits between open land,
    open woodland or scrub, and closed canopy. They were fixed before any
    grouped score was computed. Returns an array indexed by type number.
    """
    cover = data.groupby(TYPE_TARGET)["cover"].mean()
    groups = np.zeros(int(cover.index.max()) + 1, dtype=int)
    groups[cover.index.to_numpy(dtype=int)] = np.digitize(cover.to_numpy(), list(thresholds))
    return groups


def cover_group(cover: np.ndarray) -> np.ndarray:
    return np.asarray(np.digitize(cover, list(COVER_GROUPS)))


__all__ = [
    "CONTINUOUS_TARGETS",
    "COVER_GROUPS",
    "GROUP_NAMES",
    "HEIGHT_CLASSES",
    "LAYER_LABELS",
    "MAX_DENSITY",
    "N_TYPES",
    "TYPE_TARGET",
    "TYPOLOGY_SEED",
    "VEGETATION_LAYERS",
    "Typology",
    "cover_group",
    "derive_targets",
    "fit_typology",
    "type_groups",
    "type_summary",
]
