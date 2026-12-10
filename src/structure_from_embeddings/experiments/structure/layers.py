"""Skill per height layer, and what remains once canopy height and cover are accounted for."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ...data.targets import LAYER_LABELS, VEGETATION_LAYERS
from ...methods import models, results
from ...methods.models import make_regressor
from ...methods.stats import MIN_SUBSET_CELLS, regression_scores
from ...methods.validation import spatial_block_folds

# the seeds of the buffered folds, each a full pass over the folds
LAYER_SEEDS = (1977, 2024, 2025)


def _layer_rows(
    name: str,
    x: np.ndarray,
    control: np.ndarray,
    densities: Mapping[str, np.ndarray],
    xy: np.ndarray,
    is_open: np.ndarray,
    kind: str,
    seeds: Sequence[int],
    min_mean_density: float,
    block_size_m: float,
    buffer_m: float,
) -> list[dict[str, Any]]:
    """The layer-skill scores of one landscape (run in a worker process)."""
    rows: list[dict[str, Any]] = []
    subsets = {"all": np.ones(len(x), bool), "open": is_open, "closed": ~is_open}
    for layer, y in densities.items():
        collected: dict[tuple[str, str], list[float]] = {}
        for seed in seeds:
            folds = spatial_block_folds(xy, block_size_m=block_size_m, buffer_m=buffer_m, seed=seed)
            for train, test in folds:
                p_emb = make_regressor(kind).fit(x[train], y[train]).predict(x[test])
                control_model = make_regressor(kind).fit(control[train], y[train])
                p_ctrl = control_model.predict(control[test])
                residual_train = y[train] - control_model.predict(control[train])
                residual_test = y[test] - p_ctrl
                p_res = make_regressor(kind).fit(x[train], residual_train).predict(x[test])
                for subset, mask in subsets.items():
                    m = mask[test]
                    if m.sum() < MIN_SUBSET_CELLS:
                        continue
                    pairs = {
                        "r2_embeddings": (y[test][m], p_emb[m]),
                        "r2_height_cover": (y[test][m], p_ctrl[m]),
                        "r2_beyond_height": (residual_test[m], p_res[m]),
                    }
                    for metric, (truth, guess) in pairs.items():
                        collected.setdefault((subset, metric), []).append(
                            regression_scores(truth, guess)["r2"]
                        )
        for (subset, metric), values in collected.items():
            dense_enough = y[subsets[subset]].mean() >= min_mean_density
            rows.append(
                {
                    "experiment": "layers", "test": name, "predictors": subset,
                    "model": kind, "target": LAYER_LABELS[layer], "metric": metric,
                    "value": float(np.nanmean(values)) if dense_enough else np.nan,
                    "low": np.nan, "high": np.nan,
                }
            )
    return rows


def layer_skill(
    data: pd.DataFrame,
    features: Sequence[str],
    kind: str = "trees",
    *,
    seeds: Sequence[int] = LAYER_SEEDS,
    open_below: float = 0.5,
    min_mean_density: float = 0.03,
    block_size_m: float = 1000.0,
    buffer_m: float = 500.0,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Skill per height layer inside each landscape, with a height-and-cover control.

    For every vegetation layer three scores are reported, each the mean over
    buffered folds and seeds:

    - ``r2_embeddings``: the layer density predicted from the embeddings;
    - ``r2_height_cover``: the same from the LiDAR canopy height and cover;
    - ``r2_beyond_height``: the embeddings predicting what height and cover
      leave unexplained.

    Scores are given for all cells and for open (cover below ``open_below``)
    and closed cells. A layer whose mean density in a subset is below
    ``min_mean_density`` is reported as NaN: there is nothing to explain.
    """
    calls: list[Callable[[], dict[str, Any]]] = []
    for name, part in data.groupby("landscape", sort=False):
        calls.append(
            partial(
                dict,
                name=str(name),
                x=part[list(features)].to_numpy(),
                control=part[["height", "cover"]].to_numpy(),
                densities={layer: part[f"dens_{layer}"].to_numpy() for layer in VEGETATION_LAYERS},
                xy=part[["x_center", "y_center"]].to_numpy(),
                is_open=part["cover"].to_numpy() < open_below,
                kind=kind,
                seeds=tuple(seeds),
                min_mean_density=min_mean_density,
                block_size_m=block_size_m,
                buffer_m=buffer_m,
            )
        )
    landscapes = models.run_calls(calls, n_jobs, _layer_rows)
    return results.frame([row for rows in landscapes for row in rows])


__all__ = ["LAYER_SEEDS", "layer_skill"]
