"""Layer skill on hand cases: an exactly linear layer, a sparse layer, folds of constant truth (review 7.1)."""

import numpy as np
import pandas as pd

from structure_from_embeddings.experiments.structure.layers import _layer_rows
from structure_from_embeddings.methods.validation import spatial_block_folds

SIDE = 60  # 60 x 60 cells of 40 m: nine 1 km blocks


def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    row, col = (a.ravel() for a in np.mgrid[0:SIDE, 0:SIDE])
    xy = np.column_stack([(col + 0.5) * 40.0, 100_000.0 - (row + 0.5) * 40.0])
    return xy, rng.normal(size=(len(xy), 2)), rng.normal(size=(len(xy), 2))


def _rows(x, control, densities, xy) -> pd.DataFrame:
    is_open = np.arange(len(x)) % 2 == 0
    rows = _layer_rows("t", x, control, densities, xy, is_open, "ridge", (1977,), 0.03, 1000.0, 500.0)
    return pd.DataFrame(rows).set_index(["target", "predictors", "metric"])["value"]


def test_an_exactly_linear_layer_scores_one_and_a_sparse_layer_none() -> None:
    xy, x, control = _grid()
    densities = {"2_4": 0.1 + 0.05 * x[:, 0] - 0.02 * x[:, 1],  # mean 0.1
                 "4_8": 0.02 + 0.001 * x[:, 0]}  # mean 0.02, below 0.03
    values = _rows(x, control, densities, xy)
    for subset in ("all", "open", "closed"):
        assert abs(values[("2-4 m", subset, "r2_embeddings")] - 1.0) < 1e-5, subset
        for metric in ("r2_embeddings", "r2_height_cover", "r2_beyond_height"):
            assert np.isnan(values[("4-8 m", subset, metric)]), (subset, metric)


def test_folds_of_constant_truth_are_left_out_of_the_mean() -> None:
    xy, x, control = _grid()
    folds = spatial_block_folds(xy, block_size_m=1000.0, buffer_m=500.0, seed=1977)
    constant = folds[0][1]
    x[constant, 0] = 0.0
    density = 0.1 + 0.05 * x[:, 0]  # 0.1 in every test cell of the first fold: its R2 is not defined
    values = _rows(x, control, {"2_4": density}, xy)
    assert np.var(density[constant]) == 0.0
    # the other four folds score 1; a plain mean would be NaN
    assert abs(values[("2-4 m", "all", "r2_embeddings")] - 1.0) < 1e-5
