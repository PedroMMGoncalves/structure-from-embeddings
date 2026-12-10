import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.data.targets import CONTINUOUS_TARGETS
from structure_from_embeddings.experiments.spatial import _pad, landscape_grids

pytest.importorskip("torch")

from structure_from_embeddings.experiments.spatial import (  # noqa: E402
    _fit_grid_net,
    _predict_grid,
    spatial_test,
)

FEATURES = [f"ae_{i:02d}" for i in range(4)]


def _landscapes(n: int = 4, side: int = 20, seed: int = 0) -> pd.DataFrame:
    """Square landscapes where cover is the first feature and type follows cover."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n):
        rows, cols = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
        frame = pd.DataFrame({"landscape": f"l{i}", "row": rows.ravel() + 100, "col": cols.ravel() + 50})
        x = rng.normal(0, 1, (len(frame), len(FEATURES)))
        frame[FEATURES] = x
        frame["cover"] = 1 / (1 + np.exp(-x[:, 0]))
        frame["height"] = 10 * frame["cover"]
        frame["shrub"] = 0.5 * (1 - frame["cover"])
        frame["stype"] = (frame["cover"] > 0.5).astype(int)
        parts.append(frame.drop(index=frame.index[:3]))  # a few missing cells
    return pd.concat(parts, ignore_index=True)


def test_pad_fills_regressors_with_zero_and_types_with_minus_one() -> None:
    assert _pad(np.ones((2, 3, 3), np.float32), 5)[:, 4, 4].tolist() == [0.0, 0.0]
    assert _pad(np.zeros((3, 3), np.int64), 5)[4, 4] == -1
    big = np.ones((6, 6))
    assert _pad(big, 5) is big


@pytest.mark.parametrize("spatial", [False, True])
def test_grid_net_learns_a_planted_signal(spatial: bool) -> None:
    data = _landscapes()
    grids = landscape_grids(data, FEATURES)
    names = list(grids)
    net, *stats = _fit_grid_net([grids[n] for n in names[:-1]], 2, spatial, steps=150, crop=16, batch=4, seed=0)
    regression, types = _predict_grid(net, grids[names[-1]], tuple(stats))
    truth = data.loc[grids[names[-1]]["index"]]
    assert regression.shape == (len(truth), len(CONTINUOUS_TARGETS)) and types.shape == (len(truth),)
    cover_error = np.sqrt(np.mean((regression[:, 0] - truth["cover"].to_numpy()) ** 2))
    assert cover_error < 0.5 * truth["cover"].std()
    assert (types == truth["stype"].to_numpy()).mean() > 0.8


def test_spatial_test_scores_every_model_on_every_landscape() -> None:
    results = spatial_test(_landscapes(n=3), n_types=2, steps=20, crop=16, batch=4)
    assert set(results["test"]) == {"l0", "l1", "l2"}
    assert set(results["predictors"]) == {"cnn 15x15 cells", "per-cell network", "embeddings"}
    assert results["value"].notna().all()
