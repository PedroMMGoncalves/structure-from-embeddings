import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.figures.results import model_heads_figure

pytest.importorskip("matplotlib")


def _row(experiment: str, test: str, predictors: str, model: str, k: int, target: str, metric: str,
         value: float) -> dict:
    return {"experiment": experiment, "test": test, "predictors": predictors, "model": model, "k": k,
            "target": target, "metric": metric, "value": value, "low": np.nan, "high": np.nan}


def _spatial(tmp_path) -> pd.DataFrame:
    rows = []
    for test in ("a", "b"):
        for label, value in (("embeddings", 0.68), ("per-cell network", 0.72), ("cnn 15x15 cells", 0.71)):
            rows += [_row("spatial", test, label, "x", 1, "stype", "exact", value),
                     _row("spatial", test, label, "x", 1, "height", "rmse", 3.0)]
    (tmp_path / "spatial").mkdir()
    table = pd.DataFrame(rows)
    table.to_csv(tmp_path / "spatial" / "results.csv", index=False)
    return table


def test_model_heads_figure_from_a_spatial_table(tmp_path) -> None:
    written = model_heads_figure(_spatial(tmp_path), None, tmp_path / "figures" / "heads.png",
                                 command="sfe figures model-heads")
    assert written == tmp_path / "figures" / "heads.png"
    assert written.stat().st_size > 10_000
