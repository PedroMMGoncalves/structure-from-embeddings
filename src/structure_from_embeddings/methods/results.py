"""The long-format result tables.

- ``RESULT_COLUMNS``: one score per row of the structure, update, trajectory,
  spatial and fuel tests (``results.csv``);
- ``HAZARD_COLUMNS``: one score per row of the hazard tests;
- ``rows`` and ``frame`` build a ``RESULT_COLUMNS`` table, ``summarise``
  averages one metric over the test landscapes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

RESULT_COLUMNS = (
    "experiment", "test", "predictors", "model", "k", "target", "metric", "value", "low", "high",
)
HAZARD_COLUMNS = ("test", "strategy", "cover_cut", "height_cut", "metric", "value", "low", "high")


def rows(base: Mapping[str, object], target: str, scores: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {**base, "target": target, "metric": metric, "value": value, "low": np.nan, "high": np.nan}
        for metric, value in scores.items()
    ]


def frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[list(RESULT_COLUMNS)]


def summarise(results: pd.DataFrame, experiment: str, metric: str) -> pd.DataFrame:
    """Mean of one metric over test landscapes, by predictors, model, k and target."""
    sub = results[(results["experiment"] == experiment) & (results["metric"] == metric)]
    keys = [c for c in ("predictors", "model", "k") if sub[c].notna().any()]
    return sub.pivot_table(index=keys, columns="target", values="value", aggfunc="mean")


__all__ = ["HAZARD_COLUMNS", "RESULT_COLUMNS", "frame", "rows", "summarise"]
