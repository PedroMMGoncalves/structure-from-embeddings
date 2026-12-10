"""The headline tables of ``summary.txt``."""

from __future__ import annotations

import pandas as pd

from ...methods.results import summarise

# (experiment, metric, title) in the order of summary.txt; an experiment without rows is left out
HEADLINES = (
    ("within", "rmse", "Inside a landscape, RMSE"),
    ("within", "exact", "Inside a landscape, structure type exactly right"),
    ("unseen", "rmse", "Unseen landscape, RMSE"),
    ("unseen", "exact", "Unseen landscape, structure type exactly right"),
    ("transfer", "rmse", "Transfer to test-only landscapes, RMSE"),
    ("transfer", "bias", "Transfer to test-only landscapes, bias (prediction - LiDAR)"),
    ("transfer", "exact", "Transfer to test-only landscapes, structure type exactly right"),
    ("transfer-strata", "bias", "Transfer, bias by LiDAR height class"),
    ("curve", "rmse", "Unseen landscape, RMSE by number of training landscapes (k)"),
    ("curve", "exact", "Unseen landscape, structure type exact, by k"),
    ("unseen-strata", "rmse", "Unseen landscape, RMSE by LiDAR height class"),
    ("unseen-strata", "bias", "Unseen landscape, bias by LiDAR height class (prediction - LiDAR)"),
    ("sources-within", "rmse", "Embedding sources, inside a landscape, RMSE"),
    ("sources-unseen", "rmse", "Embedding sources, unseen landscape, RMSE"),
    ("sources-unseen", "exact", "Embedding sources, unseen landscape, type exact"),
    ("baselines-within", "rmse", "Baselines, inside a landscape, RMSE"),
    ("baselines-unseen", "rmse", "Baselines, unseen landscape, RMSE"),
    ("baselines-unseen", "exact", "Baselines, unseen landscape, type exact"),
    ("features-within", "rmse", "Extra predictors, inside a landscape, RMSE"),
    ("features-within", "exact", "Extra predictors, inside a landscape, type exact"),
    ("features-unseen", "rmse", "Extra predictors, unseen landscape, RMSE"),
    ("features-unseen", "exact", "Extra predictors, unseen landscape, type exact"),
    ("features-transfer", "rmse", "Extra predictors, test-only landscapes, RMSE"),
    ("reliability", "spearman", "Reliability: rank correlation of model disagreement and error"),
    ("reliability", "capture", "Reliability: share of the worst 20% errors in the most disputed 20% of cells"),
    ("reliability", "disagreement", "Reliability: mean disagreement (unseen vs test-only)"),
    ("classes", "exact", "Classes: share right, six types and three cover groups"),
    ("classes", "accuracy_top60", "Classes: share right on the 60% most confident cells"),
    ("classes", "share_at_90", "Classes: share of cells mapped at 90% accuracy, most confident first"),
    ("calibration", "coverage", "Calibration: share of LiDAR values inside the 90% band"),
    ("calibration", "width", "Calibration: mean half-width of the 90% band"),
    ("calibration", "ece", "Calibration: expected calibration error of the type probability"),
    ("scaling", "rmse", "Scaling: panel RMSE by number of random training landscapes (k)"),
    ("scaling", "exact", "Scaling: panel share right (types, cover groups) by k"),
    ("scaling-origin", "rmse", "Scaling with survey, density and year as predictors: RMSE by k"),
    ("scaling-origin", "exact", "Scaling with survey, density and year as predictors: share right by k"),
    ("heightmap-direct", "rmse", "Public 2020 height map read directly against LiDAR height"),
    ("heightmap-direct", "bias", "Public 2020 height map, bias (map - LiDAR)"),
    ("landcover-within", "rmse", "Predictor sets, inside a landscape, RMSE"),
    ("landcover-within", "exact", "Predictor sets, inside a landscape, type exact"),
    ("landcover-unseen", "rmse", "Predictor sets, unseen landscape, RMSE"),
    ("landcover-unseen", "exact", "Predictor sets, unseen landscape, type exact"),
    ("layers", "r2_embeddings", "Height layers, R2 from embeddings (rows: all/open/closed)"),
    ("layers", "r2_beyond_height", "Height layers, R2 beyond canopy height and cover"),
)


def _table(frame: pd.DataFrame) -> str:
    return frame.round(3).to_string() if not frame.empty else "(no rows)"


def summary_text(data: pd.DataFrame, types: pd.DataFrame, results: pd.DataFrame) -> str:
    """The landscapes, the structure types and the headline table of every experiment run."""
    lines = [
        "Landscapes (LiDAR)",
        _table(
            data.groupby("landscape", sort=False).agg(
                cells=("height", "size"), height=("height", "mean"),
                cover=("cover", "mean"), shrub=("shrub", "mean"),
            )
        ),
        "",
        "Structure types, all landscapes pooled",
        _table(types),
    ]
    for experiment, metric, title in HEADLINES:
        if not results.empty and (results["experiment"] == experiment).any():
            lines += ["", title, _table(summarise(results, experiment, metric))]
    return "\n".join(lines)


__all__ = ["HEADLINES", "summary_text"]
