"""Named predictor sets with two or more users or a documented contract.

- ``feature_sets``: the sets of the ``features`` experiment (the extra
  predictors are built by ``data.features``);
- ``survey_key`` and ``origin_features``: where a cell's LiDAR comes from
  (``scaling-origin``, the attribution test);
- ``PREDICTOR_SETS`` and ``predictor_columns``: the sets of the hazard space
  test;
- ``paired_embedding_bands`` and ``update_inputs``: the bands of a paired
  table and the inputs of the update model, in the order of the update test.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..base.errors import ConfigError, DataError
from ..data.embeddings import embedding_columns
from ..data.pairs import STRUCTURE_COLUMNS
from ..geo.grid import CELL_SIZE_M

if TYPE_CHECKING:
    from ..data.landscapes import Landscape

CELL_AREA_M2 = CELL_SIZE_M ** 2
PREDICTOR_SETS = ("embeddings", "alphaearth", "tessera", "sentinel2")


def feature_sets(data: pd.DataFrame) -> dict[str, list[str]]:
    """The predictor sets compared by the ``features`` experiment."""
    base = embedding_columns(data)
    texture = [f"sd_{c}" for c in base]
    context = [f"nb_{c}" for c in base]
    multiyear = [f"my_{c}" for c in base]
    return {
        "embeddings": base,
        "embeddings + context": [*base, *context],
        "embeddings + texture": [*base, *texture],
        "multi-year embeddings": multiyear,
        "multi-year + context + texture": [*multiyear, *context, *texture],
    }


def survey_key(landscape: Landscape) -> str:
    """The LiDAR survey a landscape comes from: its source and its tile list or folder."""
    return f"{landscape.source}:{landscape.laz_index or landscape.laz_dir or 'dgt'}"


def origin_features(
    data: pd.DataFrame, by_name: dict[str, Landscape]
) -> tuple[pd.DataFrame, list[str]]:
    """Columns that tell a model where a cell's LiDAR comes from.

    - ``origin_survey_<n>``: one column per survey among the pool landscapes
      (a panel landscape from another survey has all of them 0);
    - ``origin_density``: the point density of the landscape's survey, the
      median over the survey's pool landscapes of each one's median returns
      per m². It never reads the LiDAR of the landscape it describes unless
      that landscape is a pool landscape, so a tested landscape's own counts
      cannot tell the model its structure. A survey without pool landscapes
      gets NaN, which the tree models accept;
    - ``origin_year``: the flight year.
    """
    data = data.copy()
    names = data["landscape"].to_numpy()
    surveys = sorted({survey_key(ls) for ls in by_name.values() if ls.pool})
    keys = np.array([survey_key(by_name[n]) for n in names])
    columns = []
    for i, survey in enumerate(surveys):
        column = f"origin_survey_{i}"
        data[column] = (keys == survey).astype(float)
        columns.append(column)
    returns = data[[c for c in data.columns if c.startswith("n_all_")]].sum(axis=1) / CELL_AREA_M2
    medians = returns.groupby(data["landscape"]).median()
    by_survey: dict[str, list[float]] = {}
    for name, value in medians.items():
        if by_name[str(name)].pool:
            by_survey.setdefault(survey_key(by_name[str(name)]), []).append(float(value))
    density = {survey: float(np.median(values)) for survey, values in by_survey.items()}
    data["origin_density"] = pd.Series(keys, index=data.index).map(density).astype(float)
    data["origin_year"] = [float(by_name[n].year) for n in names]
    return data, [*columns, "origin_density", "origin_year"]


def predictor_columns(data: pd.DataFrame, predictors: str) -> list[str]:
    """Columns of a predictor set: both embeddings, AlphaEarth or TESSERA alone, or the Sentinel-2 summary.

    An unknown set is a ``ConfigError``; a set with no column in ``data`` a ``DataError``.
    """
    from ..catalog.sentinel2 import sentinel2_columns  # noqa: PLC0415
    from ..data.embeddings import embedding_columns  # noqa: PLC0415

    if predictors not in PREDICTOR_SETS:
        raise ConfigError(f"unknown predictor set {predictors!r}; known: {', '.join(PREDICTOR_SETS)}")
    if predictors == "sentinel2":
        columns = [c for c in sentinel2_columns() if c in data.columns]
    else:
        prefixes = {"embeddings": ("ae_", "te_"), "alphaearth": ("ae_",), "tessera": ("te_",)}[predictors]
        columns = embedding_columns(data, prefixes)
    if not columns:
        raise DataError(f"no {predictors} columns in the tables")
    return columns


def paired_embedding_bands(columns: Iterable[str]) -> list[str]:
    """The embedding bands of a paired table: ``ae_*`` and ``te_*`` of the ``new_`` columns, in table order."""
    return [c[len("new_"):] for c in columns if c.startswith("new_") and c[4:7] in ("ae_", "te_")]


def update_inputs(bands: Sequence[str]) -> list[str]:
    """Inputs of the update model, in the order of the update test."""
    return [*(f"new_{b}" for b in bands), *(f"old_{b}" for b in bands), *(f"old_{s}" for s in STRUCTURE_COLUMNS)]


__all__ = [
    "CELL_AREA_M2",
    "PREDICTOR_SETS",
    "feature_sets",
    "origin_features",
    "paired_embedding_bands",
    "predictor_columns",
    "survey_key",
    "update_inputs",
]
