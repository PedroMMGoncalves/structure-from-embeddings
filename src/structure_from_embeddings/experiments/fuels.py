"""Prometheus fuel types from LiDAR, and whether the embeddings predict them.

The seven Prometheus fuel types are those used by fire services in Portugal
and Spain:

1. grass;
2. low shrubs (0.3-0.6 m);
3. medium shrubs (0.6-2 m);
4. high shrubs (2-4 m);
5. forest without understory;
6. forest with understory clear of the crowns;
7. forest with vertical continuity (understory reaching the crowns).

``lidar.fuelstrata.prometheus_types`` applies the LiDAR decision rules of García-Cimarras,
Manzanera and Valbuena (2023, Croatian Journal of Forest Engineering 44(1),
doi:10.5552/crojfe.2023.1689), written for 20 and 40 m cells:

- more than 60% of the returns below 0.3 m (ground returns included): grass;
- canopy cover (first returns above 4 m) below 50%: the stratum with most
  returns (above 4 m: the next one) gives grass or a shrub type;
- canopy cover of 50% or more: the most populated strata below 4 m give the
  understory; shrubs from 0.6 to 4 m under crowns no higher than 12 m count as
  vertical continuity.

The fuel types are LiDAR-derived, as every other target here; there is no
field data. ``fuel_test`` asks whether the frozen embeddings predict them in a
landscape never seen in training.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..data.embeddings import embedding_columns
from ..data.fuels import FUEL_TABLE
from ..data.landscapes import Landscape
from ..data.loading import load_landscapes
from ..data.tables import TABLES
from ..lidar.fuelstrata import DEFAULT_READING, FUEL_GROUPS, FUEL_TYPES
from ..methods.stats import MIN_SUBSET_CELLS
from ..methods.validation import BUFFER_M, drop_near

if TYPE_CHECKING:
    from ..base.runs import Run

MIN_TRAIN_CELLS = 20  # fewest training cells of a fuel type for it to be learned


def attach_fuels(data: pd.DataFrame, landscapes: Sequence[Landscape], data_root: str | Path,
                 reading: str = DEFAULT_READING) -> pd.DataFrame:
    """The analysis cells that have a fuel type, with the ``fuel_type`` column added.

    ``reading`` picks one reading of the rules (``READINGS``), the column
    ``fuel_type_<reading>`` of the fuel table; by default the documented
    vegetation reading. The table's own ``fuel_type`` alias is not read: the
    tables built so far store the ``first`` reading under it.
    """
    column = f"fuel_type_{reading}"
    parts = []
    for landscape in landscapes:
        path = landscape.directory(data_root) / FUEL_TABLE
        if path.is_file():
            parts.append(pd.read_csv(path, usecols=["cell_id", column]).rename(columns={column: "fuel_type"}))
    if not parts:
        raise DataError(f"no landscape has a fuel table; run `sfe {TABLES['fuels'].command}` first")
    fuels = pd.concat(parts, ignore_index=True)
    joined = data.merge(fuels, on="cell_id", how="inner")
    if joined.empty:
        raise DataError("no analysis cell matched a fuel-table cell")
    return joined


def _class_scores(base: dict[str, Any], target: str, truth: np.ndarray, guess: np.ndarray,
                  names: dict[int, str], prefix: str) -> list[dict[str, Any]]:
    rows = [{**base, "target": target, "metric": "exact", "value": float((guess == truth).mean())}]
    recalls = []
    for code, name in names.items():
        inside = truth == code
        if inside.sum() >= MIN_SUBSET_CELLS:
            recall = float((guess[inside] == code).mean())
            recalls.append(recall)
            label = f"{prefix}{code} {name}" if prefix else name
            rows.append({**base, "target": label, "metric": "recall", "value": recall})
            rows.append({**base, "target": label, "metric": "cells", "value": float(inside.sum())})
    rows.append({**base, "target": target, "metric": "balanced", "value": float(np.mean(recalls))})
    return rows


def _scores(base: dict[str, Any], truth: np.ndarray, guess: np.ndarray) -> list[dict[str, Any]]:
    """Scores of the seven fuel types, and of the same prediction read in ``FUEL_GROUPS``."""
    rows = _class_scores(base, "fuel type", truth, guess, FUEL_TYPES, "FT")
    for target, (mapping, names) in FUEL_GROUPS.items():
        lookup = np.zeros(max(FUEL_TYPES) + 1, np.int64)
        lookup[list(mapping)] = list(mapping.values())
        rows += _class_scores(base, target, lookup[truth.astype(int)], lookup[guess.astype(int)],
                              {k: f"{target}: {v}" for k, v in names.items()}, "")
    return rows


def fuel_test(
    data: pd.DataFrame,
    features: Sequence[str],
    kinds: Sequence[str] = ("trees",),
    *,
    max_train_cells: int | None = 6000,
    seed: int = 0,
    buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    confusion: list[pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Leave-one-landscape-out: fuel type from the embeddings, against two baselines.

    When ``confusion`` is a list, one frame per landscape and predictor is
    appended to it: cells counted by LiDAR type (``truth``) and predicted type
    (``guess``).

    - ``embeddings``: a classifier of the kind, trained on the fuel types;
    - ``via structure types``: the same kind predicts the six structure types,
      each mapped to the fuel type most common for it in the training cells;
    - ``majority``: the most common fuel type of the training cells.

    Fuel types with fewer than ``MIN_TRAIN_CELLS`` training cells are left out
    of training; they still count in the test. Training cells within
    ``buffer_m`` of a cell of the test landscape (on the ground; ``crs_of``) are
    left out before the cap.
    """
    from ..data.subsample import cap_per_landscape  # noqa: PLC0415
    from ..methods.models import make_classifier  # noqa: PLC0415
    from ..methods.results import RESULT_COLUMNS  # noqa: PLC0415

    names = list(dict.fromkeys(data["landscape"]))
    if len(names) < 2:
        raise DataError("the fuel test needs at least two landscapes")
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        started = time.time()
        apart = drop_near(data[data["landscape"] != name], data[data["landscape"] == name], buffer_m, crs_of)
        train = cap_per_landscape(apart, max_train_cells, seed=seed)
        # a type with a handful of training cells cannot be learned (nor split for early stopping)
        counts = train["fuel_type"].value_counts()
        train = train[train["fuel_type"].isin(counts.index[counts >= MIN_TRAIN_CELLS])]
        test = data[data["landscape"] == name]
        x_train, x_test = train[list(features)].to_numpy(), test[list(features)].to_numpy()
        truth = test["fuel_type"].to_numpy()
        k = len(names) - 1
        majority = int(train["fuel_type"].mode().iloc[0])
        guesses = [("majority", "none", np.full(len(test), majority))]
        usual = train.groupby("stype")["fuel_type"].agg(lambda s: int(s.mode().iloc[0]))
        for kind in kinds:
            guess = make_classifier(kind).fit(x_train, train["fuel_type"].to_numpy()).predict(x_test)
            guesses.append(("embeddings", kind, np.asarray(guess).astype(int)))
            stype = make_classifier(kind).fit(x_train, train["stype"].to_numpy()).predict(x_test)
            guesses.append(("via structure types", kind,
                            pd.Series(np.asarray(stype)).map(usual).fillna(majority).to_numpy(int)))
        for predictors, model, guess in guesses:
            rows += _scores({"experiment": "fuels", "test": name, "predictors": predictors, "model": model, "k": k},
                            truth, guess)
            if confusion is not None:
                pairs = pd.DataFrame({"truth": truth, "guess": guess})
                table = pairs.groupby(["truth", "guess"]).size().rename("cells").reset_index()
                confusion.append(table.assign(test=name, predictors=predictors, model=model))
        if log:
            log(f"fuels: {name} done ({i + 1} of {len(names)}, {time.time() - started:.0f} s)")
    frame = pd.DataFrame(rows)
    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[list(RESULT_COLUMNS)]


def run_fuels(
    landscapes: list[Landscape],
    data_root: str | Path,
    run: Run,
    *,
    kinds: Sequence[str],
    max_train_cells: int | None,
    reading: str,
    log: Callable[[str], None],
) -> pd.DataFrame:
    """``sfe evaluate fuels``: results, confusion and summary, written to the run's folder."""
    data = attach_fuels(load_landscapes(landscapes, data_root), landscapes, data_root, reading)
    log(f"{len(landscapes)} landscape(s), {len(data)} cells with a fuel type")
    confusion: list[pd.DataFrame] = []
    results = fuel_test(data, embedding_columns(data), kinds, max_train_cells=max_train_cells,
                        crs_of={ls.name: ls.crs for ls in landscapes}, log=log, confusion=confusion)
    results.to_csv(run.path("results.csv"), index=False)
    pd.concat(confusion, ignore_index=True).to_csv(run.path("confusion.csv"), index=False)
    summary = results.groupby(["predictors", "model", "target", "metric"])["value"].mean().unstack()
    run.path("summary.txt").write_text(summary.round(3).to_string(), encoding="utf-8")
    log(summary.round(3).to_string())
    return results


__all__ = ["MIN_TRAIN_CELLS", "attach_fuels", "fuel_test", "run_fuels"]
