"""Updating an old LiDAR map with embeddings: the test.

A landscape flown twice (the same box, so the same 40 m grid) gives a real
answer to "how should a LiDAR structure map be kept up to date?". The new
flight is the truth. Six ways to estimate the new structure are compared:

- ``persistence``: the old LiDAR, unchanged;
- ``lidar only``: a model given the old LiDAR structure alone, trained on the
  pairs of the other landscapes. It learns whatever the old structure
  predicts of the new one, differences between the surveys that depend on
  the structure included, and is the control for the embeddings in
  ``update``;
- ``embeddings``: a model from the new year's embeddings alone, as if there
  were no old LiDAR, trained on the new flight of the other landscapes;
- ``old-year model``: the same model trained on the old flight and old
  embeddings of the other landscapes, applied to the new embeddings. It asks
  whether a model trained in one year still works years later;
- ``hybrid``: the old LiDAR, except in cells whose embedding moved more than
  a threshold between the two years, which take the embeddings model. The
  move (``embedding_shift``) is, for AlphaEarth and for TESSERA, the length
  of the change over the mean length of the old and new vectors, averaged
  over the two sources, so that neither source's scale decides. The
  threshold is tuned on predictions of the training landscapes made out of
  fold (``HYBRID_INNER_FOLDS`` inner folds of whole clusters), over the whole
  range: from switching every cell to switching none;
- ``update``: one model given the old LiDAR structure and the embeddings of
  both years.

Models are trained on the other landscapes only: landscapes are split into
folds, whole clusters of nearby landscapes at a time
(``methods.validation.cluster_folds``), and the hybrid threshold is chosen
on the training landscapes. Scores
are given for all cells and separately for stable and changed cells, where a
cell has changed when its LiDAR cover moved by more than ``cover_change`` or
its height by more than ``height_change`` between the flights (thresholds
fixed before any score was computed).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..data.embeddings import EMBEDDING_PREFIXES
from ..data.landscapes import Landscape
from ..data.pairs import STRUCTURE_COLUMNS, load_pairs
from ..data.subsample import cap_per_landscape
from ..methods.models import make_regressor
from ..methods.predictors import paired_embedding_bands, update_inputs
from ..methods.results import RESULT_COLUMNS, summarise
from ..methods.stats import subset_rows
from ..methods.validation import (
    CLUSTER_GAP_KM,
    FOLD_SEED,
    cluster_folds,
    cluster_record,
    landscape_clusters,
    landscape_order,
)

if TYPE_CHECKING:
    from ..base.runs import Run

COVER_CHANGE = 0.2
HEIGHT_CHANGE = 3.0
HYBRID_INNER_FOLDS = 4  # inner folds of the training landscapes on which the hybrid threshold is tuned
HYBRID_QUANTILES = np.round(np.arange(0.0, 1.0001, 0.01), 2)  # the thresholds tried, as quantiles of the move
STRATEGIES = ("persistence", "lidar only", "embeddings", "old-year model", "hybrid", "update")


def embedding_shift(table: pd.DataFrame) -> np.ndarray:
    """How far each cell's embedding moved between the two years, every source on its own scale.

    For each source of the table (AlphaEarth ``ae_``, TESSERA ``te_``) the
    length of the change, ``|new - old|``, over the mean length of the two
    vectors, ``(|old| + |new|) / 2``; then the mean over the sources. A plain
    distance over both sources ranks the cells as TESSERA alone, whose
    vectors are about 19 times longer than AlphaEarth's. The shift is
    computed per cell and fits nothing. A shift that is not finite (a source
    with a zero vector in both years) is a DataError: through the quantiles of
    the hybrid threshold it would silently make the hybrid persistence.
    """
    bands = paired_embedding_bands(table.columns)
    parts = []
    for prefix in EMBEDDING_PREFIXES:
        source = [b for b in bands if b.startswith(prefix)]
        if not source:
            continue
        old = table[[f"old_{b}" for b in source]].to_numpy(dtype=float)
        new = table[[f"new_{b}" for b in source]].to_numpy(dtype=float)
        length = (np.linalg.norm(old, axis=1) + np.linalg.norm(new, axis=1)) / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            parts.append(np.linalg.norm(new - old, axis=1) / length)
    if not parts:
        raise DataError("the embedding shift needs old_ and new_ AlphaEarth or TESSERA bands")
    shift = np.mean(parts, axis=0)
    bad = int((~np.isfinite(shift)).sum())
    if bad:
        raise DataError(f"the embedding shift is not finite in {bad} cell(s): an embedding of zero length in "
                        "both years, or a missing value")
    return np.asarray(shift)


def changed_cells(table: pd.DataFrame, cover_change: float = COVER_CHANGE,
                  height_change: float = HEIGHT_CHANGE) -> np.ndarray:
    cover = (table["new_cover"] - table["old_cover"]).abs().to_numpy() > cover_change
    height = (table["new_height"] - table["old_height"]).abs().to_numpy() > height_change
    return np.asarray(cover | height)


def _hybrid_threshold(train: pd.DataFrame, shift: np.ndarray, emb_pred: np.ndarray,
                      target: str) -> float:
    """The embedding-shift threshold that minimises the hybrid's error on the training cells.

    ``emb_pred`` are the embeddings model's predictions of those cells made
    out of fold (``_out_of_fold``). The candidates are minus infinity
    (switch every cell) and the quantiles 0 to 1 of ``shift`` in steps of
    0.01, the last one switching none; a cell switches when its move is above
    the threshold, and a tie goes to the first candidate.
    """
    truth, old = train[f"new_{target}"].to_numpy(), train[f"old_{target}"].to_numpy()
    best, best_error = np.inf, np.inf
    for threshold in (-np.inf, *(float(np.quantile(shift, q)) for q in HYBRID_QUANTILES)):
        guess = np.where(shift > threshold, emb_pred, old)
        error = float(np.sqrt(np.mean((guess - truth) ** 2)))
        if error < best_error:
            best, best_error = threshold, error
    return best


def _out_of_fold(kind: str, train: pd.DataFrame, columns: Sequence[str], target: str, seed: int,
                 clusters: Mapping[str, Any] | None) -> np.ndarray:
    """Predictions of the embeddings model for every training cell, each by a fit that did not see its landscape.

    The training landscapes are dealt into ``HYBRID_INNER_FOLDS`` inner folds
    of whole clusters (``cluster_folds``), fewer when there are fewer
    clusters; with a single cluster no prediction can be made out of fold, a
    DataError.
    """
    names = landscape_order(train)
    units = len({clusters[n] for n in names}) if clusters is not None else len(names)
    if units < 2:
        raise DataError("the hybrid threshold is tuned out of fold: the training set needs at least two "
                        "landscapes, or clusters of landscapes")
    inner = cluster_folds(names, min(HYBRID_INNER_FOLDS, units), seed, clusters)
    fold = train["landscape"].map(inner).to_numpy()
    predicted = np.empty(len(train))
    for f in sorted(set(fold)):
        mine = fold == f
        model = make_regressor(kind).fit(train.loc[~mine, list(columns)].to_numpy(),
                                         train.loc[~mine, f"new_{target}"].to_numpy())
        predicted[mine] = model.predict(train.loc[mine, list(columns)].to_numpy())
    return predicted


def update_test(
    tables: Sequence[pd.DataFrame],
    *,
    kind: str = "trees",
    folds: int = 5,
    targets: Sequence[str] = ("cover", "height", "shrub"),
    max_train_cells: int | None = 6000,
    seed: int = FOLD_SEED,
    log: Callable[[str], None] | None = None,
    held_out: list[pd.DataFrame] | None = None,
    clusters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Score the strategies on paired tables (one per landscape, see ``paired_table``).

    With ``held_out`` (an empty list), every held-out cell is appended to it, one
    frame per fold: landscape, the cell of the new flight, the old and new
    LiDAR value of each target and the prediction of each strategy, and with
    ``clusters`` the cluster of its landscape. ``clusters`` (the cluster of
    each landscape, ``methods.validation.landscape_clusters``) makes the folds
    deal whole clusters; without it every landscape is its own cluster.
    """
    data = pd.concat(tables, ignore_index=True)
    names = landscape_order(data)
    if len(names) < folds:
        raise DataError(f"the update test needs at least {folds} paired landscapes")
    features = paired_embedding_bands(data.columns)
    new_x = [f"new_{c}" for c in features]
    old_x = [f"old_{c}" for c in features]
    lidar_x = [f"old_{c}" for c in STRUCTURE_COLUMNS]
    update_x = update_inputs(features)
    fold_of = cluster_folds(names, folds, seed, clusters)
    shift_all = embedding_shift(data)
    rows: list[dict[str, Any]] = []
    for fold in range(folds):
        test_names = [n for n in names if fold_of[n] == fold]
        train = cap_per_landscape(data[~data["landscape"].isin(test_names)], max_train_cells, seed=seed)
        test = data[data["landscape"].isin(test_names)]
        train_shift = shift_all[train.index.to_numpy()]
        test_shift = shift_all[test.index.to_numpy()]
        predictions: dict[str, dict[str, np.ndarray]] = {s: {} for s in STRATEGIES}
        switched: np.ndarray | None = None  # the hybrid's choice for cover, when cover is a target
        for target in targets:
            y = train[f"new_{target}"].to_numpy()
            emb_model = make_regressor(kind).fit(train[new_x].to_numpy(), y)
            upd_model = make_regressor(kind).fit(train[update_x].to_numpy(), y)
            lidar_model = make_regressor(kind).fit(train[lidar_x].to_numpy(), y)
            # trained in the old year, applied to the new year's embeddings
            old_model = make_regressor(kind).fit(train[old_x].to_numpy(), train[f"old_{target}"].to_numpy())
            emb_train = _out_of_fold(kind, train, new_x, target, seed, clusters)
            threshold = _hybrid_threshold(train, train_shift, emb_train, target)
            emb_test = emb_model.predict(test[new_x].to_numpy())
            predictions["persistence"][target] = test[f"old_{target}"].to_numpy()
            predictions["lidar only"][target] = lidar_model.predict(test[lidar_x].to_numpy())
            predictions["embeddings"][target] = emb_test
            predictions["old-year model"][target] = old_model.predict(test[new_x].to_numpy())
            predictions["hybrid"][target] = np.where(
                test_shift > threshold, emb_test, test[f"old_{target}"].to_numpy()
            )
            predictions["update"][target] = upd_model.predict(test[update_x].to_numpy())
            if target == "cover":
                switched = test_shift > threshold
        changed = changed_cells(test)
        if held_out is not None:
            ident = ["new_cell_id"] if "new_cell_id" in test.columns else ["row", "col"]
            frame = test[["landscape", *ident]].reset_index(drop=True)
            if clusters is not None:
                frame["cluster"] = frame["landscape"].map(clusters).to_numpy()
            for target in targets:
                frame[f"old_{target}"] = test[f"old_{target}"].to_numpy()
                frame[f"new_{target}"] = test[f"new_{target}"].to_numpy()
            extra = {f"{strategy} {target}": predicted[target]
                     for strategy, predicted in predictions.items() for target in targets}
            held_out.append(pd.concat([frame, pd.DataFrame(extra)], axis=1))
        for name in test_names:
            mask = (test["landscape"] == name).to_numpy()
            part = test[mask]
            for strategy, predicted in predictions.items():
                base = {"experiment": "update", "test": name, "predictors": strategy,
                        "model": kind, "k": len(names) - len(test_names)}
                rows += subset_rows(base, part, {t: p[mask] for t, p in predicted.items()},
                                    changed[mask], targets)
            base = {"experiment": "update", "test": name, "predictors": "cells", "model": kind,
                    "k": len(names) - len(test_names), "low": np.nan, "high": np.nan}
            rows.append({**base, "target": "changed", "metric": "share",
                         "value": float(changed[mask].mean())})
            if switched is not None:
                rows.append({**base, "target": "switched to embeddings", "metric": "share",
                             "value": float(switched[mask].mean())})
            rows.append({**base, "target": "changed", "metric": "shift_spearman",
                         "value": float(pd.Series(test_shift[mask]).corr(
                             pd.Series(changed[mask].astype(float)), method="spearman"))})
        if log:
            log(f"update: fold {fold + 1} of {folds} done")
    frame = pd.DataFrame(rows)
    return frame[list(RESULT_COLUMNS)]


def run_update(
    registry: dict[str, Landscape],
    data_root: str | Path,
    suffix: str,
    run: Run,
    *,
    kind: str,
    folds: int,
    targets: Sequence[str],
    save_cells: bool,
    log: Callable[[str], None],
    cluster_km: float = CLUSTER_GAP_KM,
) -> pd.DataFrame:
    """``sfe evaluate update``: the update test on every pair, written to the run's folder.

    Writes ``results.csv``, ``summary.txt`` and, with ``save_cells``, every
    held-out cell's predictions in ``cells.parquet``, each registered with ``run``.
    The folds deal clusters of pairs whose boxes lie closer than ``cluster_km``
    km; the clusters are returned in ``attrs["clusters"]`` of the result
    (``cluster_record``), for the manifest.
    """
    tables = load_pairs(registry, data_root, suffix)
    log(f"{len(tables)} paired landscape(s), {sum(len(t) for t in tables)} cells")
    names = [str(table["landscape"].iloc[0]) for table in tables]
    clusters = landscape_clusters([registry[name] for name in names], cluster_km)
    log(f"{len(set(clusters.values()))} cluster(s) of pairs closer than {cluster_km:g} km")
    cells: list[pd.DataFrame] | None = [] if save_cells else None
    results = update_test(tables, kind=kind, folds=folds, targets=targets, log=log, held_out=cells,
                          clusters=clusters)
    results.to_csv(run.path("results.csv"), index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_parquet(run.path("cells.parquet"), index=False)
    lines = []
    # k (training landscapes) differs between folds of unequal size: the summary
    # pivots on predictors and model only, results.csv keeps k
    by_strategy = results.assign(k=np.nan)
    for metric, title in (("rmse", "Error of the new structure (RMSE)"),
                          ("exact", "Cover groups exactly right"),
                          ("share", "Share of cells")):
        if not (results["metric"] == metric).any():
            continue  # no cover-group score when cover is not a target
        table = summarise(by_strategy, "update", metric)
        lines += [title, table.round(3).to_string(), ""]
    run.path("summary.txt").write_text("\n".join(lines), encoding="utf-8")
    results.attrs["clusters"] = cluster_record(clusters, cluster_km)
    return results


__all__ = [
    "COVER_CHANGE",
    "HEIGHT_CHANGE",
    "HYBRID_INNER_FOLDS",
    "HYBRID_QUANTILES",
    "STRATEGIES",
    "changed_cells",
    "embedding_shift",
    "run_update",
    "update_test",
]
