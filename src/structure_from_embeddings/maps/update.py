"""Keep an old LiDAR map current with the embeddings of a later year.

The trajectory test (``experiments.trajectory``) showed that the old LiDAR
structure plus the embeddings of the old flight year and of the map year
predict the new structure far better than the old map left as it was. This
module turns that ``update`` strategy into a product:

- ``train_update_model`` fits it on landscapes flown twice (``load_pairs``);
- ``unseen_pair_test`` tests it the way ``maps.test`` tests a structure
  model: each landscape flown twice is predicted by an update model of the
  same kind, cap and seed trained on the pairs outside its cluster of
  nearby pairs (boxes closer than 5 km) and more than 500 m away, and scored
  against its new flight beside the old map left
  unchanged. The record travels in the model file (``save_update_model``);
  under three pairs there is none, and the model is still usable;
- ``update_landscape`` applies it to any built landscape, for any later year
  with embeddings, and writes cover, height and shrub layer as a GeoTIFF on
  the landscape's grid, with a JSON sidecar naming the survey year, the
  embedding year, the training pairs, whether the interval is an
  extrapolation of theirs, the model's test (or that it has none) and the
  limits (``maps.limits.update_limits``), which the GeoTIFF tags repeat.

The grid of a landscape is that of its 2 m mosaics or, for a landscape built
from a provider's points that kept none, the grid of its ``build.json``: the
update needs nothing but the landscape's table, its grid and the embeddings
of the map year, so it works wherever a landscape was built.

A cell is mapped only where the survey has enough returns and both the
survey year and the map year have embeddings. TESSERA has gaps in early
years: 17% of the Navarra cells (up to 90% in some landscapes) have no 2017
value, and those cells were also left out of the update and trajectory tests.

The model learns the change seen between the training flights (in Navarra,
seven years). A map for a much shorter or longer interval is an
extrapolation; the sidecar says so (``extrapolation``, from the interval
alone: nothing flags novel vegetation).

Every map is expressed on the scale of the later survey of the training
pairs, including the offset between their two surveys in stable cells (in
the Navarra pairs about +0.055 cover, from the first-return definition and
the sensors); ``WARNING`` says so in every sidecar.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import ConfigError, DataError
from ..base.files import atomic_path, write_text_atomic
from ..base.jobs import current
from ..data.attribution import embedding_record
from ..data.landscapes import Landscape
from ..data.pairs import STRUCTURE_COLUMNS
from ..data.subsample import cap_per_landscape
from ..data.tables import require_table
from ..data.targets import CONTINUOUS_TARGETS, derive_targets
from ..methods.models import make_regressor
from ..methods.predictors import paired_embedding_bands, update_inputs
from ..methods.stats import BLOCK_BOOTSTRAP_REPS, BLOCK_BOOTSTRAP_SEED
from ..methods.validation import CLUSTER_GAP_KM, cluster_record, landscape_clusters
from .geotiff import NODATA, write_band_raster
from .limits import UPDATE_KIND, limit_tags, update_limits
from .test import (
    BLOCK_M,
    BUFFER_M,
    FEW_LANDSCAPES,
    GROUPED_FOLDS,
    LEAVE_ONE_OUT_MAX,
    MIN_LANDSCAPES,
    box_distance_m,
    fold_groups,
    landscape_scores,
)

UPDATE_FORMAT = 2
WARNING = (
    "The old LiDAR survey updated with satellite embeddings of a later year by a model trained on "
    "landscapes flown twice elsewhere. Not validated at this location; no field data. "
    "The map is on the scale of the training pairs' later survey: the offset between their two surveys in "
    "stable vegetation (sensor, return definition) is carried into every map, not only real change."
)
TEST_SCHEMA = 1
TEST_DESIGN = ("unseen pairs: each landscape flown twice predicted by an update model trained on the pairs outside "
               "its cluster (boxes closer than {cluster:g} km) and more than {buffer:g} m away, against its new "
               "flight")
FEW_PAIRS = "few landscapes flown twice: wide ranges"
UNTESTED_UPDATE = ("This update model has no unseen-pair test: its error here is unknown (train it with sfe map "
                   "train-update --test unseen).")
UNTESTABLE_UPDATE = "This update model has no unseen-pair test: its error here is unknown. The test could not be made: "
MAPPED_SHARE = 0.9  # fewer cells mapped than this share of the survey's is named in a warning
TEST_KEYS = ("kind", "design", "folds", "landscapes", "cells", "intervals_years", "model", "date", "r2", "rmse",
             "bias", "persistence", "warnings")
METRICS = ("r2", "rmse", "bias")


@dataclass(frozen=True)
class UpdateModel:
    """Fitted update models for cover, height and shrub layer."""

    kind: str
    bands: tuple[str, ...]
    models: dict[str, Any]
    pairs: tuple[str, ...]
    cells: int
    intervals: tuple[int, ...]
    created: str
    version: str


def train_update_model(
    tables: Sequence[pd.DataFrame],
    *,
    kind: str = "trees",
    max_train_cells: int | None = 6000,
    intervals: Sequence[int] = (),
    seed: int = 1977,
    log: Callable[[str], None] = print,
) -> UpdateModel:
    """Fit the update strategy on paired tables (``update.load_pairs``)."""
    from .. import __version__  # noqa: PLC0415

    if not tables:
        raise DataError("no paired landscape to train on")
    data = cap_per_landscape(pd.concat(tables, ignore_index=True), max_train_cells, seed=seed)
    bands = tuple(paired_embedding_bands(data.columns))
    if not bands:
        raise DataError("the paired tables have no embedding columns")
    x = data[update_inputs(bands)].to_numpy()
    log(f"training the {kind} update model on {len(data)} cells from {data['landscape'].nunique()} pair(s)")
    models = {t: make_regressor(kind).fit(x, data[f"new_{t}"].to_numpy()) for t in CONTINUOUS_TARGETS}
    return UpdateModel(kind=kind, bands=bands, models=models, pairs=tuple(dict.fromkeys(data["landscape"])),
                       cells=int(len(data)), intervals=tuple(sorted(set(intervals))),
                       created=datetime.now(UTC).isoformat(timespec="seconds"), version=__version__)


def _range(values: Sequence[float]) -> dict[str, float | None]:
    """Minimum, median and maximum of the finite values (None for each when there is none)."""
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return {"min": None, "median": None, "max": None}
    return {"min": min(finite), "median": float(np.median(finite)), "max": max(finite)}


def _flights(table: pd.DataFrame, bands: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A paired table as ``updated_structure`` reads a landscape: the old flight with its embeddings, the new ones."""
    old = table[[f"old_{c}" for c in [*STRUCTURE_COLUMNS, *bands]]].set_axis([*STRUCTURE_COLUMNS, *bands], axis=1)
    new = table[[f"new_{b}" for b in bands]].set_axis(list(bands), axis=1)
    return old.reset_index(drop=True), new.reset_index(drop=True)


def unseen_pair_test(
    tables: Sequence[pd.DataFrame],
    pairs: Sequence[Landscape],
    *,
    kind: str = "trees",
    max_train_cells: int | None = 6000,
    intervals: Sequence[int] = (),
    seed: int = 1977,
    n_boot: int = BLOCK_BOOTSTRAP_REPS,
    progress: Callable[[int, int, str], None] = lambda done, total, message: None,
    cluster_km: float = CLUSTER_GAP_KM,
) -> dict[str, Any]:
    """The test record of an update model trained on ``tables`` (``load_pairs``), with each cluster left out in turn.

    ``pairs`` are the landscapes of the new flights, named as the tables'
    ``landscape``. Their boxes make the clusters of nearby pairs (closer than
    ``cluster_km`` km, ``methods.validation.landscape_clusters``): a cluster is
    tested at a time (``maps.test.fold_groups`` over clusters), and its model
    trains on the pairs of the other clusters whose boxes lie more than
    ``BUFFER_M`` from a tested one. With every pair its own cluster this is
    leaving each pair out. Each tested pair gets the scores of the update and
    of the old map left unchanged (``persistence``) against its new flight,
    with block-bootstrap intervals; the record holds their ranges over pairs
    and the clusters. DataError under ``MIN_LANDSCAPES`` pairs, when the pairs
    form one cluster (naming the gap and the pairs) and when no pair can be
    tested.
    """
    by_name = {str(t["landscape"].iloc[0]): t for t in tables}
    landscapes = [ls for ls in pairs if ls.name in by_name]
    if len(landscapes) < MIN_LANDSCAPES:
        raise DataError(f"{len(landscapes)} landscapes flown twice: the update model can be trained but not tested "
                        f"(the test needs {MIN_LANDSCAPES})")
    clusters = landscape_clusters(landscapes, cluster_km)
    names = [ls.name for ls in landscapes]
    boxes = {ls.name: ls.bbox for ls in landscapes}
    units = list(dict.fromkeys(clusters[name] for name in names))
    if len(units) == 1:
        raise DataError(f"the {len(names)} landscapes flown twice form one cluster of pairs closer than "
                        f"{cluster_km:g} km ({', '.join(names)}): the test holds a whole cluster out, so none can be "
                        f"tested; add pairs farther than {cluster_km:g} km from these, or give a smaller --cluster-km "
                        "(0: each pair alone)")
    plan = []
    for tested_units in fold_groups(units):
        tested = [n for n in names if clusters[n] in set(tested_units)]
        plan.append((tested, [n for n in names if n not in tested
                              and all(box_distance_m(boxes[n], boxes[t]) > BUFFER_M for t in tested)]))
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, (tested, training) in enumerate(plan):
        progress(index, len(plan), f"fold {index + 1} of {len(plan)}: {', '.join(tested)}")
        if not training:
            warnings.append(f"{', '.join(tested)}: every other pair is in its cluster or within {BUFFER_M:g} m; "
                            "not tested")
            continue
        model = train_update_model([by_name[name] for name in training], kind=kind, max_train_cells=max_train_cells,
                                   seed=seed, log=lambda _text: None)
        for name in tested:
            table = by_name[name].reset_index(drop=True)
            old, new = _flights(table, model.bands)
            updated = updated_structure(model, old, new)
            valid = np.isfinite(updated[list(CONTINUOUS_TARGETS)].to_numpy()).all(axis=1)
            part = pd.DataFrame({target: table[f"new_{target}"].to_numpy(float) for target in CONTINUOUS_TARGETS})
            part["x_center"] = (table["col"].to_numpy(float) + 0.5) * 40.0  # the 40 m grid of the old flight
            part["y_center"] = -(table["row"].to_numpy(float) + 0.5) * 40.0
            part = part[valid].reset_index(drop=True)
            guess = {target: updated[target].to_numpy(float)[valid] for target in CONTINUOUS_TARGETS}
            kept = {target: table[f"old_{target}"].to_numpy(float)[valid] for target in CONTINUOUS_TARGETS}
            rows.append({"landscape": name, "cells": int(valid.sum()), "trained_on": list(training),
                         "left_out_within_buffer": [n for n in by_name if n not in training and n not in tested],
                         "scores": landscape_scores(part, guess, n_boot=n_boot),
                         "persistence": landscape_scores(part, kept, n_boot=n_boot)})
    progress(len(plan), len(plan), "scores")
    if not rows:
        raise DataError(f"no landscape flown twice could be tested: in every fold the other pairs are in the cluster "
                        f"left out or within {BUFFER_M:g} m of it; add pairs farther than {BUFFER_M:g} m from these")
    if len(landscapes) < FEW_LANDSCAPES:
        warnings.insert(0, FEW_PAIRS)

    def ranges(key: str) -> dict[str, dict[str, dict[str, float | None]]]:
        return {metric: {target: _range([r[key][target][metric]["value"] for r in rows])
                         for target in CONTINUOUS_TARGETS} for metric in METRICS}

    update, persistence = ranges("scores"), ranges("persistence")
    return {
        "schema": TEST_SCHEMA,
        "kind": UPDATE_KIND,
        "design": TEST_DESIGN.format(buffer=BUFFER_M, cluster=cluster_km),
        "folds": (("leave one pair out" if len(units) == len(names) else "leave one cluster of pairs out")
                  if len(units) <= LEAVE_ONE_OUT_MAX else f"{GROUPED_FOLDS} folds of whole clusters of pairs"),
        **cluster_record(clusters, cluster_km),
        "buffer_m": BUFFER_M,
        "block_m": BLOCK_M,
        "bootstrap": {"replicates": n_boot, "seed": BLOCK_BOOTSTRAP_SEED, "level": 0.95},
        "model": {"kind": kind, "max_train_cells": max_train_cells, "seed": seed},
        "landscapes": [r["landscape"] for r in rows],
        "cells": int(sum(r["cells"] for r in rows)),
        "intervals_years": sorted(set(int(i) for i in intervals)),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        **update,
        "persistence": persistence,
        "per_landscape": rows,
        "warnings": warnings,
    }


def update_evidence(test: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The block of an update model's test copied into the sidecar of its maps: the ranges, without the pairs' rows."""
    return None if not test else {key: test.get(key) for key in TEST_KEYS}


def untested_update(untested_reason: str | None = None) -> str:
    """The line of an update model without a test: why the test could not be made, when its file says so."""
    return UNTESTABLE_UPDATE + untested_reason if untested_reason else UNTESTED_UPDATE


def update_test_lines(test: Mapping[str, Any] | None, untested_reason: str | None = None) -> list[str]:
    """Short lines of an update model's test for the messages: pairs, and the RMSE of each target beside the old map.

    Without a test, the one line ``untested_update`` (``untested_reason`` from
    ``load_update_record``).
    """
    if not test:
        return [untested_update(untested_reason)]

    def span(values: Mapping[str, Any] | None, digits: int) -> str:
        if not values or values.get("min") is None:
            return "unknown"
        return f"{values['min']:.{digits}f} to {values['max']:.{digits}f}"

    kept = test.get("persistence") or {}
    lines = [f"unseen-pair test on {len(test.get('landscapes') or [])} landscapes flown twice ({test.get('folds', '')})"]
    for target, unit in (("height", " m"), ("cover", ""), ("shrub", "")):
        lines.append(f"{target}: RMSE {span((test.get('rmse') or {}).get(target), 2)}{unit}; the old map unchanged "
                     f"{span((kept.get('rmse') or {}).get(target), 2)}{unit}")
    return lines


def save_update_model(model: UpdateModel, path: str | Path, *, test: Mapping[str, Any] | None = None,
                      untested_reason: str | None = None) -> Path:
    """Write the model file; ``test`` (``unseen_pair_test``) goes in with it, so that it travels with the model.

    Without a test, ``untested_reason`` (why ``unseen_pair_test`` could not
    make one) goes in instead, for the maps made with the model.
    """
    import joblib  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"format": UPDATE_FORMAT, "model": model}
    if test is not None:
        payload["test"] = dict(test)
    elif untested_reason:
        payload["untested_reason"] = str(untested_reason)
    with atomic_path(path) as part:
        joblib.dump(payload, str(part), compress=3)
    return path


def load_update(path: str | Path) -> tuple[UpdateModel, dict[str, Any] | None]:
    """The model of a file written by ``save_update_model`` and its test (None when it has none).

    A pickle: load only your own files.
    """
    model, test, _reason = load_update_record(path)
    return model, test


def load_update_record(path: str | Path) -> tuple[UpdateModel, dict[str, Any] | None, str | None]:
    """The model of a file written by ``save_update_model``, its test and why it has none (None for each absent).

    A pickle: load only your own files.
    """
    import joblib  # noqa: PLC0415

    path = Path(path)
    if not path.is_file():
        raise DataError(f"model file not found: {path}")
    try:
        payload = joblib.load(path)
    except (ImportError, AttributeError) as exc:  # ModuleNotFoundError is an ImportError
        raise ConfigError(f"{path} was written by an earlier version of structure-from-embeddings "
                          "(model-file format 1): train it again with sfe map train-update") from exc
    except Exception as exc:  # noqa: BLE001 - any unreadable file is a data error
        raise DataError(f"{path} is not a readable model file: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != UPDATE_FORMAT:
        raise ConfigError(f"{path} was not written by this version of structure-from-embeddings: train it again "
                          "with sfe map train-update")
    model = payload.get("model")
    if not isinstance(model, UpdateModel):
        raise ConfigError(f"{path} does not hold an update model")
    test = payload.get("test")
    reason = payload.get("untested_reason")
    return model, test if isinstance(test, dict) else None, reason if isinstance(reason, str) else None


def load_update_model(path: str | Path) -> UpdateModel:
    """Read a model written by ``save_update_model`` (a pickle: load only your own files)."""
    return load_update(path)[0]


def updated_structure(model: UpdateModel, old: pd.DataFrame, new_embeddings: pd.DataFrame) -> pd.DataFrame:
    """Cover, height and shrub layer for the map year; NaN where an input is missing.

    ``old`` is the landscape's table with derived targets (its embedding
    columns are those of the flight year); ``new_embeddings`` has the same
    rows, in order, with the embeddings of the map year.
    """
    missing = [b for b in model.bands if b not in old.columns or b not in new_embeddings.columns]
    missing += [s for s in STRUCTURE_COLUMNS if s not in old.columns]
    if missing:
        raise DataError(f"inputs lack {len(missing)} column(s) the model needs, e.g. {missing[0]}")
    x = np.hstack([new_embeddings[list(model.bands)].to_numpy(float), old[list(model.bands)].to_numpy(float),
                   old[list(STRUCTURE_COLUMNS)].to_numpy(float)])
    valid = np.isfinite(x).all(axis=1)
    out = pd.DataFrame(np.nan, index=old.index, columns=list(CONTINUOUS_TARGETS))
    if valid.any():
        for target in CONTINUOUS_TARGETS:
            out.loc[valid, target] = model.models[target].predict(x[valid])
    out["cover"] = out["cover"].clip(0.0, 1.0)
    out["height"] = out["height"].clip(lower=0.0)
    out["shrub"] = out["shrub"].clip(lower=0.0)
    return out


def built_grid(landscape: Landscape, data_root: str | Path) -> tuple[float, float, int, int]:
    """Left, top, rows and columns of a built landscape's 40 m grid: its 2 m mosaics, else its ``build.json``.

    A landscape built from a provider's points keeps the mosaics only when
    asked to; its build record always holds the grid its table was made on.
    """
    from ..base.files import read_json  # noqa: PLC0415
    from ..data.point_targets import BUILD_FILE  # noqa: PLC0415
    from ..geo.grid import CELL_SIZE_M  # noqa: PLC0415
    from ..geo.rasters import read_grid, surfaces_exist  # noqa: PLC0415

    folder = landscape.directory(data_root)
    if surfaces_exist(folder):
        return read_grid(folder)
    grid = (read_json(folder / BUILD_FILE) or {}).get("grid")
    if not isinstance(grid, Mapping) or not all(isinstance(grid.get(k), (int, float)) for k in ("left", "top", "rows",
                                                                                                 "cols")):
        raise DataError(f"{landscape.name}: no grid in {folder}: neither its 2 m mosaics nor a {BUILD_FILE} with "
                        "its grid; build it again with sfe data build")
    if float(grid.get("cell_m", CELL_SIZE_M)) != CELL_SIZE_M:
        raise DataError(f"{landscape.name}: its grid has cells of {grid['cell_m']} m; the update maps {CELL_SIZE_M:g} m "
                        "cells")
    return float(grid["left"]), float(grid["top"]), int(grid["rows"]), int(grid["cols"])


def _year_embeddings(landscape: Landscape, data_root: str | Path, year: int, cells: pd.DataFrame,
                     bands: Sequence[str], grid: tuple[float, float, int, int],
                     log: Callable[[str], None]) -> pd.DataFrame:
    """The map year's embeddings of the model's bands for the table's cells: from ``yearly_40m.parquet`` or read.

    The stored columns ``y<year>_<band>`` are taken by name, in any order. A
    stored year without every band of the model is a DataError naming the
    missing bands; a year the table does not hold is read.
    """
    from ..base.constants import EMBEDDING_YEARS  # noqa: PLC0415
    from ..data.embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS, read_year  # noqa: PLC0415
    from ..data.yearly import YEARLY_TABLE  # noqa: PLC0415
    from ..geo.grid import CELL_SIZE_M, cell_stats, embedding_grid  # noqa: PLC0415

    yearly = landscape.directory(data_root) / YEARLY_TABLE
    if yearly.is_file():
        stored = pd.read_parquet(yearly)
        prefix = f"y{year}_"
        have = {c[len(prefix):]: c for c in stored.columns if c.startswith(prefix)}
        if have:
            missing = [band for band in bands if band not in have]
            if missing:
                raise DataError(f"{landscape.name}: {yearly} holds {year} without {len(missing)} band(s) of the "
                                f"model: {', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''}")
            wanted = [have[band] for band in bands]
            joined = cells[["cell_id"]].merge(stored[["cell_id", *wanted]], on="cell_id", how="left")
            log(f"{landscape.name}: embeddings {year} from {YEARLY_TABLE}")
            return joined[wanted].set_axis(list(bands), axis=1)
    if year not in EMBEDDING_YEARS:
        raise DataError(f"no embeddings for {year}")
    left, top, n_rows, n_cols = grid
    transform, height, width, bounds, factor = embedding_grid(left, top, n_rows, n_cols, CELL_SIZE_M)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    ae, te = read_year(landscape, year, bounds, transform, height, width, 2, log)
    values = np.hstack([cell_stats(ae, rows, cols, factor)[0], cell_stats(te, rows, cols, factor)[0]])
    log(f"{landscape.name}: embeddings {year} read")
    return pd.DataFrame(values, columns=[*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS])


def update_landscape(
    model: UpdateModel,
    landscape: Landscape,
    data_root: str | Path,
    year: int,
    output: str | Path,
    *,
    test: Mapping[str, Any] | None = None,
    model_file: str | None = None,
    log: Callable[[str], None] = print,
    untested_reason: str | None = None,
) -> Path:
    """Write the updated map of a landscape flown once, for ``year``.

    ``test`` is the update model's unseen-pair test (``load_update_record``;
    None when it has none), ``untested_reason`` why it has none (the sidecar
    keeps it when given), ``model_file`` the path the sidecar names.
    """
    from rasterio.transform import Affine  # noqa: PLC0415

    from ..base.constants import EMBEDDING_YEARS  # noqa: PLC0415
    from ..geo.grid import CELL_SIZE_M  # noqa: PLC0415

    if year < landscape.year:
        raise ConfigError(f"Year {year} is before the LiDAR year {landscape.year} of {landscape.name}: the update "
                          "model only moves a map forward")
    if year not in EMBEDDING_YEARS:
        years = list(EMBEDDING_YEARS)
        raise ConfigError(f"Year {year} has no embeddings; available: {years[0]}-{years[-1]}")
    lacking = [target for target in CONTINUOUS_TARGETS if target not in model.models]
    if lacking:
        held = ", ".join(sorted(model.models)) or "none"
        raise DataError(f"The update model has no model for {', '.join(lacking)}: an updated map needs "
                        f"{', '.join(CONTINUOUS_TARGETS)} (it has {held}); train it again with sfe map train-update")
    job = current()
    job.progress("update map", 0, 3, f"{landscape.name}: the LiDAR map of {landscape.year}")
    path = require_table(landscape, data_root, "main")
    raw = pd.read_csv(path)
    # cells without enough returns or without the survey year's embeddings are dropped here
    old = derive_targets(raw, landscape.min_returns).reset_index(drop=True)
    left, top, n_rows, n_cols = built_grid(landscape, data_root)
    job.progress("update map", 1, 3, f"{len(old)} cells: the embeddings of {year}")
    new = _year_embeddings(landscape, data_root, year, old, model.bands, (left, top, n_rows, n_cols), log)
    job.progress("update map", 2, 3, "the update model")
    predicted = updated_structure(model, old, new)
    mapped = int(np.isfinite(predicted["cover"]).sum())
    warnings: list[str] = []
    if mapped < MAPPED_SHARE * len(raw):
        text = (f"{landscape.name}: only {mapped} of {len(raw)} cells mapped; the others lack returns or "
                f"embeddings of {landscape.year} or {year} (TESSERA has gaps in early years)")
        log(text)
        warnings.append(text)
    gap = year - landscape.year
    extrapolation = bool(model.intervals) and not (min(model.intervals) <= gap <= max(model.intervals))
    limits = update_limits(test, survey=landscape.year, year=year, pairs=len(model.pairs), intervals=model.intervals,
                           extrapolation=extrapolation)
    rows, cols = old["row"].to_numpy(), old["col"].to_numpy()
    grids = {}
    for band in CONTINUOUS_TARGETS:
        grid = np.full((n_rows, n_cols), NODATA, dtype=np.float32)
        values = predicted[band].to_numpy(dtype=float)
        grid[rows, cols] = np.where(np.isfinite(values), values, NODATA)
        grids[band] = grid
    output = write_band_raster(grids, output, transform=Affine(CELL_SIZE_M, 0.0, left, 0.0, -CELL_SIZE_M, top),
                               crs=landscape.crs, tags=limit_tags(limits))
    sidecar = {
        "warning": WARNING,
        "landscape": landscape.name,
        "survey_year": landscape.year,
        "embedding_year": year,
        "years_since_survey": gap,
        "crs": landscape.crs,
        "cell_size_m": CELL_SIZE_M,
        "model": model.kind,
        "model_trained": model.created,
        "training_pairs": list(model.pairs),
        "training_cells": model.cells,
        "training_intervals_years": list(model.intervals),
        "extrapolation": extrapolation,
        "bands": {"cover": "canopy cover above 2 m, 0-1", "height": "canopy height, m",
                  "shrub": "shrub-layer density 0.5-2 m (unreliable under canopy)"},
        "cells_in_survey": int(len(raw)),
        "cells_predicted": mapped,
        "year": year,
        "model_file": model_file,
        "embeddings": embedding_record(model.bands),
        "limits": limits,
        "test": update_evidence(test),
        **({"untested_reason": untested_reason} if untested_reason and not test else {}),
        "warnings": warnings,
    }
    write_text_atomic(output.with_suffix(".json"), json.dumps(sidecar, indent=2))
    job.progress("update map", 3, 3, "written")
    log(f"wrote {output}")
    return output


__all__ = [
    "FEW_PAIRS",
    "MAPPED_SHARE",
    "TEST_DESIGN",
    "UNTESTABLE_UPDATE",
    "UNTESTED_UPDATE",
    "UpdateModel",
    "built_grid",
    "load_update",
    "load_update_model",
    "load_update_record",
    "save_update_model",
    "update_evidence",
    "update_test_lines",
    "train_update_model",
    "unseen_pair_test",
    "untested_update",
    "update_landscape",
    "updated_structure",
]
