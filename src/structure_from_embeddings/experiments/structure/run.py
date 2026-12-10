"""Run the structure experiments of ``sfe evaluate structure``: plan, load and run.

``plan.plan_structure`` checks the request before any table is read;
``run_structure`` loads the tables and runs the requested experiments, one
branch each, in the fixed ``BRANCH_ORDER``. It returns everything the command
writes (``StructureRun``):

- ``results``: every score in long format (``methods.results.RESULT_COLUMNS``);
- ``summary``: the headline tables (``headline.summary_text``);
- what the figures need: the held-out predictions of each landscape map, the
  learning curve and the layer skill;
- ``cells``: the held-out predictions of every model, one block per
  landscape and model (the format of ``cells.parquet``);
- the records of the manifest: inputs, configuration, seeds, fixed
  parameters and the models each experiment fitted.

The scores do not depend on the number of worker processes (``jobs``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...data.embeddings import embedding_columns
from ...data.landscapes import Landscape
from ...data.loading import load_landscapes
from ...data.tables import TABLES, table_inputs
from ...data.targets import type_summary
from ...methods.models import OUTPUT_COLUMNS
from ...methods.predictors import origin_features
from ..routing import kinds_for, map_kind, routing_record, seeds_record
from .calibration import calibration
from .classes import coarse_classes
from .curve import learning_curve
from .headline import summary_text
from .heldout import (
    compare_predictors,
    direct_height_map,
    transfer,
    unseen_landscape,
    within_landscape,
)
from .layers import layer_skill
from .plan import StructurePlan, plan_structure
from .reliability import reliability
from .scaling import scaling

# the slot of the scaling runs: every requested scaling experiment, in request order
SCALING = "scaling*"
# the order the branches run in, which is the row order of results.csv; it is
# neither the order of EXPERIMENTS nor that of the routing table
BRANCH_ORDER = (
    "within", "unseen", "transfer", "curve", "sources", "baselines", "features",
    "reliability", "classes", "calibration", SCALING, "landcover", "layers",
)
STRUCTURE_WARNING = "LiDAR-derived targets; no field validation"


@dataclass(frozen=True)
class LandscapeMap:
    """One landscape map: the LiDAR cells and the held-out prediction of the map model."""

    landscape: str
    experiment: str
    title: str
    prediction_label: str
    cells: pd.DataFrame
    predicted: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class StructureRun:
    """Everything a structure run writes (see the module docstring)."""

    results: pd.DataFrame
    summary: str
    types: pd.DataFrame
    maps: tuple[LandscapeMap, ...]
    curve: pd.DataFrame | None
    layers: pd.DataFrame | None
    cells: pd.DataFrame | None
    inputs: dict[str, Path]
    config: dict[str, Any]
    seeds: dict[str, Any]
    parameters: dict[str, Any]
    routing: dict[str, Any]


@dataclass
class _Branches:
    """The loaded tables and settings every branch reads, and what the branches add."""

    plan: StructurePlan
    data_root: str | Path
    data: pd.DataFrame
    full: pd.DataFrame
    pool_data: pd.DataFrame
    features: list[str]
    landscapes: list[Landscape]
    all_landscapes: list[Landscape]
    max_train_cells: int | None
    block_size_m: float
    buffer_m: float
    n_boot: int
    jobs: int
    log: Callable[[str], None]
    frames: list[pd.DataFrame] = field(default_factory=list)
    maps: list[LandscapeMap] = field(default_factory=list)
    cells: list[pd.DataFrame] = field(default_factory=list)
    curve: pd.DataFrame | None = None
    layers: pd.DataFrame | None = None

    def kinds(self, experiment: str) -> tuple[str, ...]:
        return kinds_for(experiment, self.plan.models)

    def kind(self, experiment: str) -> str:
        (kind,) = kinds_for(experiment, self.plan.models)
        return kind

    @property
    def apart(self) -> dict[str, Any]:
        """The buffer between training and held-out cells, and the CRS of each landscape it is measured in."""
        return {"buffer_m": self.buffer_m, "crs_of": {ls.name: ls.crs for ls in self.plan.by_name.values()}}

    def compare(self, data: pd.DataFrame, sets: Mapping[str, Sequence[str]], kind: str) -> pd.DataFrame:
        return compare_predictors(
            data, sets, kind, max_train_cells=self.max_train_cells,
            block_size_m=self.block_size_m, n_jobs=self.jobs, log=self.log, **self.apart,
        )

    def held_out_maps(
        self,
        experiment: str,
        frame: pd.DataFrame,
        names: Sequence[Landscape],
        predictions: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
        title: str,
        prediction_label: str,
    ) -> None:
        """The map of each landscape (the map model) and its cells (every model)."""
        map_model = map_kind(self.plan.models)
        for landscape in names:
            cells = frame[frame["landscape"] == landscape.name].reset_index(drop=True)
            self.maps.append(
                LandscapeMap(
                    landscape.name, experiment, title.format(label=landscape.label), prediction_label,
                    cells, predictions[(landscape.name, map_model)],
                )
            )
            for kind in self.kinds(experiment):
                self.cells.append(
                    _cell_block(experiment, landscape.name, kind, cells, predictions[(landscape.name, kind)])
                )


def _cell_block(
    experiment: str, name: str, kind: str, cells: pd.DataFrame, predicted: Mapping[str, np.ndarray]
) -> pd.DataFrame:
    """The LiDAR values and the held-out prediction of one model on the cells of one landscape."""
    block = cells[["cell_id", "row", "col", *OUTPUT_COLUMNS]].copy()
    block.insert(0, "model", kind)
    block.insert(0, "landscape", name)
    block.insert(0, "experiment", experiment)
    for target in OUTPUT_COLUMNS:
        block[f"pred_{target}"] = np.asarray(predicted[target])
    return block


def _within(run: _Branches) -> None:
    within = within_landscape(
        run.data, run.features, run.kinds("within"),
        block_size_m=run.block_size_m, buffer_m=run.buffer_m, n_jobs=run.jobs,
    )
    run.frames.append(within)
    run.log("within done")


def _unseen(run: _Branches) -> None:
    unseen, predictions = unseen_landscape(
        run.data, run.features, run.kinds("unseen"), max_train_cells=run.max_train_cells,
        n_boot=run.n_boot, block_size_m=run.block_size_m, strata=True, n_jobs=run.jobs, log=run.log,
        **run.apart,
    )
    run.frames.append(unseen)
    run.held_out_maps(
        "unseen", run.data, run.landscapes, predictions,
        "{label}: LiDAR against a model trained only on the other landscapes",
        "Predicted from embeddings\n(test landscape, not used in training)",
    )


def _transfer(run: _Branches) -> None:
    test_only = run.plan.test_only
    moved, moved_predictions = transfer(
        run.full, run.features, list(test_only), run.kinds("transfer"),
        max_train_cells=run.max_train_cells, n_boot=run.n_boot, block_size_m=run.block_size_m, log=run.log,
        **run.apart,
    )
    run.frames.append(moved)
    run.held_out_maps(
        "transfer", run.full, [ls for ls in run.all_landscapes if ls.name in set(test_only)],
        moved_predictions,
        "{label}: LiDAR against a model trained elsewhere",
        "Predicted from embeddings\n(model trained on other landscapes only)",
    )


def _curve(run: _Branches) -> None:
    curve = learning_curve(
        run.data, run.features, run.kinds("curve"), max_train_cells=run.max_train_cells,
        n_jobs=run.jobs, log=run.log, **run.apart,
    )
    run.frames.append(curve)
    run.curve = curve


def _source_sets(features: Sequence[str]) -> dict[str, Sequence[str]]:
    return {
        "AlphaEarth": [c for c in features if c.startswith("ae_")],
        "TESSERA": [c for c in features if c.startswith("te_")],
        "both": features,
    }


def _sources(run: _Branches) -> None:
    sources = _source_sets(run.features)
    for kind in run.kinds("sources"):
        compared = run.compare(run.data, sources, kind)
        compared["experiment"] = "sources-" + compared["experiment"]
        run.frames.append(compared)


def _baseline_sets(features: Sequence[str]) -> dict[str, Sequence[str]]:
    from ...catalog.sentinel2 import sentinel2_columns  # noqa: PLC0415
    from ...data.baselines import HEIGHT_MAP_COLUMNS  # noqa: PLC0415

    return {
        "Sentinel-2": sentinel2_columns(),
        "embeddings": features,
        "embeddings + Sentinel-2": [*features, *sentinel2_columns()],
        "height map 2020": list(HEIGHT_MAP_COLUMNS),
    }


def _baselines(run: _Branches) -> None:
    from ...data.baselines import add_baselines  # noqa: PLC0415

    dirs = {ls.name: ls.directory(run.data_root) for ls in run.landscapes}
    extended = add_baselines(run.data, dirs)
    compared = run.compare(extended, _baseline_sets(run.features), run.kind("baselines"))
    compared["experiment"] = "baselines-" + compared["experiment"]
    run.frames.append(compared)
    run.frames.append(direct_height_map(extended, "chm2020_max"))


def _features(run: _Branches) -> None:
    from ...data.features import add_extra_features  # noqa: PLC0415
    from ...methods.predictors import feature_sets  # noqa: PLC0415

    test_only = run.plan.test_only
    kind = run.kind("features")
    dirs = {ls.name: ls.directory(run.data_root) for ls in run.all_landscapes}
    extended_all = add_extra_features(run.full, dirs)
    sets = feature_sets(extended_all)
    trainable = extended_all[~extended_all["landscape"].isin(list(test_only))]
    trainable = trainable.reset_index(drop=True)
    compared = run.compare(trainable, sets, kind)
    compared["experiment"] = "features-" + compared["experiment"]
    run.frames.append(compared)
    if test_only:
        for label, columns in sets.items():
            moved, _ = transfer(
                extended_all, columns, list(test_only), (kind,),
                max_train_cells=run.max_train_cells, n_boot=0, block_size_m=run.block_size_m, **run.apart,
            )
            moved = moved[moved["experiment"] == "transfer"].copy()
            moved["experiment"] = "features-transfer"
            moved["predictors"] = label
            run.frames.append(moved)
        run.log("features: transfer done")


def _reliability(run: _Branches) -> None:
    run.frames.append(
        reliability(
            run.full, run.features, test_only=list(run.plan.test_only), kind=run.kind("reliability"),
            max_train_cells=run.max_train_cells, n_jobs=run.jobs, log=run.log, **run.apart,
        )
    )
    run.log("reliability done")


def _classes(run: _Branches) -> None:
    run.frames.append(
        coarse_classes(
            run.full, run.features, test_only=list(run.plan.test_only), kind=run.kind("classes"),
            max_train_cells=run.max_train_cells, n_jobs=run.jobs, log=run.log, **run.apart,
        )
    )


def _calibration(run: _Branches) -> None:
    run.frames.append(
        calibration(run.full, run.features, test_only=list(run.plan.test_only),
                    kind=run.kind("calibration"), max_train_cells=run.max_train_cells, log=run.log, **run.apart)
    )
    run.log("calibration done")


def _scaling(run: _Branches, experiment: str) -> None:
    combined = pd.concat([run.full, run.pool_data], ignore_index=True)
    columns = list(run.features)
    if experiment == "scaling-origin":
        combined, origin = origin_features(combined, run.plan.by_name)
        columns += origin
    scaled = scaling(
        # test-only landscapes join the panel: the scaling models never train on it
        combined, columns,
        pool=list(dict.fromkeys(run.pool_data["landscape"])),
        panel=[ls.name for ls in run.all_landscapes], kind=run.kind(experiment),
        max_train_cells=run.max_train_cells, n_jobs=run.jobs, log=run.log, **run.apart,
    )
    scaled["experiment"] = experiment
    run.frames.append(scaled)


def _landcover_sets(extended: pd.DataFrame, features: Sequence[str]) -> dict[str, Sequence[str]]:
    from ...data.landcover import TERRAIN_COLUMNS  # noqa: PLC0415

    cos_cols = sorted(c for c in extended.columns if c.startswith("cos_"))
    return {
        "land cover": cos_cols,
        "land cover + terrain": [*cos_cols, *TERRAIN_COLUMNS],
        "embeddings": features,
        "embeddings + land cover + terrain": [*features, *cos_cols, *TERRAIN_COLUMNS],
    }


def _landcover(run: _Branches) -> None:
    from ...data.landcover import add_reference_predictors  # noqa: PLC0415

    dirs = {ls.name: ls.directory(run.data_root) for ls in run.landscapes}  # CRS checked by the plan
    extended = add_reference_predictors(run.data, dirs, run.plan.cos_path)
    compared = run.compare(extended, _landcover_sets(extended, run.features), run.kind("landcover"))
    compared["experiment"] = "landcover-" + compared["experiment"]
    run.frames.append(compared)


def _layers(run: _Branches) -> None:
    layers = layer_skill(
        run.data, run.features, run.kind("layers"),
        block_size_m=run.block_size_m, buffer_m=run.buffer_m, n_jobs=run.jobs,
    )
    run.frames.append(layers)
    run.layers = layers
    run.log("layers done")


def _group_maps(frames: Sequence[pd.DataFrame]) -> dict[str, Any]:
    """The type-to-group maps that the classes and scaling frames carry, by experiment, for the parameters."""
    maps = {str(frame["experiment"].iloc[0]): frame.attrs["cover_group_of_type"]
            for frame in frames if "cover_group_of_type" in frame.attrs and len(frame)}
    return {"cover_group_of_type": maps} if maps else {}


def run_records(
    plan: StructurePlan,
    *,
    max_train_cells: int | None,
    block_size_m: float = 1000.0,
    buffer_m: float = 500.0,
    n_boot: int = 500,
    jobs: int = 1,
    float32: bool = False,
) -> dict[str, dict[str, Any]]:
    """The ``config``, ``seeds``, ``parameters`` and ``routing`` of a run of ``plan``.

    They are known before any table is read, so the command can open its run
    (and write an error manifest) with them; ``run_structure`` returns the same.
    """
    trained = [ls.name for ls in plan.landscapes if not ls.pool and ls.name not in set(plan.test_only)]
    config = {
        "landscapes": trained,
        "test_only": list(plan.test_only),
        "experiments": list(plan.experiments),
        "models": list(plan.models),
        "max_train_cells": max_train_cells,
        "block_size_m": block_size_m,
        "buffer_m": buffer_m,
    }
    parameters = {
        "max_train_cells": max_train_cells, "block_size_m": block_size_m, "buffer_m": buffer_m,
        "n_boot": n_boot, "jobs": jobs, "float32": float32, "type_reference": list(plan.type_reference),
    }
    return {
        "config": config,
        "seeds": seeds_record(plan.experiments),
        "parameters": parameters,
        "routing": routing_record(plan.experiments, plan.models),
    }


_BRANCHES: dict[str, Callable[[_Branches], None]] = {
    "within": _within, "unseen": _unseen, "transfer": _transfer, "curve": _curve,
    "sources": _sources, "baselines": _baselines, "features": _features,
    "reliability": _reliability, "classes": _classes, "calibration": _calibration,
    "landcover": _landcover, "layers": _layers,
}


def _inputs(plan: StructurePlan, data_root: str | Path, trained: Sequence[Landscape],
            panel: Sequence[Landscape]) -> dict[str, Path]:
    """Every file the run read: the main table of each loaded landscape (pool included), under its name, and
    the side files of the branches that read them, under ``<name>/<table key>`` (the COS map under ``cos``)."""
    inputs = {key: path for ls in plan.landscapes for key, path in table_inputs(ls, data_root).items()}
    for experiment, table, read in (("baselines", "baselines", trained), ("features", "features", panel)):
        if experiment in plan.experiments:
            inputs.update({f"{ls.name}/{table}": ls.directory(data_root) / TABLES[table].file for ls in read})
    if "landcover" in plan.experiments:
        inputs["cos"] = plan.cos_path
    return inputs


def run_structure(
    plan: StructurePlan,
    data_root: str | Path,
    *,
    max_train_cells: int | None,
    block_size_m: float = 1000.0,
    buffer_m: float = 500.0,
    n_boot: int = 500,
    jobs: int = 1,
    float32: bool = False,
    log: Callable[[str], None],
) -> StructureRun:
    """Load the tables of the plan and run its experiments in ``BRANCH_ORDER``.

    ``float32`` reads the tables in single precision, about half the memory;
    use it for scaling runs with hundreds of pool landscapes. ``jobs`` is the
    number of worker processes for the model fits; the scores do not depend
    on it.
    """
    landscapes = list(plan.landscapes)
    test_only = plan.test_only
    pool = list(plan.pool)
    full = load_landscapes(
        list(landscapes), data_root, reference=list(plan.type_reference) or None,
        pool_max_cells=max_train_cells or None, float32=float32,
    )
    features = embedding_columns(full)
    data = full[~full["landscape"].isin([*test_only, *pool])].reset_index(drop=True)
    pool_data = full[full["landscape"].isin(pool)].reset_index(drop=True)
    full = full[~full["landscape"].isin(pool)].reset_index(drop=True)
    all_landscapes = [ls for ls in landscapes if not ls.pool]
    landscapes = [ls for ls in all_landscapes if ls.name not in set(test_only)]
    types = type_summary(data)
    log(f"{len(data)} cells in {len(landscapes)} landscape(s), {len(features)} embedding columns")
    run = _Branches(
        plan, data_root, data, full, pool_data, features, landscapes, all_landscapes,
        max_train_cells, block_size_m, buffer_m, n_boot, jobs, log,
    )
    for name in BRANCH_ORDER:
        if name == SCALING:
            for experiment in plan.scaling_runs:
                _scaling(run, experiment)
        elif name in plan.experiments:
            _BRANCHES[name](run)

    results = pd.concat(run.frames, ignore_index=True) if run.frames else pd.DataFrame()
    records = run_records(
        plan, max_train_cells=max_train_cells, block_size_m=block_size_m, buffer_m=buffer_m,
        n_boot=n_boot, jobs=jobs, float32=float32,
    )
    return StructureRun(
        results=results,
        summary=summary_text(data, types, results),
        types=types,
        maps=tuple(run.maps),
        curve=run.curve,
        layers=run.layers,
        cells=pd.concat(run.cells, ignore_index=True) if run.cells else None,
        inputs=_inputs(plan, data_root, landscapes, all_landscapes),
        config=records["config"],
        seeds=records["seeds"],
        parameters={**records["parameters"], **_group_maps(run.frames)},
        routing=records["routing"],
    )


__all__ = [
    "BRANCH_ORDER",
    "STRUCTURE_WARNING",
    "LandscapeMap",
    "StructurePlan",
    "StructureRun",
    "plan_structure",
    "run_records",
    "run_structure",
]
