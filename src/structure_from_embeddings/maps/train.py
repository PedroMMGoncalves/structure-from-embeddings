"""Training and testing a model folder (``sfe map train`` with a ``.sfemodel`` output, ``sfe map test``).

``train_folder`` chooses the family (``auto``: ``methods.families.registry``),
checks its settings and device, reads the training landscapes, gives their
cells the types of the chosen typology (``data.typology``), adds the context
inputs asked for (``maps.context_inputs``: neighbourhood, forest type, fire
history, terrain, yearly embeddings), caps the cells per landscape, fits
the estimator, writes the folder (``maps.model_folder``),
runs the unseen-landscape test (``maps.test``) unless it is turned off or
impossible, and writes the card (``maps.card``). ``retest_folder`` runs the
test again on a model folder. A model is never refused for lacking a test.
"""

from __future__ import annotations

import importlib.util
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..base.errors import ConfigError, DataError
from ..base.files import read_json
from ..base.manifest import sha256_file
from ..data.context import (
    ContextSources,
    ForestSource,
    check_sources,
    context_record,
    parse_blocks,
    source_warnings,
    sources_from_record,
)
from ..data.dem import COPERNICUS
from ..data.embeddings import embedding_columns
from ..data.landscapes import Landscape
from ..data.loading import load_landscapes
from ..data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ..data.targets import CONTINUOUS_TARGETS, TYPE_TARGET
from ..data.typology import (
    TYPOLOGY_FILE,
    assign_types,
    class_names,
    read_typology,
    resolve_typology,
    type_stats,
    write_typology,
)
from ..methods.families.base import Family, parse_settings
from .card import card_record, summary, write_card
from .context_inputs import add_landscape_context, check_family, embedding_part, make_estimator
from .model_folder import (
    clear_folder,
    embedding_inputs,
    family_errors,
    read_model_record,
    write_record,
    write_test,
)
from .test import MIN_LANDSCAPES, UNTESTABLE_WARNING, ForestInputs, Untestable, unseen_test

TESTS = ("unseen", "none")
BUILD_RECORD = "build.json"  # written beside a landscape's table by the build of point clouds (provider, survey)
# the keys of a build record a model keeps for each training landscape: where its points came from and their credit
BUILD_KEYS = ("provider", "survey", "year", "months", "attribution", "licence")
DGT_PROVIDER = "pt-dgt"  # the provider of the landscapes of source dgt
Progress = Callable[[str, int, int, str], None]  # (phase, done, total, message)


@dataclass(frozen=True)
class TrainRequest:
    """What ``map train`` asks for a model folder."""

    family: str = "auto"
    params: str = ""
    typology: str = "own"
    test: str = "unseen"
    max_train_cells: int | None = 6000
    forest: ForestInputs | None = None
    device: str = "auto"
    threads: int = 1
    command: list[str] = field(default_factory=list)
    inputs: tuple[str, ...] = ()  # context blocks (data.context.BLOCKS)
    burned: str | None = None
    burned_field: str | None = None
    dem: str = COPERNICUS

    def sources(self) -> ContextSources:
        """Where the context blocks come from: the forest layer of the test, the burned areas, the DEM."""
        forest = None if self.forest is None else ForestSource(self.forest.path, self.forest.layer,
                                                               self.forest.field, self.forest.table)
        return ContextSources(forest, self.burned, self.burned_field, self.dem)


@dataclass
class TrainResult:
    """A trained model folder: its record, its test (None when untested), card lines and warnings."""

    folder: Path
    record: dict[str, Any]
    test: dict[str, Any] | None
    lines: list[str]
    warnings: list[str]
    files: dict[str, Path]


def cuda_available() -> bool:
    """Whether torch is installed and sees a CUDA device (torch is imported only here)."""
    if importlib.util.find_spec("torch") is None:
        return False
    import torch  # noqa: PLC0415

    return bool(torch.cuda.is_available())


def run_threads() -> int:
    """The threads a fit may use: the cap the run set (``--threads``, ``OMP_NUM_THREADS``), else every core."""
    try:
        return max(1, int(os.environ.get("OMP_NUM_THREADS", "")))
    except ValueError:
        return os.cpu_count() or 1


def choose_family(name: str, device_setting: str) -> tuple[Family, str, str]:
    """The family, how it was chosen and the device it runs on.

    ConfigError for an unknown family or a device it cannot have,
    MissingDependencyError for a family whose packages are missing (before
    the device is looked at).
    """
    from ..methods.families.registry import AUTO, family, resolve  # noqa: PLC0415

    with family_errors():
        wanted = None if name.strip().lower() == AUTO else family(name.strip())
        if wanted is not None:
            wanted.require()
    gpu_family = wanted is None or wanted.device == "gpu-optional"
    cuda = device_setting != "cpu" and gpu_family and cuda_available()
    with family_errors():
        chosen, how = resolve(name, cuda)
    if chosen.device != "gpu-optional":
        return chosen, how, "cpu"
    if device_setting == "cuda" and not cuda:
        raise ConfigError("Device cuda: no GPU found (set the device to auto or cpu with sfe config set)")
    return chosen, how, "cuda" if cuda else "cpu"


@dataclass(frozen=True)
class TrainPlan:
    """What a request resolves to before any data is read: the family, how it was chosen, device and settings."""

    family: Family
    chosen: str
    device: str
    settings: dict[str, object]


def plan_training(request: TrainRequest) -> TrainPlan:
    """Check a request against the registry and the machine; nothing is read or written."""
    if request.test not in TESTS:
        raise ConfigError(f"--test must be one of {', '.join(TESTS)}, not {request.test!r}")
    family, chosen, device = choose_family(request.family, request.device)
    with family_errors():
        settings = family.resolve(parse_settings(request.params))
    blocks = parse_blocks(list(request.inputs))
    check_family(family, blocks)
    check_sources(blocks, request.sources())
    return TrainPlan(family, chosen, device, settings)


def landscape_records(training: Sequence[Landscape], data: pd.DataFrame, data_root: Path) -> list[dict[str, Any]]:
    """Name, year, CRS, source, cells and table sha256 of each training landscape, with its build record if any.

    The build record of a landscape built through a provider names the provider, its survey, the year and
    months of the points, and the attribution and licence its entry gave (``build.json``); the products of
    the model credit them (``maps.model_folder.lidar_attributions``).
    """
    counts = data["landscape"].value_counts()
    out = []
    for ls in training:
        build = read_json(ls.directory(data_root) / BUILD_RECORD)
        out.append({"name": ls.name, "label": ls.label, "year": ls.year, "crs": ls.crs, "source": ls.source,
                    "bbox": list(ls.bbox), "cells": int(counts.get(ls.name, 0)),
                    "table_sha256": sha256_file(ls.table_path(data_root)),
                    "build": {key: build.get(key) for key in BUILD_KEYS} if build else _dgt_build(ls)})
    return out


def _dgt_build(landscape: Landscape) -> dict[str, Any] | None:
    """The credit of a landscape of ``source: dgt`` without a build record: its points are those of the
    Portuguese national survey, downloaded from the DGT, whose shipped provider entry gives the attribution
    and the licence; any other source without a record stays not recorded."""
    if landscape.source != "dgt":
        return None
    from ..catalog.providers import read_entry, shipped_folder  # noqa: PLC0415

    entry = read_entry(shipped_folder() / f"{DGT_PROVIDER}.yaml")
    return {"provider": entry.id, "survey": None, "year": landscape.year, "months": None,
            "attribution": entry.licence.get("attribution"), "licence": entry.licence.get("name")}


def _versions(family: Family) -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    from .. import __version__  # noqa: PLC0415

    found: dict[str, Any] = {"package": __version__, "python": platform.python_version()}
    # the optional packages of the family (each module is installed under its own name)
    for name in ("numpy", "scikit-learn", "joblib", *dict.fromkeys(module for module, _extra in family.requires)):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def _cap(cap: int | None, family: Family) -> int | None:
    if family.max_train_cells is None:
        return cap
    return family.max_train_cells if cap is None else min(cap, family.max_train_cells)


def train_folder(
    training: Sequence[Landscape],
    data_root: str | Path,
    output: str | Path,
    request: TrainRequest,
    *,
    plan: TrainPlan | None = None,
    log: Callable[[str], None] = print,
    progress: Progress = lambda phase, done, total, message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> TrainResult:
    """Train a model folder at ``output`` on the given built landscapes (``plan``: from ``plan_training``)."""
    if not training:
        raise DataError("no training landscape given")
    plan = plan or plan_training(request)
    family, chosen, device, settings = plan.family, plan.chosen, plan.device, plan.settings
    data_root, folder = Path(data_root), Path(output)
    names = [ls.name for ls in training]
    progress("training", 0, 4, f"reading {len(training)} landscapes")
    data = load_landscapes(list(training), data_root)
    typology = resolve_typology(request.typology, data, names)
    data[TYPE_TARGET] = assign_types(typology, data)
    features = embedding_columns(data)
    blocks = parse_blocks(list(request.inputs))
    if blocks:
        progress("training", 0, 4, f"context inputs of {len(training)} landscapes")
        data, extra = add_landscape_context(data, training, data_root, blocks, request.sources(), features, log)
        features = [*features, *extra]
    cap = _cap(request.max_train_cells, family)
    cells = cap_per_landscape(data, cap, seed=TRAINING_SAMPLE_SEED)
    log(f"training {family.id} ({chosen}) on {len(cells)} cells from {len(training)} landscape(s), device {device}")
    progress("training", 1, 4, f"fitting {family.id} on {len(cells)} cells")
    with family_errors():
        estimator = make_estimator(family, settings, device=device, threads=request.threads, features=features)
        estimator.fit(cells[features].to_numpy(float), cells[list(CONTINUOUS_TARGETS)].to_numpy(float),
                      cells[TYPE_TARGET].to_numpy(),
                      progress=lambda done: progress("fit", int(round(100 * done)), 100, family.id),
                      cancelled=cancelled)
    warnings: list[str] = []
    untested = None
    if request.test == "none":
        untested = "untested: the test was turned off (--test none); its error is unknown"
    elif len(training) < MIN_LANDSCAPES:
        untested = UNTESTABLE_WARNING.format(n=len(training))
        warnings.append(untested)
    test = None
    if untested is None:
        progress("training", 2, 4, "unseen-landscape test")
        try:
            test = _test(data, training, family, settings, features, cap, device, request.threads, request.forest,
                         progress, cancelled)
        except Untestable as exc:
            untested = f"untested: {exc}; its error is unknown"
            warnings.append(untested)
    # an earlier model in the folder stays whole until this one is fitted and tested
    progress("training", 3, 4, "writing the model folder")
    folder.mkdir(parents=True, exist_ok=True)
    clear_folder(folder)
    files = {path.name: path for path in estimator.save(folder)}
    files[TYPOLOGY_FILE] = write_typology(typology, folder / TYPOLOGY_FILE)
    stats = type_stats(data, data[TYPE_TARGET].to_numpy())
    names_of = class_names(typology)
    defaults = family.defaults()
    record = {
        "schema": 1,
        "family": {"id": family.id, "label": family.label, "chosen": chosen, "saved_as": family.saved_as,
                   "alias_of": family.alias_of},
        "settings": {name: {"value": value, "default": value == defaults[name]} for name, value in settings.items()},
        "inputs": {**embedding_inputs(features), "context": context_record(blocks, request.sources())},
        "targets": {"continuous": list(CONTINUOUS_TARGETS), "classes": TYPE_TARGET},
        "typology": {"id": typology["id"], "sha256": typology["sha256"], "source": typology["source"]["kind"],
                     "classes": [{"code": c["code"], "name": c["name"]} for c in typology["classes"]]},
        "types": [{"code": code, "name": names_of.get(code, str(code)), "training_cells": int(row["cells"]),
                   "height": row["height"], "cover": row["cover"], "shrub": row["shrub"]}
                  for code, row in sorted(stats.items())],
        "landscapes": landscape_records(training, data, data_root),
        "training_cells": int(len(cells)),
        "max_train_cells": cap,
        "sample_seed": TRAINING_SAMPLE_SEED,
        "versions": _versions(family),
        "device": device,
        "seed": family.seed,
        "threads": request.threads,
        "estimator_files": {name: sha256_file(path) for name, path in files.items() if name != TYPOLOGY_FILE},
        "test": request.test,
        "untested_reason": untested,
        "forest": None if request.forest is None else _forest_record(request.forest),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": list(request.command),
    }
    record = write_record(folder, record)
    files["model.json"] = folder / "model.json"
    if test is not None:
        _stamp(test, record, request.command)
        warnings += test["warnings"]
        files["test.json"] = write_test(folder, test) or folder / "test.json"
    for path in write_card(folder, record, test):
        files[path.name] = path
    progress("training", 4, 4, "written")
    return TrainResult(folder, record, test, summary(card_record(record, test)), warnings, files)


def _forest_record(forest: ForestInputs) -> dict[str, Any]:
    return {"path": str(forest.path), "layer": forest.layer, "field": forest.field, "table": str(forest.table),
            "table_sha256": sha256_file(forest.table)}


def _test(data: pd.DataFrame, training: Sequence[Landscape], family: Family, settings: Mapping[str, object],
          features: Sequence[str], cap: int | None, device: str, threads: int, forest: ForestInputs | None,
          progress: Progress, cancelled: Callable[[], bool]) -> dict[str, Any]:
    with family_errors():
        return unseen_test(data, training, family=family, settings=settings, features=features, cap=cap,
                           device=device, threads=threads, forest=forest,
                           progress=lambda done, total, message: progress("unseen test", done, total, message),
                           cancelled=cancelled)


def _stamp(test: dict[str, Any], record: Mapping[str, Any], command: Sequence[str]) -> None:
    """Tie a test to the model it tested: the model record's sha256, its family and typology, the command."""
    test.update(model_sha256=record["sha256"], family=record["family"]["id"], typology=record["typology"]["id"],
                command=list(command))


def retest_folder(
    folder: str | Path,
    registry: Mapping[str, Landscape],
    data_root: str | Path,
    *,
    device_setting: str = "auto",
    threads: int = 1,
    forest: ForestInputs | None = None,
    sources: ContextSources | None = None,
    command: Sequence[str] = (),
    progress: Progress = lambda phase, done, total, message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> TrainResult:
    """Run the unseen-landscape test of a model folder again, on the landscapes it was trained on.

    A model with context inputs reads them again, from ``sources`` where given, else from those its record
    names (``data.context.sources_from_record``).
    """
    from ..methods.families.registry import family as family_of  # noqa: PLC0415

    folder, data_root = Path(folder), Path(data_root)
    record = read_model_record(folder)
    names = [ls["name"] for ls in record["landscapes"]]
    missing = [name for name in names if name not in registry]
    if missing:
        raise DataError(f"Training landscapes missing from the workspace registry: {', '.join(missing)}")
    if len(names) < MIN_LANDSCAPES:
        raise ConfigError(f"Fewer than {MIN_LANDSCAPES} training landscapes: no test is possible")
    training = [registry[name] for name in names]
    unbuilt = [ls.name for ls in training if not ls.table_path(data_root).is_file()]
    if unbuilt:
        raise DataError(f"Training landscapes not built under {data_root}: {', '.join(unbuilt)}")
    typology = read_typology(folder / TYPOLOGY_FILE)
    if typology["sha256"] != record["typology"]["sha256"]:
        raise DataError(f"{folder / TYPOLOGY_FILE} is not the typology the model was trained with")
    with family_errors():
        family = family_of(record["family"]["id"])
        family.require()
        settings = family.resolve({name: entry["value"] for name, entry in record["settings"].items()})
    _, _, device = choose_family(family.id, device_setting)
    warnings = [f"the table of {ls['name']} changed since the model was trained"
                for ls, landscape in zip(record["landscapes"], training, strict=True)
                if sha256_file(landscape.table_path(data_root)) != ls["table_sha256"]]
    progress("unseen test", 0, 1, f"reading {len(training)} landscapes")
    data = load_landscapes(training, data_root)
    data[TYPE_TARGET] = assign_types(typology, data)
    features = list(record["inputs"]["columns"])
    context = record["inputs"].get("context")
    if context:
        used = sources_from_record(context, sources)
        check_sources(context["blocks"], used)
        warnings += source_warnings(context, used)
        progress("unseen test", 0, 1, f"context inputs of {len(training)} landscapes")
        data, _extra = add_landscape_context(data, training, data_root, context["blocks"], used,
                                             embedding_part(features))
    lacking = [c for c in features if c not in data.columns]
    if lacking:
        raise DataError(f"the tables lack {len(lacking)} input column(s) of the model, e.g. {lacking[0]}")
    test = _test(data, training, family, settings, features, record.get("max_train_cells"), device, threads, forest,
                 progress, cancelled)
    _stamp(test, record, command)
    test["warnings"] = [*warnings, *test["warnings"]]
    files = {"test.json": write_test(folder, test) or folder / "test.json"}
    for path in write_card(folder, record, test):
        files[path.name] = path
    return TrainResult(folder, record, test, summary(card_record(record, test)), test["warnings"], files)


__all__ = [
    "TESTS",
    "TrainPlan",
    "TrainRequest",
    "TrainResult",
    "choose_family",
    "cuda_available",
    "landscape_records",
    "plan_training",
    "retest_folder",
    "run_threads",
    "train_folder",
]
