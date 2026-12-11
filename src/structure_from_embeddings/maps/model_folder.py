"""Model folders (``<name>.sfemodel``): a model of any family with its record, typology, card and test.

| file | content |
| --- | --- |
| ``model.json`` | the record: family and how it was chosen, every setting (defaults marked), inputs, targets, typology, training landscapes, versions, device, seed, estimator files and their sha256 |
| ``estimator.*`` | as the family saves it (``methods.families``) |
| ``typology.json`` | ``data.typology`` |
| ``test.json`` | ``maps.test`` (absent when untested) |
| ``card.md``, ``card.json`` | ``maps.card``, generated from the two records |
| ``train.manifest.json`` | the manifest of the training run that wrote the model |
| ``test.manifest.json`` | the manifest of the last ``sfe map test`` that finished |
| ``train.attempt.manifest.json``, ``test.attempt.manifest.json`` | without a run folder: the manifest of the last run that stopped part way or failed (``staged_manifest``) |

A run keeps its manifest in its run folder (or the attempt file) until it
has succeeded, and only then copies it into the folder (``place_manifest``):
a run that is cancelled or fails leaves the model, its test and their
manifests as they were.

Loading reads ``model.json`` first, checks the sha256 of every estimator file
and of the typology before anything is unpickled, checks that the inputs are
embeddings this version reads, and warns when the package's minor version
changed. ``load_trained`` also reads the ``.joblib`` files of
``maps.model_file`` (format 2).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import Cancelled, ConfigError, DataError, MissingDependencyError
from ..base.files import atomic_path, read_json, write_json_atomic
from ..base.manifest import package_version, sha256_file
from ..base.portable import portable
from ..data.embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS, TESSERA_STORE
from ..data.targets import CONTINUOUS_TARGETS, TYPE_TARGET
from ..data.typology import TYPOLOGY_FILE, class_names, read_typology
from ..methods.families.base import FamilyError, FitCancelled, MissingExtraError
from .model_file import TrainedModel, load_model

SCHEMA = 1
SUFFIX = ".sfemodel"
MODEL_FILE = "model.json"
TEST_FILE = "test.json"
CARD_FILES = ("card.md", "card.json")
TRAIN_MANIFEST = "train.manifest.json"
TEST_MANIFEST = "test.manifest.json"
ATTEMPT_MANIFESTS = {TRAIN_MANIFEST: "train.attempt.manifest.json", TEST_MANIFEST: "test.attempt.manifest.json"}
REQUIRED = ("schema", "family", "settings", "inputs", "targets", "typology", "landscapes", "versions", "device",
            "seed", "estimator_files", "created")


@contextlib.contextmanager
def family_errors() -> Iterator[None]:
    """The errors of ``methods.families`` as the package's: ConfigError, MissingDependencyError, Cancelled."""
    try:
        yield
    except MissingExtraError as exc:
        raise MissingDependencyError(exc.module, exc.extra, f"Family {exc.family}") from exc
    except FamilyError as exc:
        raise ConfigError(str(exc)) from exc
    except FitCancelled as exc:
        raise Cancelled("cancelled through cancel.request; run the same command again to resume") from exc


def is_model_folder(path: str | Path) -> bool:
    """Whether ``path`` names a model folder: a ``.sfemodel`` name, or a folder holding ``model.json``."""
    path = Path(path)
    return path.suffix.lower() == SUFFIX or (path.is_dir() and (path / MODEL_FILE).is_file())


def embedding_inputs(features: list[str]) -> dict[str, Any]:
    """The inputs of a model: its columns, and per embedding source its columns and version."""
    from ..catalog.alphaearth import DEFAULT_BASE_URI  # noqa: PLC0415

    sources: dict[str, Any] = {}
    alphaearth = [c for c in features if c in ALPHAEARTH_COLUMNS]
    tessera = [c for c in features if c in TESSERA_COLUMNS]
    if alphaearth:
        version = next((part for part in DEFAULT_BASE_URI.split("/") if part[:1] == "v" and part[1:].isdigit()), None)
        sources["alphaearth"] = {"columns": len(alphaearth), "collection": DEFAULT_BASE_URI, "version": version}
    if tessera:
        sources["tessera"] = {"columns": len(tessera), "store": TESSERA_STORE, "variant": TESSERA_STORE.rsplit("/", 1)[-1],
                              "reader": "geotessera", "version": package_version("geotessera")}
    return {"columns": list(features), "sources": sources}


def check_inputs(record: Mapping[str, Any], where: str) -> list[str]:
    """The input columns of a model; ConfigError (exit 2) when this version cannot read some of them."""
    from ..data.context import known_columns  # noqa: PLC0415

    columns = list(record["inputs"]["columns"])
    embedding = [c for c in columns if c in ALPHAEARTH_COLUMNS or c in TESSERA_COLUMNS]
    readable = {*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS}
    if record["inputs"].get("context"):
        readable |= known_columns(embedding)
    unknown = [c for c in columns if c not in readable]
    if unknown:
        raise ConfigError(f"{where} was trained on inputs this version does not read: {', '.join(unknown[:8])}"
                          + (", ..." if len(unknown) > 8 else ""))
    return columns


def read_model_record(folder: str | Path) -> dict[str, Any]:
    """``model.json`` of a model folder, read alone (no pickle is opened); DataError when unusable."""
    folder = Path(folder)
    path = folder / MODEL_FILE
    if not path.is_file():
        raise DataError(f"{folder} is not a model folder: it has no {MODEL_FILE}")
    record = read_json(path)
    if record is None or record.get("schema") != SCHEMA:
        raise DataError(f"{path} is not a model record of schema {SCHEMA}")
    missing = [key for key in REQUIRED if key not in record]
    if missing:
        raise DataError(f"{path} lacks {', '.join(missing)}")
    return record


def check_files(folder: Path, record: Mapping[str, Any]) -> None:
    """Every estimator file and the typology match the sha256 that ``model.json`` records; DataError otherwise."""
    for name, digest in record["estimator_files"].items():
        path = folder / name
        if not path.is_file():
            raise DataError(f"{path} is missing: the model folder is incomplete; train it again")
        if sha256_file(path) != digest:
            raise DataError(f"{path} was changed after training: its sha256 does not match {MODEL_FILE}; "
                            "it is not loaded. Train the model again")
    typology = read_typology(folder / TYPOLOGY_FILE)
    if typology["sha256"] != record["typology"]["sha256"]:
        raise DataError(f"{folder / TYPOLOGY_FILE} is not the typology the model was trained with")


def version_warnings(record: Mapping[str, Any]) -> list[str]:
    """A warning when the model was written by another minor version of the package."""
    from .. import __version__  # noqa: PLC0415

    written = str(record["versions"].get("package", ""))
    if written.split(".")[:2] != __version__.split(".")[:2]:
        return [f"the model was trained with structure-from-embeddings {written}; this is {__version__}: "
                "its estimator may not behave the same"]
    return []


class JointPrediction:
    """The joint prediction of an estimator, kept for the last inputs so that each output costs one call."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator
        self._key: tuple[Any, ...] | None = None
        self._out: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        data = np.ascontiguousarray(x)
        key = (data.shape, str(data.dtype), hashlib.blake2b(data.data.cast("B"), digest_size=16).digest())
        if key != self._key or self._out is None:
            self._out, self._key = self.estimator.predict(x), key
        return self._out


class FolderOutput:
    """One output of a model folder with the ``predict`` of a single model (``column`` None: the type)."""

    def __init__(self, joint: JointPrediction, column: int | None) -> None:
        self.joint, self.column = joint, column

    def predict(self, x: np.ndarray) -> np.ndarray:
        continuous, codes = self.joint(x)
        return codes if self.column is None else continuous[:, self.column]


@dataclass(frozen=True)
class FolderModel(TrainedModel):
    """A loaded model folder in the shape map products read (``maps.model_file.TrainedModel``)."""

    folder: str = ""
    record: dict[str, Any] = field(default_factory=dict)
    typology: dict[str, Any] = field(default_factory=dict)
    test: dict[str, Any] | None = None
    context: dict[str, Any] | None = None  # the context inputs of the model (data.context.context_record)

    def type_names(self) -> dict[int, str]:
        """The legend of the model's typology (the same for every model on that typology)."""
        return class_names(self.typology)

    def typology_id(self) -> str | None:
        return str(self.typology["id"])

    def product_record(self) -> dict[str, Any]:
        from .test import evidence_block  # noqa: PLC0415

        return {
            "model_folder": {"path": self.folder, "family": self.record["family"]["id"],
                             "chosen": self.record["family"].get("chosen"), "settings": self.record["settings"],
                             "model_sha256": self.record.get("sha256"), "tested": self.test is not None},
            "typology": {"id": self.typology["id"], "sha256": self.typology["sha256"],
                         "classes": [{key: c[key] for key in ("code", "name", "colour")}
                                     for c in self.typology["classes"]]},
            "test": evidence_block(self.test),
            "attributions": lidar_attributions(self.record),
        }


def lidar_attributions(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The LiDAR credits of a model's products: one per provider of its training landscapes, as built.

    Each is ``{"what": "LiDAR", "name", "licence"}``, from the attribution and
    licence the build record of each landscape kept (``maps.train.landscape_records``);
    the landscapes without that record (built before providers, or from a
    table) are credited as not recorded, never guessed.
    """
    credited: dict[tuple[str, str, Any], list[str]] = {}
    unrecorded: list[str] = []
    for landscape in record.get("landscapes") or []:
        build = landscape.get("build") or {}
        if not build.get("provider"):
            unrecorded.append(str(landscape.get("name")))
            continue
        key = (str(build["provider"]), str(build.get("attribution") or build["provider"]), build.get("licence"))
        credited.setdefault(key, []).append(str(landscape.get("name")))
    found = [{"what": "LiDAR", "name": f"{attribution} (provider {provider}, {len(names)} training "
                                      f"landscape{'s' if len(names) > 1 else ''})", "licence": licence}
             for (provider, attribution, licence), names in sorted(credited.items(), key=lambda item: item[0][:2])]
    if unrecorded:
        found.append({"what": "LiDAR", "name": f"{len(unrecorded)} training landscape"
                                              f"{'s' if len(unrecorded) > 1 else ''} whose provider is not recorded",
                      "licence": None})
    return found


def read_test(folder: str | Path) -> dict[str, Any] | None:
    """``test.json`` of a model folder; None when the model is untested (or ``folder`` is a ``.joblib`` file)."""
    path = Path(folder) / TEST_FILE
    return read_json(path) if path.is_file() else None


def load_model_folder(folder: str | Path, *, device: str = "cpu") -> FolderModel:
    """A model folder, checked (``check_files``, ``check_inputs``) and ready to predict."""
    from ..methods.families.registry import family  # noqa: PLC0415

    folder = Path(folder)
    record = read_model_record(folder)
    columns = check_inputs(record, str(folder))
    check_files(folder, record)
    typology = read_typology(folder / TYPOLOGY_FILE)
    with family_errors():
        estimator = family(record["family"]["id"]).load(folder, device=device)
    joint = JointPrediction(estimator)
    targets = list(record["targets"]["continuous"])
    outputs: dict[str, Any] = {target: FolderOutput(joint, targets.index(target)) for target in CONTINUOUS_TARGETS}
    outputs[TYPE_TARGET] = FolderOutput(joint, None)
    types = {int(c["code"]): {"cells": float(c["training_cells"]), "height": c["height"], "cover": c["cover"],
                              "shrub": c["shrub"]} for c in record["types"]}
    return FolderModel(
        kind=record["family"]["id"], features=tuple(columns), models=outputs,
        landscapes=tuple(ls["name"] for ls in record["landscapes"]), cells=int(record["training_cells"]),
        types=types, created=str(record["created"]), version=str(record["versions"]["package"]),
        folder=str(folder), record=record, typology=typology, test=read_test(folder),
        context=record["inputs"].get("context"),
    )


def load_trained(path: str | Path) -> TrainedModel:
    """A model folder (``load_model_folder``) or a model file of format 2 (``maps.model_file.load_model``)."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == SUFFIX:
        if not path.is_dir():
            raise DataError(f"model folder not found: {path}")
        return load_model_folder(path)
    return load_model(path)


def model_stamp(path: str | Path) -> str:
    """The identity of a model for a resumed product: a model folder's records, or a model file's sha256."""
    path = Path(path)
    if not path.is_dir():
        return sha256_file(path)
    parts = [sha256_file(path / name) if (path / name).is_file() else "-" for name in (MODEL_FILE, TEST_FILE)]
    return "folder:" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def product_facts(path: str | Path | None) -> tuple[dict[str, Any] | None, list[str]]:
    """The test block and the warnings a product made with this model carries (None, [] for a file)."""
    from .test import evidence_block  # noqa: PLC0415

    if path is None or not Path(path).is_dir():
        return None, []
    record = read_model_record(path)
    return evidence_block(read_test(path)), version_warnings(record)


def write_record(folder: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Write ``model.json`` with the sha256 of its own content (``sha256``) and return it.

    Every absolute path in it is made portable (``base.portable``): the folder can go to another computer
    without the folders of this one.
    """
    from ..base.manifest import sha256_json  # noqa: PLC0415

    content = portable({key: value for key, value in record.items() if key != "sha256"})
    sealed = {**content, "sha256": sha256_json(content)}
    write_json_atomic(folder / MODEL_FILE, sealed)
    return sealed


def clear_folder(folder: Path) -> None:
    """Remove the files of an earlier model from ``folder`` (only those a model folder holds; ``_run`` stays)."""
    if not folder.is_dir():
        return
    record = read_json(folder / MODEL_FILE) or {}
    names = {MODEL_FILE, TEST_FILE, TYPOLOGY_FILE, *CARD_FILES, *ATTEMPT_MANIFESTS, *ATTEMPT_MANIFESTS.values(),
             *(record.get("estimator_files") or {})}
    for path in folder.iterdir():
        if path.is_file() and (path.name in names or path.name.startswith("estimator.")):
            path.unlink()


def staged_manifest(folder: str | Path, name: str, run_folder: str | Path | None) -> Path:
    """Where a run writing into the model folder ``folder`` keeps its manifest ``name`` until it has succeeded.

    In the run folder when there is one (and it is not ``folder`` itself),
    else the attempt file in ``folder`` (``ATTEMPT_MANIFESTS``), so that a run
    that stops part way or fails leaves the manifest of the model in
    ``folder`` as it was. ``place_manifest`` copies it into ``folder``.
    """
    folder = Path(folder)
    if run_folder is not None and Path(run_folder).resolve() != folder.resolve():
        return Path(run_folder) / name
    return folder / ATTEMPT_MANIFESTS[name]


def place_manifest(staged: str | Path, folder: str | Path, name: str) -> Path:
    """Copy the manifest of a run that succeeded into the model folder, its paths made portable, through a part
    file; an attempt file goes. The run folder keeps the manifest as written, with the paths of this computer."""
    staged, target = Path(staged), Path(folder) / name
    manifest = read_json(staged)
    with atomic_path(target) as part:
        if manifest is None:
            shutil.copyfile(staged, part)
        else:
            part.write_text(json.dumps(portable(manifest), indent=2, sort_keys=True, default=str), encoding="utf-8")
    if staged.name == ATTEMPT_MANIFESTS[name]:
        staged.unlink(missing_ok=True)
    return target


def write_test(folder: Path, test: Mapping[str, Any] | None) -> Path | None:
    """Write ``test.json`` (or remove it for an untested model) and return its path."""
    path = folder / TEST_FILE
    if test is None:
        path.unlink(missing_ok=True)
        return None
    write_json_atomic(path, portable(dict(test)))
    return path


__all__ = [
    "ATTEMPT_MANIFESTS",
    "CARD_FILES",
    "MODEL_FILE",
    "SCHEMA",
    "SUFFIX",
    "TEST_FILE",
    "TEST_MANIFEST",
    "TRAIN_MANIFEST",
    "FolderModel",
    "FolderOutput",
    "JointPrediction",
    "check_files",
    "check_inputs",
    "clear_folder",
    "embedding_inputs",
    "family_errors",
    "is_model_folder",
    "lidar_attributions",
    "load_model_folder",
    "load_trained",
    "model_stamp",
    "place_manifest",
    "product_facts",
    "read_model_record",
    "read_test",
    "staged_manifest",
    "version_warnings",
    "write_record",
    "write_test",
]
