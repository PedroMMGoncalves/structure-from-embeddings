"""Typology files: the structure types of a model, saved so that other models and maps can share them.

A typology is the result of ``data.targets.fit_typology`` (k-means on the
layer shares, cover and log height of LiDAR cells, numbered by increasing
mean height) written as JSON: the standardisation, the cluster centres and
the numbering, the classes with their names and colours, and where it came
from. Its ``id`` is its source and the first 8 characters of its sha256
(``own-3f9a21c0``), so two typologies never share a legend.

- **own**: fitted on the LiDAR targets of a model's training landscapes;
- **project**: ``data/typologies/project-2026.json``, fitted once on the
  project's panel and shipped with the package;
- **file**: the ``typology.json`` of an earlier model, so that two models
  give comparable types.

``assign_types`` gives every cell the code of its nearest centre from the
file alone; it is the assignment of every model saved in a model folder.
Codes are the values of the ``stype`` band: 0 is the lowest type, and the
legend shows ``code + 1``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.errors import ConfigError, DataError
from ..base.files import write_text_atomic
from ..base.manifest import sha256_json
from ..base.palette import TYPE_COLOURS
from .targets import N_TYPES, TYPOLOGY_SEED, VEGETATION_LAYERS, fit_typology

SCHEMA = 1
METHOD = "data/targets.fit_typology"
TYPOLOGY_FILE = "typology.json"
PROJECT_TYPOLOGY = "project-2026.json"
CHOICES = ("own", "project")  # and a path: the typology.json of an earlier model
VARIABLES = (*(f"share_{layer}" for layer in VEGETATION_LAYERS), "cover", "log1p(height)")
REQUIRED = ("schema", "id", "method", "seed", "variables", "parameters", "classes", "source", "sha256")


def typologies_dir() -> Path:
    """The folder of the typologies shipped with the package (``data/typologies``)."""
    return Path(__file__).resolve().parent / "typologies"


def profile(data: pd.DataFrame) -> np.ndarray:
    """The values a typology clusters: the share of returns in each vegetation layer, cover, log(1 + height)."""
    missing = [c for c in (*(f"share_{layer}" for layer in VEGETATION_LAYERS), "cover", "height") if c not in data]
    if missing:
        raise DataError(f"the cells lack the columns a typology needs: {', '.join(missing)}")
    return np.column_stack([data[[f"share_{layer}" for layer in VEGETATION_LAYERS]].to_numpy(dtype=float),
                            data["cover"].to_numpy(dtype=float), np.log1p(data["height"].to_numpy(dtype=float))])


def _sealed(body: dict[str, Any], kind: str) -> dict[str, Any]:
    """``body`` with its sha256 (of everything but ``id`` and ``sha256``) and its id."""
    content = {"schema": SCHEMA, **{key: value for key, value in body.items() if key not in ("id", "sha256", "schema")}}
    digest = sha256_json(content)
    return {"schema": SCHEMA, "id": f"{kind}-{digest[:8]}", **{k: v for k, v in content.items() if k != "schema"},
            "sha256": digest}


def _codes(parameters: Mapping[str, Any], data: pd.DataFrame) -> np.ndarray:
    mean, scale = np.asarray(parameters["mean"], float), np.asarray(parameters["scale"], float)
    centres, rank = np.asarray(parameters["centres"], float), np.asarray(parameters["rank"], int)
    z = (profile(data) - mean) / scale
    distance = ((z[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return np.asarray(rank[distance.argmin(axis=1)], dtype=np.int64)


def assign_types(record: Mapping[str, Any], data: pd.DataFrame) -> np.ndarray:
    """The type code of every cell under a typology: its nearest centre, numbered as the typology numbers it."""
    return _codes(record["parameters"], data)


def class_name(code: int, height: float, cover: float) -> str:
    """The name of a type from the mean LiDAR height and cover of its cells (the legend shows ``code + 1``)."""
    return f"{code + 1}: {height:.0f} m tall, {cover:.0%} cover"


def type_stats(data: pd.DataFrame, codes: np.ndarray) -> dict[int, dict[str, float]]:
    """Cells and mean height, cover and shrub of each type present, from cells and their codes."""
    frame = pd.DataFrame({"code": codes, "height": data["height"].to_numpy(float),
                          "cover": data["cover"].to_numpy(float), "shrub": data["shrub"].to_numpy(float)})
    grouped = frame.groupby("code").agg(cells=("height", "size"), height=("height", "mean"),
                                        cover=("cover", "mean"), shrub=("shrub", "mean"))
    return {int(str(code)): {str(k): float(v) for k, v in row.items()} for code, row in grouped.iterrows()}


def fit_own(data: pd.DataFrame, landscapes: Sequence[str], *, n_types: int = N_TYPES,
            seed: int = TYPOLOGY_SEED) -> dict[str, Any]:
    """A typology fitted on these cells (``fit_typology``), as a record with its classes and source."""
    from .. import __version__  # noqa: PLC0415

    return typology_record(fit_typology(data, n_types, seed), data, kind="own", landscapes=landscapes, seed=seed,
                           package_version=__version__)


def typology_record(typology: Any, data: pd.DataFrame, *, kind: str, landscapes: Sequence[str], seed: int,
                    package_version: str) -> dict[str, Any]:
    """The record of a fitted ``data.targets.Typology`` and the cells it was fitted on."""
    rank = [int(v) for v in typology.rank]
    parameters: dict[str, Any] = {
        "mean": [_digits(v) for v in typology.scaler.mean_], "scale": [_digits(v) for v in typology.scaler.scale_],
        "centres": [[_digits(v) for v in row] for row in typology.clusters.cluster_centers_], "rank": rank,
    }
    codes = _codes(parameters, data)
    stats = type_stats(data, codes)
    classes = []
    for code in range(len(rank)):
        row = stats.get(code, {"cells": 0.0, "height": float("nan"), "cover": float("nan"), "shrub": float("nan")})
        classes.append({"code": code, "name": class_name(code, row["height"], row["cover"]) if row["cells"] else
                        f"{code + 1}: no cell", "colour": TYPE_COLOURS[code % len(TYPE_COLOURS)],
                        "cells": int(row["cells"]), "height": _plain(row["height"]), "cover": _plain(row["cover"]),
                        "shrub": _plain(row["shrub"])})
    body = {"method": METHOD, "seed": int(seed), "n_types": len(classes), "variables": list(VARIABLES),
            "parameters": parameters, "classes": classes,
            "source": {"kind": kind, "landscapes": list(landscapes), "cells": int(len(data)),
                       "package_version": package_version}}
    return _sealed(body, kind)


def _digits(value: float) -> float:
    """``value`` to 12 significant digits: k-means on several threads varies in the last bits of its centres,
    which would otherwise change the sha256, and so the id, of the same fit."""
    return float(f"{float(value):.12g}")


def _plain(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 6)


def check_typology(record: Any, where: str) -> dict[str, Any]:
    """A typology record checked: schema, fields, and a sha256 that matches its content; DataError otherwise."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise DataError(f"{where} is not a typology file of schema {SCHEMA}")
    missing = [key for key in REQUIRED if key not in record]
    if missing:
        raise DataError(f"{where} lacks {', '.join(missing)}")
    content = {key: value for key, value in record.items() if key not in ("id", "sha256")}
    if sha256_json(content) != record["sha256"]:
        raise DataError(f"{where} was changed after it was written: its sha256 does not match")
    if not str(record["id"]).endswith(str(record["sha256"])[:8]):
        raise DataError(f"{where}: its id {record['id']} does not end with its sha256")
    if list(record["variables"]) != list(VARIABLES):
        raise DataError(f"{where} clusters {record['variables']}, not the variables of this version")
    return record


def read_typology(path: str | Path) -> dict[str, Any]:
    """A typology file, checked (``check_typology``); ConfigError when it is missing or not JSON."""
    path = Path(path)
    if path.is_dir():
        path = path / TYPOLOGY_FILE  # a model folder holds its typology
    if not path.is_file():
        raise ConfigError(f"typology file not found: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path} is not a readable typology file: {exc}") from exc
    return check_typology(record, str(path))


def write_typology(record: Mapping[str, Any], path: str | Path) -> Path:
    """Write a typology record as JSON, through a part file."""
    return write_text_atomic(path, json.dumps(dict(record), indent=2))


def project_typology() -> dict[str, Any]:
    """The project's typology shipped with the package; ConfigError when this installation lacks it."""
    path = typologies_dir() / PROJECT_TYPOLOGY
    if not path.is_file():
        raise ConfigError(f"the project typology {PROJECT_TYPOLOGY} is not part of this installation: "
                          "use --typology own, or a typology.json of an earlier model")
    return read_typology(path)


def resolve_typology(choice: str, data: pd.DataFrame, landscapes: Sequence[str]) -> dict[str, Any]:
    """The typology of a new model: ``own`` (fitted on ``data``), ``project``, or the path of a typology file."""
    if choice == "own":
        return fit_own(data, landscapes)
    if choice == "project":
        return project_typology()
    return read_typology(choice)


def class_names(record: Mapping[str, Any]) -> dict[int, str]:
    """The legend of a typology: code -> name."""
    return {int(c["code"]): str(c["name"]) for c in record["classes"]}


__all__ = [
    "CHOICES",
    "METHOD",
    "PROJECT_TYPOLOGY",
    "SCHEMA",
    "TYPOLOGY_FILE",
    "VARIABLES",
    "assign_types",
    "check_typology",
    "class_name",
    "class_names",
    "fit_own",
    "profile",
    "project_typology",
    "read_typology",
    "resolve_typology",
    "type_stats",
    "typology_record",
    "typologies_dir",
    "write_typology",
]
