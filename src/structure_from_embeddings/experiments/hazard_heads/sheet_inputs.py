"""The inputs of the map sheet of a test landscape from a file of per-cell predictions (``sfe figures map-sheet``).

- ``read_predictions``: a file of predictions of any head, with the predicted
  cover and height (``cover_hat``, ``height_hat``; ``pred_cover``,
  ``pred_height`` as the test in space writes them) and either a ``cell_id``
  or an index that numbers the rows of a cells table (the base meta of the
  hazard heads, ``c_meta.parquet``), which then gives the cell, the landscape
  and, when it has them, the LiDAR cover and height and the forest type. Only
  the row groups of the cells table that hold those rows are read.
- ``landscape_cells``: the cells of one landscape from its main table (the
  LiDAR targets and the cell centres) and the forest type of its land-cover
  reference (``reference_40m.parquet``, searched in the reference root, then
  the data roots); without a reference no cell has a forest type.
- ``lidar_of``: the LiDAR cover, height and forest type of the predicted
  cells, from the predictions when they carry them, else from each
  landscape's tables.
- ``terrain_file``: the landscape's ``mdt_2m.tif`` in the first root that has it.
- ``prediction_note``: how the prediction was made, in plain words, from the
  run record beside the predictions: the ``hat_<name>.json`` of a hazard
  head (its model, predictors and folds, through ``MODEL_WORDS`` and
  ``BLOCK_WORDS``) or the ``manifest.json`` of a package run; the variant
  name goes to the manifest of the sheet only (``record_head``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...base.errors import ConfigError, DataError
from ...data.landscapes import Landscape
from ...methods.hazard import forest_type
from .base import FOLDS, panel_folds
from .roots import HeadRoots

ALIASES = {"pred_cover": "cover_hat", "pred_height": "height_hat", "type": "forest_type"}
META_COLUMNS = ("cell_id", "landscape", "row", "col", "cover", "height", "type", "forest_type", "panel")
REFERENCE = "reference_40m.parquet"
TERRAIN = "mdt_2m.tif"
CELL_KEEP = ("cell_id", "row", "col", "x_center", "y_center", "cover", "height")
# the note under the map in plain words: the model of a head kind (or of the --model of a test), and each predictor
# block: its words and whether it is an input of its own (True) or an addition to the inputs (False)
MODEL_WORDS = {
    "trees": "gradient-boosted trees", "reference": "gradient-boosted trees",
    "fine": "gradient-boosted trees on 10 m cells", "derived": "a model derived from other heads",
    "mlp": "a neural network", "net": "a neural network", "ridge": "a ridge regression",
    "temporal": "a temporal neural network over the yearly embeddings",
}
BLOCK_WORDS = {
    "emb": ("the satellite embeddings", True), "ae": ("the AlphaEarth embeddings", True),
    "te": ("the TESSERA embeddings", True), "s2": ("a Sentinel-2 summary", True),
    "chm": ("the ETH canopy height map", True), "ctx": ("neighbourhood", False), "type": ("forest type", False),
    "fire": ("fire history", False), "terrain": ("terrain", False), "traj": ("yearly trajectory", False),
    "trajpast": ("yearly trajectory up to the survey", False), "s2ctx": ("Sentinel-2 neighbourhood", False),
}
PREDICTOR_WORDS = {"embeddings": "the satellite embeddings", "alphaearth": "the AlphaEarth embeddings",
                   "tessera": "the TESSERA embeddings", "sentinel2": "a Sentinel-2 summary"}


def _landscape_of(cell_ids: pd.Series) -> pd.Series:
    return cell_ids.astype(str).str.rsplit(":", n=2).str[0]


def meta_rows(path: Path, rows: np.ndarray) -> pd.DataFrame:
    """The ``rows`` (positions) of a cells table, with its columns of ``META_COLUMNS``, reading only the row
    groups that hold them; ``cell_id`` composed from landscape, row and column when the table has those."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    if not path.is_file():
        raise DataError(f"{path} not found: give the cells table whose rows the predictions number")
    source = pq.ParquetFile(path)
    names = set(source.schema_arrow.names)
    columns = [c for c in META_COLUMNS if c in names]
    if {"landscape", "row", "col"} <= names and "cell_id" in columns:
        columns.remove("cell_id")
    if "cell_id" not in columns and not {"landscape", "row", "col"} <= names:
        raise DataError(f"{path} has neither cell_id nor landscape, row and col")
    total = source.metadata.num_rows
    if len(rows) and (rows.min() < 0 or rows.max() >= total):
        raise DataError(f"the predictions number rows up to {rows.max()}, and {path} has {total}")
    order = np.argsort(rows, kind="stable")
    wanted = rows[order]
    parts, start = [], 0
    for group in range(source.num_row_groups):
        size = source.metadata.row_group(group).num_rows
        lo, hi = np.searchsorted(wanted, [start, start + size])
        if hi > lo:
            table = source.read_row_group(group, columns=columns)
            parts.append(table.take(pa.array(wanted[lo:hi] - start)).to_pandas())
        start += size
    found = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    for column in found.columns:
        if isinstance(found[column].dtype, pd.CategoricalDtype):
            found[column] = found[column].astype(object)
    if "cell_id" not in found.columns:
        found["cell_id"] = (found["landscape"].astype(str) + ":r" + found["row"].astype(int).astype(str) + ":c"
                            + found["col"].astype(int).astype(str))
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return found.iloc[back].reset_index(drop=True)


def read_predictions(path: Path, meta: Path | None = None) -> pd.DataFrame:
    """The predictions of ``path`` (see the module): ``cell_id``, ``landscape``, ``cover_hat``, ``height_hat``
    and, when known, ``cover``, ``height`` and ``forest_type``."""
    if not path.is_file():
        raise DataError(f"{path} not found: give a file of per-cell predictions")
    frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    frame = frame.rename(columns={k: v for k, v in ALIASES.items() if k in frame.columns and v not in frame.columns})
    missing = [c for c in ("cover_hat", "height_hat") if c not in frame.columns]
    if missing:
        raise DataError(f"{path} has no columns {', '.join(missing)} (or pred_cover, pred_height)")
    if "cell_id" not in frame.columns:
        if meta is None:
            raise ConfigError(f"{path} has no cell_id: give --cells-meta, the cells table whose rows its index numbers "
                              "(the base meta of the hazard heads)")
        index = np.asarray(frame.index, dtype=np.int64)
        cells = meta_rows(meta, index).rename(columns={"type": "forest_type"})
        frame = pd.concat([cells, frame[["cover_hat", "height_hat"]].reset_index(drop=True)], axis=1)
    if "landscape" not in frame.columns:
        frame["landscape"] = _landscape_of(frame["cell_id"])
    if "forest_type" in frame.columns:
        frame["forest_type"] = frame["forest_type"].astype(object).where(frame["forest_type"].notna(), "")
    return frame


def reference_file(name: str, roots: HeadRoots) -> Path | None:
    """The landscape's land-cover reference in the reference root or a data root; None when none has it."""
    root = roots.first(lambda r: (r / name / REFERENCE).is_file(), reference_first=True)
    return None if root is None else root / name / REFERENCE


def terrain_file(name: str, roots: HeadRoots) -> Path | None:
    """The landscape's terrain model in a data root or the reference root; None when none has it."""
    root = roots.first(lambda r: (r / name / TERRAIN).is_file()) or (
        roots.reference if (roots.reference / name / TERRAIN).is_file() else None)
    return None if root is None else root / name / TERRAIN


def landscape_cells(landscape: Landscape, roots: HeadRoots) -> pd.DataFrame:
    """The scored cells of a landscape (``CELL_KEEP`` and ``forest_type``, empty without a forest type)."""
    from ...data.tables import read_main_table  # noqa: PLC0415
    from ...data.targets import derive_targets  # noqa: PLC0415

    table = derive_targets(read_main_table(landscape, roots.table_root(landscape)), landscape.min_returns)
    cells = table[[c for c in CELL_KEEP if c in table.columns]].copy()
    reference = reference_file(landscape.name, roots)
    if reference is None:
        cells["forest_type"] = ""
        return cells
    codes = pd.read_parquet(reference, columns=["cell_id", "cos_n4"])
    cells = cells.merge(codes, on="cell_id", how="left")
    if len(cells) != len(table):
        raise DataError(f"{reference}: a cell_id repeats")
    cells["forest_type"] = forest_type(cells["cos_n4"].fillna(""))
    return cells.drop(columns="cos_n4")


def lidar_of(predictions: pd.DataFrame, registry: Mapping[str, Landscape], roots: HeadRoots) -> pd.DataFrame:
    """The predictions with the LiDAR ``cover``, ``height`` and ``forest_type`` of their cells: their own when
    they carry them, else read from each landscape's tables."""
    if {"cover", "height", "forest_type"} <= set(predictions.columns):
        return predictions
    parts = []
    for name, part in predictions.groupby("landscape", sort=False):
        if name not in registry:
            raise ConfigError(f"the predictions hold landscape {name!r}, in no --registry")
        cells = landscape_cells(registry[str(name)], roots)[["cell_id", "cover", "height", "forest_type"]]
        keep = part.drop(columns=[c for c in ("cover", "height", "forest_type") if c in part.columns])
        parts.append(keep.merge(cells, on="cell_id", how="inner"))
    return pd.concat(parts, ignore_index=True)


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def head_words(spec: Mapping[str, Any]) -> str:
    """``Predicted by <model> on <inputs> with <extras>`` in plain words, from ``MODEL_WORDS`` and
    ``BLOCK_WORDS`` (a block without words keeps its name)."""
    model = MODEL_WORDS.get(str(spec.get("kind", "trees")), "a model")
    blocks = [str(b) for b in spec.get("x", ("emb",))]
    inputs = [BLOCK_WORDS.get(b, (b, True))[0] for b in blocks if BLOCK_WORDS.get(b, (b, True))[1]]
    extras = [BLOCK_WORDS[b][0] for b in blocks if b in BLOCK_WORDS and not BLOCK_WORDS[b][1]]
    text = f"Predicted by {model} on {_listed(inputs) if inputs else 'the satellite embeddings'}"
    return f"{text} with {_listed(extras)}" if extras else text


def record_head(record: Path | None) -> str | None:
    """The variant name of a head's run record (``hat_<name>.json``), for the manifest; None for another record."""
    if record is None or not record.is_file():
        return None
    try:
        found = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record.stem.removeprefix("hat_") if isinstance(found, dict) and isinstance(found.get("spec"), dict) else None


def _head_note(spec: Mapping[str, Any], label: str, predictions: pd.DataFrame, meta: Path | None,
               landscape: str) -> str:
    head = head_words(spec)
    if spec.get("holdout"):
        return f"{head}: one model, fitted without {int(spec['holdout'])} hold-out landscapes."
    if spec.get("transfer"):
        return f"{head}: one model fitted on the landscapes of its training, applied to other regions."
    panel = sorted(str(n) for n in predictions["landscape"].unique())
    folds = panel_folds(panel)
    outside = sum(1 for n in panel if folds[n] != folds.get(landscape, -1))
    reserve = int(spec["reserve"]) if spec.get("reserve") else _reserve_count(meta)
    extra = f" and {reserve} reserve landscapes" if reserve else ""
    return (f"{head}, fitted in {FOLDS} folds of whole landscapes: {label} was predicted by the model of its fold, "
            f"fitted on the {outside} landscapes of the other folds{extra}; this landscape was not used in "
            "training.")


def _reserve_count(meta: Path | None) -> int:
    """The landscapes of a cells table outside its panel; 0 without a table or a ``panel`` column."""
    if meta is None or not meta.is_file():
        return 0
    import pyarrow.compute as pc  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    if not {"panel", "landscape"} <= set(pq.ParquetFile(meta).schema_arrow.names):
        return 0
    table = pq.read_table(meta, columns=["landscape", "panel"], read_dictionary=["landscape"])
    outside = pc.filter(table["landscape"].cast("string"), pc.invert(table["panel"]))
    return len(pc.unique(outside))


def prediction_note(record: Path | None, predictions: pd.DataFrame, landscape: str, label: str,
                    meta: Path | None = None) -> str:
    """How the predictions of ``landscape`` were made, from their run record (see the module)."""
    if record is None or not record.is_file():
        where = f" ({record.name} not found)" if record is not None else ""
        return f"How the predictions were made is not recorded{where}."
    try:
        found = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{record} is not a readable run record: {exc}") from exc
    if not isinstance(found, dict):
        raise ConfigError(f"{record} is not a run record (not a JSON object)")
    if isinstance(found.get("spec"), dict):
        return _head_note(found["spec"], label, predictions, meta, landscape)
    command = str(found.get("command") or "")
    config: dict[str, Any] = found["config"] if isinstance(found.get("config"), dict) else {}
    if command == "evaluate hazard":
        count = int(predictions["landscape"].nunique())
        model = MODEL_WORDS.get(str(config.get("model", "trees")), "a model")
        inputs = PREDICTOR_WORDS.get(str(config.get("predictors", "embeddings")), "the satellite embeddings")
        return (f"Predicted by {model} on {inputs}, each landscape held out in turn: {label} was predicted by a "
                f"model fitted on the other {count - 1} landscapes; this landscape was not used in training.")
    return f"Predicted by sfe {command}." if command else f"{record.name} does not say how the predictions were made."


def default_record(predictions: Path) -> Path:
    """The run record of a predictions file: ``<stem>.json`` beside it, else the ``manifest.json`` of its folder."""
    own = predictions.with_suffix(".json")
    return own if own.is_file() else predictions.parent / "manifest.json"


__all__ = [
    "ALIASES",
    "BLOCK_WORDS",
    "CELL_KEEP",
    "META_COLUMNS",
    "MODEL_WORDS",
    "PREDICTOR_WORDS",
    "REFERENCE",
    "TERRAIN",
    "default_record",
    "head_words",
    "landscape_cells",
    "lidar_of",
    "meta_rows",
    "prediction_note",
    "read_predictions",
    "record_head",
    "reference_file",
    "terrain_file",
]
