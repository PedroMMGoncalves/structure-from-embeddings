"""Apply the model to a place without LiDAR.

``predict_box`` reads the embeddings for any WGS84 box and year and writes a
GeoTIFF with one band per output: canopy cover, canopy height, shrub-layer
density and structure type. The model is either trained on the spot from the
built landscapes or loaded from a file written by ``save_model``, so that many
maps can be made from one training run. The map of a study area, tile by
tile, is ``maps.area_map.predict_area``; its sidecar is made here too
(``structure_record``), so that both products describe a map the same way.

The output is a prediction, not a measurement. It has not been checked
against anything at the target location, and the package has no way yet to
flag where it is unreliable (see docs/SCIENTIFIC_LIMITS.md). The sidecar JSON
written beside the GeoTIFF repeats this.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..base.constants import PT_TM06
from ..base.errors import ConfigError, DataError
from ..base.files import write_text_atomic
from ..data.landscapes import Landscape
from ..geo.area import Grid
from ..geo.grid import CELL_SIZE_M, box_grid
from ..methods.models import predict_outputs
from .geotiff import write_geotiff, write_type_raster
from .model_file import TrainedModel, train_model

if TYPE_CHECKING:
    import pandas as pd

    from ..methods.confidence import Bands

WARNING = (
    "Predicted from satellite embeddings by a model trained on airborne LiDAR elsewhere. "
    "Not validated at this location; no field data. For screening, not for measurement."
)
# the rule of the band a model file stores (methods.confidence.Bands), described in the sidecar of a map with bands
BAND_RULE = (
    "a half-width per class of predicted value (class_widths), stretched by spread / usual spread "
    "where the ensemble spread is above the usual spread of that class in the training landscapes"
)
# The memory of mapping a grid in one pass, when its embeddings are held in memory at 10 m. Measured with
# the package's readers on local stand-ins of AlphaEarth and TESSERA, one thread: peak 2.2 GB for a 100 km2
# grid and 8.6 GB for a 300 km2 area on a 433 km2 grid, i.e. about MEMORY_GB_PER_KM2 per km2 of grid above
# MEMORY_BASE_GB. A study area is mapped one tile at a time (maps.tiles), so this is the need of one tile.
MEMORY_GB_PER_KM2 = 0.02
MEMORY_BASE_GB = 0.25


def predict_box(
    training: Sequence[Landscape],
    data_root: str | Path,
    bbox: tuple[float, float, float, float],
    year: int,
    output: str | Path,
    *,
    kind: str = "trees",
    crs: str = PT_TM06,
    max_train_cells: int | None = None,
    model: TrainedModel | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Map a WGS84 box for ``year`` and return the path of the GeoTIFF.

    With ``model`` (from ``train_model`` or ``load_model``) nothing is trained
    and ``training``, ``kind`` and ``max_train_cells`` are ignored. Otherwise
    the model is trained on the given landscapes first.

    Two files are written beside ``output``: a ``.json`` describing the
    model, the training landscapes, the structure types and the limits of the
    map; and ``_types.tif`` with the structure types as a coloured, labelled
    layer. The ``.png`` preview is drawn by the command
    (``figures.structure.prediction_quicklook``, titled from the ``.json``).
    """
    if model is None:
        model = train_model(
            training, data_root, kind=kind, max_train_cells=max_train_cells, log=log
        )
    else:
        log_model(model, log)
    left, top, n_rows, n_cols = box_grid(bbox, crs)
    rows, cols = (a.ravel() for a in np.mgrid[0:n_rows, 0:n_cols])
    log(f"reading embeddings for {n_rows} x {n_cols} cells, year {year}")
    written, predictions, types_path, type_names = _predict_cells(
        model, rows, cols, left=left, top=top, n_rows=n_rows, n_cols=n_cols, crs=crs, year=year, output=output
    )
    sidecar = _sidecar(model, {"bbox_wgs84": list(bbox), "year": year, "crs": crs}, predictions, types_path,
                       type_names)
    write_text_atomic(written.with_suffix(".json"), json.dumps(sidecar, indent=2))
    log(f"wrote {written}")
    return written


def memory_gb(grid: Grid) -> float:
    """The peak memory of mapping a grid in one pass (one tile of a study area), from the measured rate."""
    return MEMORY_BASE_GB + MEMORY_GB_PER_KM2 * grid.km2


def log_model(model: TrainedModel, log: Callable[[str], None]) -> None:
    """The line that says which model maps: its kind, training landscapes, cells and date."""
    log(
        f"using a {model.kind} model trained on {len(model.landscapes)} landscape(s), "
        f"{model.cells} cells, {model.created}"
    )


def _predict_cells(
    model: TrainedModel,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    crs: str,
    year: int,
    output: str | Path,
) -> tuple[Path, pd.DataFrame, Path, dict[int, str]]:
    """Predict the given cells of a grid and write the map and its types raster."""
    from ..data.embeddings import embedding_table  # noqa: PLC0415

    if getattr(model, "context", None):
        raise ConfigError("this model reads context inputs (neighbourhood, forest type, fire, terrain or years): "
                          "map a study area with --aoi")
    features = list(model.features)
    embeddings = embedding_table(
        rows, cols, left=left, top=top, n_rows=n_rows, n_cols=n_cols, year=year, crs=crs
    )
    missing = [c for c in features if c not in embeddings.columns]
    if missing:
        raise DataError(f"the embeddings lack {len(missing)} column(s) the model was trained on")
    predictions = predict_outputs(model.models, embeddings, features, bands=model.bands)
    grid: dict[str, Any] = {
        "left": left, "top": top, "n_rows": n_rows, "n_cols": n_cols, "crs": crs,
    }
    written = write_geotiff(predictions, rows, cols, output, bands=list(predictions.columns), **grid)
    type_names = model.type_names()
    types_path = write_type_raster(
        predictions, rows, cols, written.with_name(written.stem + "_types.tif"), type_names,
        typology=model.typology_id(), **grid
    )
    return written, predictions, types_path, type_names


def _sidecar(
    model: TrainedModel,
    head: Mapping[str, Any],
    predictions: pd.DataFrame,
    types_path: Path,
    type_names: dict[int, str],
    tail: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The sidecar of a structure map: ``head`` (where and when), the model and its outputs, then ``tail``."""
    cover = predictions["cover"]
    return structure_record(model, head, predicted=int(np.isfinite(cover).sum()),
                            missing=int((~np.isfinite(cover)).sum()), types_raster=types_path.name,
                            type_names=type_names, tail=tail)


def structure_record(
    model: TrainedModel,
    head: Mapping[str, Any],
    *,
    predicted: int,
    missing: int,
    types_raster: str,
    type_names: Mapping[int, str],
    tail: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The sidecar of a structure map from its counts: ``predicted`` cells, ``missing`` (no embeddings) cells.

    ``head`` says where and when, ``tail`` what the product adds (a study
    area's limits and test); between them come the model, the bands, the
    types raster and the structure types.
    """
    return {
        "warning": WARNING,
        **head,
        "cell_size_m": CELL_SIZE_M,
        "model": model.kind,
        "model_trained": model.created,
        "bands": {
            "cover": "canopy cover above 2 m, 0-1",
            "height": "canopy height, m",
            "shrub": "shrub-layer density 0.5-2 m (open land only; unreliable under canopy)",
            "stype": "structure type, 0-based, ordered by mean height",
            **({
                "cover_band": "half-width of the 90% band of cover (cover +/- this)",
                "height_band": "half-width of the 90% band of height, m",
                "type_probability": "probability of the predicted structure type, 0-1",
            } if model.bands is not None else {}),
        },
        **({"confidence": confidence_record(model.bands)} if model.bands is not None else {}),
        "types_raster": types_raster,
        "training_landscapes": list(model.landscapes),
        "training_cells": model.cells,
        "cells_predicted": predicted,
        "cells_without_embeddings": missing,
        "structure_types": {str(index): row for index, row in sorted(model.types.items())},
        "structure_type_names": {str(index): name for index, name in type_names.items()},
        **model.product_record(),
        **(tail or {}),
    }


def confidence_record(bands: Bands) -> dict[str, Any]:
    """The stored band of a model, for a sidecar: its level, members and half-width per class of each target."""
    from ..methods.confidence import class_labels  # noqa: PLC0415

    return {
        "level": bands.level,
        "members": len(bands.members),
        "band": BAND_RULE,
        "class_widths": {
            target: dict(zip(class_labels(target), (float(w) for w in bands.class_widths[target]), strict=True))
            for target in bands.targets
        },
    }


__all__ = [
    "BAND_RULE",
    "MEMORY_BASE_GB",
    "MEMORY_GB_PER_KM2",
    "WARNING",
    "confidence_record",
    "log_model",
    "memory_gb",
    "predict_box",
    "structure_record",
]
