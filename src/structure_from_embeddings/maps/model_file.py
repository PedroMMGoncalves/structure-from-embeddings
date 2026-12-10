"""The trained map model and its file.

``train_model`` fits one model per output on the built landscapes, and
``save_model`` writes it so that many maps can be made from one training run
(``sfe map train``, then ``sfe map predict --model-file``). The file is a pickle of
``TrainedModel`` in a payload with a format number: a file from an earlier
version of the package, whose classes lived elsewhere, is refused with a
message that says to retrain.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..base.errors import ConfigError, DataError
from ..base.files import atomic_path
from ..data.embeddings import embedding_columns
from ..data.landscapes import Landscape
from ..data.loading import load_landscapes
from ..data.subsample import TRAINING_SAMPLE_SEED, cap_per_landscape
from ..data.targets import type_summary
from ..methods.models import fit_outputs

MODEL_FORMAT = 2


@dataclass(frozen=True)
class TrainedModel:
    """Fitted models for every output, with what is needed to describe a map."""

    kind: str
    features: tuple[str, ...]
    models: dict[str, Any]
    landscapes: tuple[str, ...]
    cells: int
    types: dict[int, dict[str, float]]
    created: str
    version: str
    bands: Any = None  # methods.confidence.Bands from ``sfe map train --confidence``; None in older files

    def type_names(self) -> dict[int, str]:
        """A short description of each structure type from its LiDAR means."""
        return {
            index: f"{index + 1}: {row['height']:.0f} m tall, {row['cover']:.0%} cover"
            for index, row in sorted(self.types.items())
        }

    def product_record(self) -> dict[str, Any]:
        """What the sidecar of a product adds about the model; nothing for a model file (a model folder adds more)."""
        return {}

    def typology_id(self) -> str | None:
        """The id of the typology the types follow, which type layers name; None for a model file."""
        return None


def train_model(
    training: Sequence[Landscape],
    data_root: str | Path,
    *,
    kind: str = "trees",
    max_train_cells: int | None = None,
    confidence: int = 0,
    log: Callable[[str], None] = print,
) -> TrainedModel:
    """Train on the given built landscapes and return the fitted models.

    With ``confidence`` (ensemble members, at least 2) the model also carries
    90% bands for cover and height (``methods.confidence.fit_bands``), which takes
    about ``confidence + 1`` fits per training landscape.
    """
    from .. import __version__  # noqa: PLC0415

    if not training:
        raise DataError("no training landscape given")
    data = load_landscapes(list(training), data_root)
    features = embedding_columns(data)
    summary = type_summary(data)
    types: dict[int, dict[str, float]] = {
        int(str(index)): {str(key): float(value) for key, value in row.items()}
        for index, row in summary.iterrows()
    }
    bands = None
    if confidence:
        from ..methods.confidence import fit_bands  # noqa: PLC0415

        log(f"fitting 90% bands with {confidence} ensemble members, each landscape left out in turn")
        bands = fit_bands(data, features, kind, members=confidence, max_train_cells=max_train_cells,
                          crs_of={ls.name: ls.crs for ls in training}, log=log)
    data = cap_per_landscape(data, max_train_cells, seed=TRAINING_SAMPLE_SEED)
    log(f"training {kind} on {len(data)} cells from {len(training)} landscape(s)")
    return TrainedModel(
        kind=kind,
        features=tuple(features),
        models=fit_outputs(data, features, kind),
        landscapes=tuple(ls.name for ls in training),
        cells=int(len(data)),
        types=types,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        version=__version__,
        bands=bands,
    )


def save_model(model: TrainedModel, path: str | Path) -> Path:
    """Write a trained model to disk for reuse by ``sfe map predict``."""
    import joblib  # noqa: PLC0415

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part:
        joblib.dump({"format": MODEL_FORMAT, "model": model}, str(part), compress=3)
    return path


def load_model(path: str | Path) -> TrainedModel:
    """Read a model written by ``save_model``.

    The file is a Python pickle: load only files you or a colleague produced
    with this package. A file from another format version is refused, because
    the fitted estimators may not behave the same; a file whose classes no
    longer exist (format 1) gets the message to retrain.
    """
    import joblib  # noqa: PLC0415

    path = Path(path)
    if not path.is_file():
        raise DataError(f"model file not found: {path}")
    try:
        payload = joblib.load(path)
    except (ImportError, AttributeError) as exc:  # ModuleNotFoundError is an ImportError
        raise ConfigError(f"{path} was written by an earlier version of structure-from-embeddings "
                          "(model-file format 1): train it again with sfe map train") from exc
    except Exception as exc:  # noqa: BLE001 - any unreadable file is a data error
        raise DataError(f"{path} is not a readable model file: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != MODEL_FORMAT:
        raise ConfigError(f"{path} was not written by this version of structure-from-embeddings: train it again "
                          "with sfe map train")
    model = payload.get("model")
    if not isinstance(model, TrainedModel):
        raise ConfigError(f"{path} does not hold a trained model")
    return model


__all__ = ["MODEL_FORMAT", "TrainedModel", "load_model", "save_model", "train_model"]
