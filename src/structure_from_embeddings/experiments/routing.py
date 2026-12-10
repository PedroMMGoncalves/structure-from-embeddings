"""Which models each structure experiment fits, and the records a run keeps of it.

``sfe evaluate structure --models`` names the models. Most experiments fit each of them;
some always fit the gradient-boosted trees; those that need class
probabilities fit the one model named, unless it is the linear probe
(``ROUTING``). The manifest of a run records the models each requested
experiment fitted (``routing_record``) and its seeds (``seeds_record``).
"""

from __future__ import annotations

from collections.abc import Sequence
from inspect import signature
from typing import Any

from ..data.subsample import TRAINING_SAMPLE_SEED
from ..data.targets import TYPOLOGY_SEED
from ..methods.stats import BLOCK_BOOTSTRAP_SEED
from .structure.calibration import calibration
from .structure.curve import learning_curve
from .structure.heldout import within_landscape
from .structure.layers import LAYER_SEEDS
from .structure.reliability import reliability
from .structure.scaling import scaling

EXPERIMENTS = (
    "within", "unseen", "transfer", "curve", "sources", "landcover", "baselines", "layers",
    "features", "reliability", "classes", "calibration", "scaling", "scaling-origin",
)
# every: each model of --models; trees: the gradient-boosted trees whatever --models
# says; single: the one model named when it gives class probabilities, else the trees
ROUTING: dict[str, str] = {
    "within": "every", "unseen": "every", "transfer": "every", "curve": "every",
    "sources": "every", "baselines": "trees", "features": "trees", "landcover": "trees",
    "layers": "trees", "reliability": "trees", "classes": "single", "calibration": "single",
    "scaling": "single", "scaling-origin": "single",
}


def kinds_for(experiment: str, models: Sequence[str]) -> tuple[str, ...]:
    """The models ``experiment`` fits when ``--models`` names ``models``."""
    rule = ROUTING[experiment]
    if rule == "every":
        return tuple(models)
    if rule == "trees":
        return ("trees",)
    # the tests that need class probabilities, which the linear probe does not give
    return (models[0],) if len(models) == 1 and models[0] != "ridge" else ("trees",)


def map_kind(models: Sequence[str]) -> str:
    """The model whose held-out predictions the landscape maps show."""
    return "trees" if "trees" in models else models[0]


def routing_record(experiments: Sequence[str], models: Sequence[str]) -> dict[str, Any]:
    """The models of every requested experiment and of the maps."""
    record: dict[str, Any] = {name: list(kinds_for(name, models)) for name in dict.fromkeys(experiments)}
    return record | {"maps": map_kind(models)}


def _seed(function: Any) -> Any:
    return signature(function).parameters["seed"].default


def seeds_record(experiments: Sequence[str]) -> dict[str, Any]:
    """The seeds of the structure types and of every requested experiment.

    ``training_sample`` draws the capped training cells, ``block_folds`` the
    buffered block folds, ``block_bootstrap`` the intervals of the unseen and
    transfer scores; ``landscape_draws`` seeds the training sets of the curve,
    reliability, calibration and scaling experiments.
    """
    folds = {"block_folds": _seed(within_landscape), "training_sample": TRAINING_SAMPLE_SEED}
    held_out = {"training_sample": TRAINING_SAMPLE_SEED, "block_bootstrap": BLOCK_BOOTSTRAP_SEED}
    per_experiment: dict[str, dict[str, Any]] = {
        "within": {"block_folds": _seed(within_landscape)},
        "unseen": held_out,
        "transfer": held_out,
        "curve": {"training_sample": TRAINING_SAMPLE_SEED, "landscape_draws": _seed(learning_curve)},
        "sources": folds,
        "baselines": folds,
        "features": folds,
        "landcover": folds,
        "layers": {"block_folds": list(LAYER_SEEDS)},
        "reliability": {"landscape_draws": _seed(reliability)},
        "classes": {"training_sample": TRAINING_SAMPLE_SEED},
        "calibration": {"landscape_draws": _seed(calibration)},
        "scaling": {"landscape_draws": _seed(scaling)},
        "scaling-origin": {"landscape_draws": _seed(scaling)},
    }
    return {"typology": TYPOLOGY_SEED} | {name: per_experiment[name] for name in dict.fromkeys(experiments)}


__all__ = ["EXPERIMENTS", "ROUTING", "kinds_for", "map_kind", "routing_record", "seeds_record"]
