"""Check a request of ``sfe evaluate structure`` before any table is read.

``plan_structure`` returns a ``StructurePlan``: the landscapes to load, the
experiments, models, test-only and pool landscapes, the landscapes that
define the structure types, and the side files the requested branches read,
every one of them checked so that no error waits for the first fit.
``run.run_structure`` runs the plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ...base.errors import ConfigError, DataError
from ...data.landscapes import DEFAULT_CRS, Landscape
from ...data.tables import require_table
from ...methods.models import MISSING_VALUE_KINDS
from ...methods.predictors import survey_key
from ..routing import EXPERIMENTS, kinds_for


@dataclass(frozen=True)
class StructurePlan:
    """A checked request: the landscapes to load and the experiments to run on them.

    ``landscapes`` keeps the pool landscapes only when a scaling experiment is
    requested; ``by_name`` holds every landscape given, pool included.
    ``type_reference`` names the landscapes whose cells define the structure
    types.
    """

    landscapes: tuple[Landscape, ...]
    experiments: tuple[str, ...]
    models: tuple[str, ...]
    test_only: tuple[str, ...]
    cos_path: Path
    pool: tuple[str, ...]
    scaling_runs: tuple[str, ...]
    by_name: dict[str, Landscape]
    type_reference: tuple[str, ...]


def plan_structure(
    landscapes: Sequence[Landscape],
    *,
    experiments: Sequence[str],
    models: Sequence[str],
    test_only: Sequence[str],
    cos_path: str | Path,
    data_root: str | Path,
    type_reference: Sequence[str] | None = None,
) -> StructurePlan:
    """Check the request before any table is read, so that no error waits for the first fit.

    ``test_only`` names the landscapes the ``transfer`` experiment predicts
    from a model trained on all the others. They are left out of every other
    experiment, so those stay comparable with a run that never had them.
    Pool landscapes train the scaling test only, and are dropped when no
    scaling experiment is requested.

    ``type_reference`` names the landscapes that define the structure types
    (``data.loading.load_landscapes(reference=...)``); each must be a selected
    landscape that may train, neither test-only nor pool. None or empty keeps
    the default: every selected landscape that is neither test-only nor pool.
    Giving the same names to runs with different training sets keeps one
    typology across them.

    Besides the experiments and the pool, the plan checks the test-only
    names (and that transfer has some), the CRS of the land-cover branch,
    the side files of the requested branches (the baselines and feature
    tables, ``data.tables.require_table``, and the COS map), and that
    ``scaling-origin`` with a model that cannot take a missing value has an
    origin density for every landscape: a survey without pool landscapes has
    none (``methods.predictors.origin_features``).
    """
    unknown = [e for e in experiments if e not in EXPERIMENTS]
    if unknown:
        raise ConfigError(f"unknown experiment(s) {unknown}; choose from {EXPERIMENTS}")
    # pool landscapes train the scaling test only; they never define the types
    by_name = {ls.name: ls for ls in landscapes}
    scaling_runs = [e for e in experiments if e.startswith("scaling")]
    pool = [ls.name for ls in landscapes if ls.pool]
    if scaling_runs and not pool:
        raise ConfigError("the scaling experiment needs pool landscapes (see sfe data sample)")
    if pool and not scaling_runs:
        landscapes = [ls for ls in landscapes if not ls.pool]
        pool = []
    unknown_tests = [n for n in test_only if n not in {ls.name for ls in landscapes}]
    if unknown_tests:
        raise ConfigError(f"test-only landscape(s) not selected: {unknown_tests}")
    if "transfer" in experiments and not test_only:
        raise ConfigError("the transfer experiment needs test-only landscapes")
    trainable = [ls.name for ls in landscapes if ls.name not in set(test_only) and not ls.pool]
    reference = list(type_reference or trainable)
    refused = [n for n in reference if n not in trainable]
    if refused:
        raise ConfigError(f"type reference landscape(s) {refused} are not selected landscapes that may train "
                          "(neither test-only nor pool)")
    _check_side_inputs(landscapes, experiments, test_only, Path(cos_path), data_root)
    _check_origin_density(landscapes, experiments, models)
    return StructurePlan(
        landscapes=tuple(landscapes),
        experiments=tuple(experiments),
        models=tuple(models),
        test_only=tuple(test_only),
        cos_path=Path(cos_path),
        pool=tuple(pool),
        scaling_runs=tuple(scaling_runs),
        by_name=by_name,
        type_reference=tuple(reference),
    )


def _check_origin_density(landscapes: Sequence[Landscape], experiments: Sequence[str], models: Sequence[str]) -> None:
    """A ConfigError when scaling-origin fits a model that needs every value and a survey has no pool landscape."""
    if "scaling-origin" not in experiments:
        return
    (kind,) = kinds_for("scaling-origin", models)
    if kind in MISSING_VALUE_KINDS:
        return
    pooled = {survey_key(ls) for ls in landscapes if ls.pool}
    lacking = sorted({survey_key(ls) for ls in landscapes if not ls.pool} - pooled)
    if lacking:
        raise ConfigError(
            f"scaling-origin with {kind}: the landscapes of survey(s) {lacking} would have no origin density, "
            f"because no pool landscape of their survey is loaded, and {kind} cannot take a missing value; give "
            "their pool registries with --registry, or fit trees (--models trees)")


def _check_side_inputs(landscapes: Sequence[Landscape], experiments: Sequence[str], test_only: Sequence[str],
                       cos_path: Path, data_root: str | Path) -> None:
    """The CRS and the side files the requested branches read: a ConfigError or DataError before any fit."""
    panel = [ls for ls in landscapes if not ls.pool]
    trained = [ls for ls in panel if ls.name not in set(test_only)]
    if "landcover" in experiments:
        outside = [ls.name for ls in trained if ls.crs != DEFAULT_CRS]
        if outside:
            raise ConfigError(
                f"the land-cover map covers mainland Portugal only; leave out {outside} "
                "for the landcover experiment"
            )
        if not cos_path.is_file():
            raise DataError(f"the land-cover map {cos_path} not found; give it with --cos")
    for experiment, table, needed in (("baselines", "baselines", trained), ("features", "features", panel)):
        if experiment in experiments:
            for landscape in needed:
                require_table(landscape, data_root, table)


__all__ = ["StructurePlan", "plan_structure"]
