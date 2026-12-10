"""The evaluate commands: the experiments and tests behind the documented results."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from ..base.errors import ConfigError, MissingDependencyError
from ..data.landscapes import choose, load_registry
from ..data.tables import refuse_other_cell_size
from .common import (
    DATA_ROOT_OPTION,
    REGISTRY_OPTION,
    cap,
    comma_list,
    default_data_root,
    default_of,
    default_output,
    year_range,
)
from .groups import evaluate_app

if TYPE_CHECKING:
    from ..base.runs import Run
    from ..experiments.structure.run import StructureRun


@evaluate_app.command("structure")
def evaluate(
    names: list[str] = typer.Argument(None, help="landscape names; all when omitted"),
    experiments: str = typer.Option(
        "within,unseen",
        "--experiments",
        help="comma list of: within, unseen, transfer, curve, sources, landcover, baselines, layers, features, reliability, classes, calibration, scaling, scaling-origin",
    ),
    models: str = typer.Option("ridge,trees", "--models", help="comma list of: ridge, trees, mlp, net"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/evaluation"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    cos: Path | None = typer.Option(
        None, "--cos", help="COS land-cover GeoPackage [default: <data-root>/raw/cos/cos2025v1.gpkg]"
    ),
    max_train_cells: int = typer.Option(
        6000, "--max-train-cells", help="cells per training landscape for the slower models; 0 for all"
    ),
    jobs: int = typer.Option(
        1, "--jobs", help="worker processes for the model fits; scores do not depend on it"
    ),
    test_only: str = typer.Option(
        "",
        "--test-only",
        help="comma list of landscapes never used for training; scored by the transfer experiment",
    ),
    type_reference: str = typer.Option(
        "",
        "--type-reference",
        help="comma list of the landscapes that define the structure types; empty: every selected landscape that "
        "is neither test-only nor pool. The same list gives runs with different training sets one typology",
    ),
    float32: bool = typer.Option(False, "--float32", help="read the tables in single precision (half the memory)"),
    save_cells: bool = typer.Option(
        False,
        "--save-cells",
        help="also write the held-out predictions of every model (cells.parquet) and the structure types (types.csv); needs unseen or transfer",
    ),
) -> None:
    """Run the experiments and write scores, figures and a manifest."""
    from ..base.runs import open_run
    from ..data.landcover import default_cos_path
    from ..experiments.structure.run import (
        STRUCTURE_WARNING,
        plan_structure,
        run_records,
        run_structure,
    )

    arguments = {
        "names": names, "experiments": experiments, "models": models, "output": output,
        "registry": registry, "data_root": data_root, "cos": cos, "max_train_cells": max_train_cells,
        "jobs": jobs, "test_only": test_only, "type_reference": type_reference, "float32": float32,
        "save_cells": save_cells,
    }

    output = default_output(output, "evaluation")
    data_root = default_data_root(data_root)
    chosen = choose(load_registry(registry), names)
    plan = plan_structure(
        chosen,
        experiments=comma_list(experiments),
        models=comma_list(models),
        # landscapes flagged test_only in the registry join those named on the command line
        test_only=sorted(set(comma_list(test_only)) | {ls.name for ls in chosen if ls.test_only}),
        cos_path=cos or default_cos_path(data_root),
        data_root=data_root,
        type_reference=comma_list(type_reference) or None,
    )
    if save_cells and not {"unseen", "transfer"} & set(plan.experiments):
        raise ConfigError("--save-cells needs the unseen or transfer experiment")
    records = run_records(plan, max_train_cells=cap(max_train_cells), jobs=jobs, float32=float32)
    with open_run(
        output / "manifest.json",
        command="evaluate structure",
        config=records["config"],
        arguments=arguments,
        seeds=records["seeds"],
        routing=records["routing"],
        parameters=records["parameters"],
        warnings=[STRUCTURE_WARNING],
    ) as run:
        result = run_structure(
            plan, data_root, max_train_cells=cap(max_train_cells), jobs=jobs, float32=float32,
            log=typer.echo,
        )
        for name, path in result.inputs.items():
            run.add_input(name, path)
        _write_structure(result, run, save_cells=save_cells)
        # what the run adds to its parameters (the type-to-group maps); the manifest reads them when written
        records["parameters"].update(result.parameters)
    typer.echo(f"wrote {output}")


def _write_structure(result: StructureRun, run: Run, *, save_cells: bool) -> None:
    """Write the scores, the summary and the saved cells, then the figures when matplotlib is installed."""
    result.results.to_csv(run.path("results.csv"), index=False)
    run.path("summary.txt").write_text(result.summary, encoding="utf-8")
    if save_cells and result.cells is not None:
        result.cells.to_parquet(run.path("cells.parquet"), index=False)
        result.types.to_csv(run.path("types.csv"))
    try:
        from ..figures import structure

        for drawn in result.maps:
            name = f"maps_{drawn.landscape}"
            run.add_output(name, structure.landscape_maps(
                drawn.cells,
                drawn.predicted,
                result.types,
                run.folder / f"{name}.png",
                title=drawn.title,
                prediction_label=drawn.prediction_label,
                command="sfe evaluate structure",
            ))
        if result.curve is not None:
            run.add_output("curve", structure.learning_curve_figure(
                result.curve, run.folder / "curve.png", title=structure.CURVE_TITLE, command="sfe evaluate structure"))
        if result.layers is not None:
            run.add_output("layers", structure.layer_skill_figure(
                result.layers, run.folder / "layers.png", title=structure.LAYERS_TITLE, command="sfe evaluate structure"))
    except MissingDependencyError as exc:
        typer.secho(f"figures skipped: {exc}", fg=typer.colors.YELLOW, err=True)


@evaluate_app.command("update")
def evaluate_update_command(
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    suffix: str = typer.Option(..., "--pair-suffix", help="old flight of X is named X<suffix>, e.g. _2017"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/update"),
    model: str = typer.Option("trees", "--model", help="ridge, trees, mlp or net"),
    folds: int = typer.Option(5, "--folds", help="landscape folds"),
    targets: str = typer.Option("cover,height,shrub", "--targets", help="comma list of structure targets"),
    save_cells: bool = typer.Option(
        False, "--save-cells", help="also write every held-out cell's predictions to cells.parquet"
    ),
    cluster_km: float = typer.Option(
        5.0, "--cluster-km",
        help="pairs whose boxes lie closer than this (km) form a cluster, held out together; 0: each pair alone",
    ),
) -> None:
    """Test updating an old LiDAR map with embeddings, on landscapes flown twice.

    The folds deal whole clusters of nearby pairs (boxes closer than
    --cluster-km); the manifest records the clusters.
    """
    from ..base.runs import open_run
    from ..experiments.structure.run import STRUCTURE_WARNING
    from ..experiments.update import COVER_CHANGE, HEIGHT_CHANGE, run_update, update_test

    arguments = {
        "registry": registry, "data_root": data_root, "pair_suffix": suffix, "output": output, "model": model,
        "folds": folds, "targets": targets, "save_cells": save_cells, "cluster_km": cluster_km,
    }
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the update test")
    output = default_output(output, "update")
    chosen_targets = tuple(comma_list(targets))
    reg = load_registry(registry)
    seed = default_of(update_test, "seed")  # the landscape folds and the per-fold cap
    parameters = {"max_train_cells": default_of(update_test, "max_train_cells"),
                  "cover_change": COVER_CHANGE, "height_change": HEIGHT_CHANGE}
    with open_run(
        output / "manifest.json",
        command="evaluate update",
        config={"pair_suffix": suffix, "model": model, "folds": folds, "targets": list(chosen_targets),
                "save_cells": save_cells},
        arguments=arguments,
        seeds={"folds": seed, "training_sample": seed},
        routing={"model": model},
        parameters=parameters,
        warnings=[STRUCTURE_WARNING],
    ) as run:
        results = run_update(reg, data_root, suffix, run, kind=model, folds=folds, targets=chosen_targets,
                             save_cells=save_cells, log=typer.echo, cluster_km=cluster_km)
        parameters.update(results.attrs["clusters"])  # read when the manifest is written
    typer.echo(f"wrote {output}")


@evaluate_app.command("hazard")
def evaluate_hazard_command(
    test: str = typer.Option("space", "--test", help="space (landscapes held out in turn) or time (an old map updated)"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    cells: Path | None = typer.Option(
        None, "--cells",
        help="score saved per-cell predictions instead of fitting: the cells.parquet of an earlier space run, "
        "or of `sfe evaluate update --save-cells` (required for --test time)",
    ),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/hazard"),
    model: str = typer.Option("trees", "--model", help="ridge, trees, mlp or net (space test)"),
    max_train_cells: int = typer.Option(
        6000, "--max-train-cells", help="training cells per landscape (space test); 0 for all"
    ),
    predictors: str = typer.Option(
        "embeddings", "--predictors",
        help="space test: embeddings (both), alphaearth, tessera or sentinel2 (needs `sfe data baselines`)",
    ),
    forest: str = typer.Option("diverse", "--forest", help="forest type given to every cell (time test)"),
    reps: int = typer.Option(2000, "--bootstrap", help="bootstrap replicates over landscapes"),
) -> None:
    """Score the structural fire hazard groups of Fernandes (2009) in space or in time.

    Space: each landscape not marked test-only is held out in turn and its
    forest cells (COS 2025, `sfe data reference`) are classified from the
    predicted and from the LiDAR cover and height; the land-cover baseline
    gives each forest type its most common LiDAR hazard group in the other
    landscapes, at the same thresholds. Time: the per-cell predictions of `sfe evaluate update
    --save-cells` are classified into mapped classes and scored against the
    new flight. Every score is repeated for 40/50/60% cover and 6/8/10 m.
    """
    from ..experiments.hazard import run_hazard

    data_root = default_data_root(data_root)
    output = default_output(output, "hazard")
    summary = run_hazard(
        test, registry, data_root, output, cells=cells, model=model,
        max_train_cells=cap(max_train_cells), predictors=predictors, forest=forest, reps=reps,
        arguments={"test": test, "registry": [str(r) for r in registry], "data_root": str(data_root),
                   "cells": str(cells) if cells else None, "output": str(output)},
        log=typer.echo,
    )
    typer.echo(summary)
    typer.echo(f"wrote {output}")


@evaluate_app.command("trajectory")
def evaluate_trajectory_command(
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    suffix: str = typer.Option(..., "--pair-suffix", help="old flight of X is named X<suffix>, e.g. _2017"),
    years: str = typer.Option(..., "--years", help="first-last, the years of the two flights"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/trajectory"),
    model: str = typer.Option("trees", "--model", help="ridge, trees, mlp or net"),
    neural: bool = typer.Option(False, "--neural", help="add the temporal transformer (needs torch)"),
    folds: int = typer.Option(5, "--folds", help="landscape folds"),
    cluster_km: float = typer.Option(
        5.0, "--cluster-km",
        help="pairs whose boxes lie closer than this (km) form a cluster, held out together; 0: each pair alone",
    ),
) -> None:
    """Map age and the full yearly trajectory, on landscapes flown twice.

    The folds deal whole clusters of nearby pairs (boxes closer than
    --cluster-km); the manifest records the clusters.
    """
    from ..base.runs import open_run
    from ..experiments.structure.run import STRUCTURE_WARNING
    from ..experiments.trajectory import run_trajectory, temporal_strategies, trajectory_test

    arguments = {
        "registry": registry, "data_root": data_root, "pair_suffix": suffix, "years": years, "output": output,
        "model": model, "neural": neural, "folds": folds, "cluster_km": cluster_km,
    }
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the trajectory test")
    output = default_output(output, "trajectory")
    reg = load_registry(registry)
    span = year_range(years)
    seed = default_of(trajectory_test, "seed")  # the landscape folds and the per-fold cap
    seeds = {"folds": seed, "training_sample": seed}
    if neural:
        seeds["temporal"] = default_of(temporal_strategies, "seed")
    parameters = {"max_train_cells": default_of(trajectory_test, "max_train_cells")}
    with open_run(
        output / "manifest.json",
        command="evaluate trajectory",
        config={"pair_suffix": suffix, "years": span, "model": model, "folds": folds, "neural": neural},
        arguments=arguments,
        seeds=seeds,
        routing={"model": model},
        parameters=parameters,
        warnings=[STRUCTURE_WARNING],
    ) as run:
        results = run_trajectory(reg, data_root, suffix, run, years=span, kind=model, folds=folds, neural=neural,
                                 log=typer.echo, cluster_km=cluster_km)
        parameters.update(results.attrs["clusters"])  # read when the manifest is written
    typer.echo(f"wrote {output}")


@evaluate_app.command("attribution")
def evaluate_attribution_command(
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/attribution"),
    max_train_cells: int = typer.Option(3000, "--max-train-cells", help="cells per pool landscape; 0 for all"),
) -> None:
    """Relate the common model's errors to vegetation, climate, soil, terrain and novelty.

    The folds deal whole clusters of nearby landscapes (boxes closer than
    5 km); the manifest records the clusters.
    """
    from ..base.runs import open_run
    from ..experiments.attribution import (
        MIN_BLOCK_CELLS,
        common_model_predictions,
        partition,
        run_attribution,
    )
    from ..experiments.structure.run import STRUCTURE_WARNING

    arguments = {"registry": registry, "data_root": data_root, "output": output, "max_train_cells": max_train_cells}
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the attribution test")
    output = default_output(output, "attribution")
    reg = load_registry(registry)
    seed = default_of(common_model_predictions, "seed")  # the pool cap and the novelty sample
    parameters: dict[str, object] = {"folds": default_of(partition, "folds"), "min_block_cells": MIN_BLOCK_CELLS}
    with open_run(
        output / "manifest.json",
        command="evaluate attribution",
        config={"max_train_cells": cap(max_train_cells)},
        arguments=arguments,
        seeds={"training_sample": seed, "novelty": seed, "folds": default_of(partition, "seed")},
        routing={"model": "trees"},
        parameters=parameters,
        warnings=[STRUCTURE_WARNING],
    ) as run:
        blocks = run_attribution(reg, data_root, run, max_train_cells=cap(max_train_cells), log=typer.echo)
        parameters.update(blocks.attrs["clusters"])  # read when the manifest is written
    typer.echo(f"wrote {output}")


@evaluate_app.command("spatial")
def evaluate_spatial_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/spatial"),
    steps: int = typer.Option(1500, "--steps", help="training steps of each network"),
) -> None:
    """Leave-one-landscape-out: a CNN on the embedding grid against per-cell models (needs torch)."""
    from ..base.runs import open_run
    from ..experiments.spatial import run_spatial, spatial_test
    from ..experiments.structure.run import STRUCTURE_WARNING

    arguments = {"names": names, "registry": registry, "data_root": data_root, "output": output, "steps": steps}
    data_root = default_data_root(data_root)
    output = default_output(output, "spatial")
    chosen = choose(load_registry(registry), names, data_root, built=True, pool=False, test_only=False)
    seed = default_of(spatial_test, "seed")  # the networks, their crops and the trees' cap
    with open_run(
        output / "manifest.json",
        command="evaluate spatial",
        config={"landscapes": [ls.name for ls in chosen], "steps": steps},
        arguments=arguments,
        seeds={"networks": seed, "training_sample": seed},
        parameters={name: default_of(spatial_test, name) for name in ("crop", "batch", "max_train_cells")},
        warnings=[STRUCTURE_WARNING],
    ) as run:
        run_spatial(chosen, data_root, run, steps=steps, log=typer.echo)
    typer.echo(f"wrote {output}")


@evaluate_app.command("fuels")
def evaluate_fuels_command(
    names: list[str] = typer.Argument(None, help="landscape names; all with a fuel table when omitted"),
    models: str = typer.Option("trees", "--models", help="comma list of: trees, mlp, net"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    max_train_cells: int = typer.Option(6000, "--max-train-cells", help="cells per training landscape; 0 for all"),
    reading: str = typer.Option("vegetation", "--reading", help="all, vegetation or first: the reading of the fuel rules"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/fuels"),
) -> None:
    """Leave-one-landscape-out: Prometheus fuel types from the embeddings."""
    from ..base.runs import open_run
    from ..experiments.fuels import fuel_test, run_fuels
    from ..experiments.structure.run import STRUCTURE_WARNING
    from ..lidar.fuelstrata import READINGS

    if reading not in READINGS:
        raise ConfigError(f"--reading must be one of {', '.join(READINGS)}, not {reading!r}")
    arguments = {
        "names": names, "models": models, "registry": registry, "data_root": data_root,
        "max_train_cells": max_train_cells, "reading": reading, "output": output,
    }
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the fuel test")
    output = default_output(output, "fuels")
    # test-only landscapes are kept (follow-up F7)
    chosen = choose(load_registry(registry), names, data_root, tables=("fuels",), pool=False)
    kinds = comma_list(models)
    with open_run(
        output / "manifest.json",
        command="evaluate fuels",
        config={"landscapes": [ls.name for ls in chosen], "models": kinds, "max_train_cells": cap(max_train_cells),
                "reading": reading},
        arguments=arguments,
        seeds={"training_sample": default_of(fuel_test, "seed")},
        routing={"models": kinds},
        parameters={"reading": reading},
        warnings=[STRUCTURE_WARNING],
    ) as run:
        run_fuels(chosen, data_root, run, kinds=kinds, max_train_cells=cap(max_train_cells),
                  reading=reading, log=typer.echo)
    typer.echo(f"wrote {output}")
