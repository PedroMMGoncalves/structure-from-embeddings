"""The model commands: `sfe map train` (a model folder or a model file), `sfe map test` and `sfe map models`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from ..base.errors import ConfigError, DataError
from ..data.landscapes import choose, load_registry
from ..data.tables import refuse_other_cell_size, table_inputs
from .common import (
    BURNED_FIELD_OPTION,
    BURNED_OPTION,
    DATA_ROOT_OPTION,
    DEM_HELP,
    FOREST_FIELD_HELP,
    FOREST_TABLE_HELP,
    INPUTS_OPTION,
    JSON_OUT_OPTION,
    REGISTRY_OPTION,
    RESTART_OPTION,
    SHIPPED_FIELD,
    SHIPPED_TABLE,
    cap,
    comma_list,
    default_data_root,
    default_of,
    finish_command,
    product_manifest,
    replay_finished,
    write_json_items,
    write_json_out,
)
from .groups import map_app

if TYPE_CHECKING:
    from ..data.context import ContextSources
    from ..data.landscapes import Landscape
    from ..maps.test import ForestInputs

FOREST_OPTIONS = ("--forest-layer", "--forest-field", "--forest-table")


def _forest_option(help_text: str) -> Any:
    return typer.Option(None, "--forest", help=help_text)


@map_app.command("train")
def train_command(
    ctx: typer.Context,
    output: Path = typer.Option(
        ..., "--output", help="model folder to write, e.g. models/hgb.sfemodel; or a model file, e.g. models/trees.joblib"
    ),
    train_on: str = typer.Option("", "--train-on", help="comma list of landscapes; all built ones when empty"),
    model: str = typer.Option(
        "trees", "--model", help="family: auto, ridge, rf, hgb, xgb, lgbm, knn, mlp, net, tabm, temporal, trees or "
                                 "mlp-sk (a .joblib file: ridge, trees, mlp or net, the kinds of earlier versions)"
    ),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    max_train_cells: int = typer.Option(
        6000, "--max-train-cells", help="cells per training landscape; 0 for all"
    ),
    confidence: int = typer.Option(
        0, "--confidence", help="ensemble members for 90% bands of cover and height (e.g. 5); 0 for none"
    ),
    params: str = typer.Option("", "--params", help="model folder: settings of the family, 'name=value; ...'"),
    typology: str = typer.Option(
        "own", "--typology", help="model folder: own (fitted on the training landscapes), project, or the "
                                  "typology.json of an earlier model"
    ),
    test: str = typer.Option("unseen", "--test", help="model folder: unseen (the unseen-landscape test) or none"),
    forest: Path | None = _forest_option("model folder: forest-type polygon layer for the hazard part of the test"),
    forest_layer: str | None = typer.Option(None, "--forest-layer", help="layer of --forest [default: the first]"),
    forest_field: str | None = typer.Option(None, "--forest-field", help=FOREST_FIELD_HELP + SHIPPED_FIELD),
    forest_table: Path | None = typer.Option(None, "--forest-table", help=FOREST_TABLE_HELP + SHIPPED_TABLE),
    inputs: str = INPUTS_OPTION,
    burned: Path | None = BURNED_OPTION,
    burned_field: str | None = BURNED_FIELD_OPTION,
    dem: str = typer.Option("copernicus", "--dem", help=DEM_HELP),
    json_out: Path | None = JSON_OUT_OPTION,
    force: bool = RESTART_OPTION,
) -> None:
    """Train once and save the model, so `sfe map predict --model-file` can reuse it.

    A `.sfemodel` output is a model folder: any family of the registry, its
    typology, its card, and its unseen-landscape test, which informs and
    never blocks (fewer than 3 landscapes: trained but untested). Any other
    output is a model file of earlier versions (ridge, trees, mlp or net).
    With --run-dir, a model folder that finished with the same values is kept.

    --inputs adds context inputs beside the embeddings: study for those of the
    model the study retained (with --model temporal), or a comma list of ctx
    (neighbourhood), type (forest type, from --forest), fire (fire history,
    from --burned), terrain (from --dem) and years (the yearly embeddings,
    temporal only). Its maps read the same inputs (sfe map predict --aoi).
    """
    from ..maps.model_folder import is_model_folder

    if is_model_folder(output):
        if confidence:
            raise ConfigError("--confidence goes with a model file (.joblib); a model folder carries its "
                              "unseen-landscape test instead")
        train_model_folder(output=output, train_on=train_on, model=model, registry=registry, data_root=data_root,
                           max_train_cells=max_train_cells, params=params, typology=typology, test=test,
                           forest=forest_inputs(forest, forest_layer, forest_field, forest_table),
                           context=(inputs, None if burned is None else str(burned), burned_field, dem),
                           json_out=json_out, force=force)
        return
    folder_only = [f"--{name.replace('_', '-')}" for name in ("params", "typology", "test", "forest", "forest_layer",
                                                              "forest_field", "forest_table", "inputs", "burned",
                                                              "burned_field", "dem")
                   if (source := ctx.get_parameter_source(name)) is not None and source.name != "DEFAULT"]
    if folder_only:
        raise ConfigError(f"{', '.join(folder_only)} go with a model folder: give --output NAME.sfemodel")
    _refuse_folder_families(model)
    _train_file(output=output, train_on=train_on, model=model, registry=registry, data_root=data_root,
                max_train_cells=max_train_cells, confidence=confidence)
    write_json_out(json_out, command="map train", outputs={"model": output}, summary=[f"wrote {output}"])


def _refuse_folder_families(model: str) -> None:
    """A family that only a model folder can hold, asked for a model file: ConfigError naming the fix."""
    from ..methods.families.registry import AUTO, FAMILIES
    from ..methods.models import MODEL_KINDS

    if model == AUTO or (model in FAMILIES and model not in MODEL_KINDS):
        raise ConfigError(f"--model {model} is saved as a model folder: give --output NAME.sfemodel "
                          f"(a .joblib file holds {', '.join(MODEL_KINDS)})")


def _train_file(
    *, output: Path, train_on: str, model: str, registry: list[Path], data_root: Path | None, max_train_cells: int,
    confidence: int,
) -> None:
    """``sfe map train`` with a model file (format 2), as in earlier versions."""
    from ..base.runs import open_run
    from ..data.subsample import TRAINING_SAMPLE_SEED
    from ..data.targets import TYPOLOGY_SEED
    from ..maps.model_file import save_model, train_model
    from ..methods.confidence import fit_bands

    arguments = {
        "output": output, "train_on": train_on, "model": model, "registry": registry, "data_root": data_root,
        "max_train_cells": max_train_cells, "confidence": confidence,
    }
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    wanted = comma_list(train_on)
    reg = load_registry(registry)
    # the named landscapes, or every built one that may train (pool included, follow-up F7)
    training = choose(reg, wanted) if wanted else choose(reg, None, data_root, built=True, test_only=False)
    seeds = {"typology": TYPOLOGY_SEED, "training_sample": TRAINING_SAMPLE_SEED}
    if confidence:
        seeds["bands"] = default_of(fit_bands, "seed")
    with open_run(
        product_manifest(output),
        command="map train",
        config={"training": [ls.name for ls in training], "model": model, "max_train_cells": cap(max_train_cells),
                "confidence": confidence},
        arguments=arguments,
        seeds=seeds,
        routing={"model": model},
    ) as run:
        trained = train_model(
            training, data_root, kind=model, max_train_cells=cap(max_train_cells),
            confidence=confidence, log=typer.echo,
        )
        path = save_model(trained, output)
        run.add_output("model", path)
    typer.echo(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def forest_inputs(forest: Path | None, layer: str | None, field: str | None,
                   table: Path | None) -> ForestInputs | None:
    """The forest inputs of the hazard part of a test, gaps filled from the shipped tables; None without --forest."""
    if forest is None:
        if layer is not None or field is not None or table is not None:
            raise ConfigError(f"{', '.join(FOREST_OPTIONS)} go with --forest")
        return None
    from ..data.forest import resolve_mapping
    from ..maps.test import ForestInputs

    layer_name, field_name, table_path, _shipped = resolve_mapping(forest, layer, field, table)
    return ForestInputs(Path(forest), layer_name, field_name, Path(table_path))


def _forest_stamps(forest: ForestInputs | None) -> dict[str, Any]:
    """What a test's hazard part depends on: the features of the forest layer as read, and the table's sha256.

    The layer is stamped by its features, not its file's bytes: tool 2.1 and
    2.2 export a filtered layer to ``_run/forest.gpkg`` again at each run, and
    a GeoPackage written again has other bytes for the same features.
    """
    from ..base.files import input_stamp
    from ..data.forest import layer_stamp

    if forest is None:
        return {}
    return {"forest features": layer_stamp(forest.path, forest.layer, forest.field),
            "forest_table sha256": input_stamp(forest.table), "forest layer": forest.layer,
            "forest field": forest.field}


def train_model_folder(
    *, output: Path, train_on: str, model: str, registry: list[Path], data_root: Path | None, max_train_cells: int,
    params: str, typology: str, test: str, forest: ForestInputs | None, json_out: Path | None, force: bool,
    context: tuple[str, str | None, str | None, str] = ("", None, None, "copernicus"),
) -> None:
    """``sfe map train`` with a ``.sfemodel`` output: the model folder, its test and its card."""
    import sys

    from ..base.files import input_stamp
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..base.settings import load_run_settings
    from ..data.subsample import TRAINING_SAMPLE_SEED
    from ..data.typology import CHOICES, TYPOLOGY_FILE
    from ..maps.limits import structure_limits
    from ..maps.model_folder import TRAIN_MANIFEST, place_manifest, staged_manifest
    from ..maps.test import evidence_block
    from ..maps.train import TrainRequest, plan_training, run_threads, train_folder
    from ..methods.stats import BLOCK_BOOTSTRAP_SEED

    if output.exists() and not output.is_dir():
        raise ConfigError(f"{output} is a file; the output must be a model folder (.sfemodel)")
    if typology not in CHOICES and not Path(typology).exists():
        raise ConfigError(f"--typology must be own, project or the path of a typology.json; {typology} does not exist")
    from ..data.context import parse_blocks

    settings = load_run_settings()
    inputs, burned, burned_field, dem = context
    blocks = parse_blocks(inputs)
    request = TrainRequest(family=model, params=params, typology=typology, test=test,
                           max_train_cells=cap(max_train_cells), forest=forest, device=settings.device,
                           threads=run_threads(), command=list(sys.argv), inputs=blocks, burned=burned,
                           burned_field=burned_field, dem=dem)
    plan = plan_training(request)  # a refused request leaves no folder and no manifest
    arguments = {"output": output, "train_on": train_on, "model": model, "registry": registry, "data_root": data_root,
                 "max_train_cells": max_train_cells, "params": params, "typology": typology, "test": test,
                 "forest": None if forest is None else forest.path, "forest_layer": forest and forest.layer,
                 "forest_field": forest and forest.field, "forest_table": None if forest is None else forest.table,
                 "inputs": ",".join(blocks), "burned": burned, "burned_field": burned_field, "dem": dem,
                 "json_out": json_out}
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    wanted = comma_list(train_on)
    reg = load_registry(registry)
    training = choose(reg, wanted) if wanted else choose(reg, None, data_root, built=True, test_only=False)
    unbuilt = [ls.name for ls in training if not ls.table_path(data_root).is_file()]
    if not training or unbuilt:
        raise DataError(f"Landscapes not built under {data_root}: {', '.join(unbuilt)}" if unbuilt
                        else f"No built landscape to train on under {data_root}")
    stamps = {f"table {ls.name} sha256": input_stamp(ls.table_path(data_root)) for ls in training}
    if typology not in CHOICES:  # the typology file, also when an earlier model folder is given
        source = Path(typology)
        stamps["typology sha256"] = input_stamp(source / TYPOLOGY_FILE if source.is_dir() else source)
    if replay_finished("map train", arguments, json_out, force=force, stamps={**stamps, **_forest_stamps(forest)}):
        return
    job = current()
    # the manifest goes into the folder only with the model: a run that stops leaves the earlier one as it was
    staged = staged_manifest(output, TRAIN_MANIFEST, job.folder)
    with open_run(
        staged,
        command="map train",
        config={"training": [ls.name for ls in training], "model": model, "params": params, "typology": typology,
                "test": test, "max_train_cells": cap(max_train_cells), "device": settings.device,
                "forest": None if forest is None else {"path": str(forest.path), "layer": forest.layer,
                                                       "field": forest.field, "table": str(forest.table)},
                "inputs": list(blocks), "burned": burned, "burned_field": burned_field,
                "dem": dem if "terrain" in blocks else None},
        arguments=arguments,
        seeds={"training_sample": TRAINING_SAMPLE_SEED, "bootstrap": BLOCK_BOOTSTRAP_SEED},
        routing={"model": model},
    ) as run:
        for ls in training:
            for key, path in table_inputs(ls, data_root).items():
                run.add_input(f"table {key}", path)
        result = train_folder(training, data_root, output, request, plan=plan, log=typer.echo,
                              progress=job.progress, cancelled=job.cancel_requested)
        run.extra.update(family=result.record["family"], typology=result.record["typology"]["id"],
                         seed=result.record["seed"], tested=result.test is not None)
        for name, path in result.files.items():
            run.add_output(name, path)
        for text in result.warnings:
            run.warn(text)
    place_manifest(staged, output, TRAIN_MANIFEST)
    _finish("map train", output, result, json_out, structure_limits(result.test), evidence_block(result.test))


def _finish(command: str, folder: Path, result: Any, json_out: Path | None, limits: list[str],
            test: dict[str, Any] | None) -> None:
    from ..maps.model_folder import MODEL_FILE, TEST_FILE

    outputs = {"model": folder / MODEL_FILE, "card": folder / "card.md", "card_json": folder / "card.json"}
    if (folder / TEST_FILE).is_file() and result.test is not None:
        outputs["test"] = folder / TEST_FILE
    lines = [*result.lines[:5], f"wrote {folder}"]
    for line in lines:
        typer.echo(line)
    for text in result.warnings:
        typer.echo(f"warning: {text}")
    finish_command(command, json_out, outputs=outputs, summary=lines, warnings=result.warnings, limits=limits,
                   test=test)


@map_app.command("test")
def model_test_command(
    model_file: Path = typer.Option(..., "--model-file", help="model folder (.sfemodel) written by `sfe map train`"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    forest: Path | None = _forest_option("forest-type polygon layer for the hazard part of the test"),
    forest_layer: str | None = typer.Option(None, "--forest-layer", help="layer of --forest [default: the first]"),
    forest_field: str | None = typer.Option(None, "--forest-field", help=FOREST_FIELD_HELP + SHIPPED_FIELD),
    forest_table: Path | None = typer.Option(None, "--forest-table", help=FOREST_TABLE_HELP + SHIPPED_TABLE),
    burned: Path | None = BURNED_OPTION,
    burned_field: str | None = BURNED_FIELD_OPTION,
    dem: str = typer.Option("", "--dem", help=DEM_HELP + " [default: the model's, when it is copernicus]"),
    json_out: Path | None = JSON_OUT_OPTION,
    force: bool = RESTART_OPTION,
) -> None:
    """Test a model folder on unseen landscapes again: test.json, the card and a manifest are written into it.

    Each training landscape is predicted by the same family, settings, cap
    and typology trained on the others, without their cells within 500 m of
    it. The test informs; it never changes the model.

    A model with context inputs (sfe map train --inputs) names its sources
    without the folders of the computer that trained it: give again those it
    reads, --forest (forest type, and the hazard part), --burned and a --dem
    file; the Copernicus DEM and the tables of the package need nothing.
    """
    import sys

    from ..base.jobs import current
    from ..base.runs import open_run
    from ..base.settings import load_run_settings
    from ..maps.limits import structure_limits
    from ..maps.model_folder import (
        TEST_MANIFEST,
        model_stamp,
        place_manifest,
        read_model_record,
        staged_manifest,
    )
    from ..maps.test import evidence_block
    from ..maps.train import retest_folder, run_threads

    inputs = forest_inputs(forest, forest_layer, forest_field, forest_table)
    sources = context_sources(inputs, burned, burned_field, dem)
    if not model_file.is_dir():
        raise ConfigError(f"--model-file must be a model folder (.sfemodel); {model_file} is not one")
    record = read_model_record(model_file)
    arguments = {"model_file": model_file, "registry": registry, "data_root": data_root, "forest": forest,
                 "forest_layer": forest_layer, "forest_field": forest_field, "forest_table": forest_table,
                 "burned": burned, "burned_field": burned_field, "dem": dem, "json_out": json_out}
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    reg = load_registry(registry)
    stamps = {**_test_stamps(model_file, record, reg, data_root), **_forest_stamps(inputs)}
    if replay_finished("map test", arguments, json_out, force=force, stamps=stamps):
        return
    job = current()
    staged = staged_manifest(model_file, TEST_MANIFEST, job.folder)  # as map train: placed once the test is written
    with open_run(staged, command="map test",
                  config={"model": str(model_file), "model_sha256": record.get("sha256"),
                          "forest": None if inputs is None else str(inputs.path)},
                  arguments=arguments) as run:
        result = retest_folder(model_file, reg, data_root, device_setting=load_run_settings().device,
                               threads=run_threads(), forest=inputs, sources=sources, command=list(sys.argv),
                               progress=job.progress, cancelled=job.cancel_requested)
        for name, path in result.files.items():
            run.add_output(name, path)
        for text in result.warnings:
            run.warn(text)
        run.extra["model_stamp"] = model_stamp(model_file)
    place_manifest(staged, model_file, TEST_MANIFEST)
    _finish("map test", model_file, result, json_out, structure_limits(result.test), evidence_block(result.test))


def context_sources(forest: ForestInputs | None, burned: Path | None, burned_field: str | None,
                    dem: str) -> ContextSources | None:
    """The context sources given to a model with context inputs (None when none is given)."""
    from ..data.context import ContextSources, ForestSource

    if forest is None and burned is None and burned_field is None and not dem.strip():
        return None
    return ContextSources(None if forest is None else ForestSource(forest.path, forest.layer, forest.field,
                                                                   forest.table),
                          None if burned is None else str(burned), burned_field, dem.strip())


def _test_stamps(folder: Path, record: Mapping[str, Any], registry: Mapping[str, Landscape],
                 data_root: Path) -> dict[str, Any]:
    """What a finished test depends on besides its arguments: the model record, its typology, each training table.

    A landscape missing from the registry is stamped None (the test then
    refuses it, exit 3).
    """
    from ..base.files import input_stamp
    from ..data.typology import TYPOLOGY_FILE

    stamps: dict[str, Any] = {"model sha256": record.get("sha256"),
                              "typology sha256": input_stamp(folder / TYPOLOGY_FILE)}
    for entry in record["landscapes"]:
        landscape = registry.get(entry["name"])
        stamps[f"table {entry['name']} sha256"] = (None if landscape is None
                                                   else input_stamp(landscape.table_path(data_root)))
    return stamps


@map_app.command("models")
def models_command(
    folder: Path | None = typer.Option(
        None, "--folder", help="folder of model folders [default: <workspace>/models of `sfe config set`]"
    ),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """List the model families (with what each needs and which one auto picks) and the trained model folders."""
    from ..base.settings import load_run_settings
    from ..maps.model_folder import SUFFIX, read_model_record, read_test
    from ..maps.train import cuda_available
    from ..methods.families.registry import describe_all

    settings = load_run_settings()
    if folder is None and settings.workspace is not None:
        folder = Path(settings.workspace) / "models"
    families = describe_all(settings.device != "cpu" and cuda_available())
    items: list[dict[str, Any]] = [{"kind": "family", **entry} for entry in families]
    warnings: list[str] = []
    for entry in families:
        state = "auto picks it" if entry["auto"] else ("available" if entry["available"] else entry["reason"])
        typer.echo(f"family {entry['id']:7s} {entry['label']}: {state}")
    found: list[tuple[str, int, dict[str, Any]]] = []
    for path in sorted(folder.glob(f"*{SUFFIX}")) if folder is not None and folder.is_dir() else []:
        try:
            record = read_model_record(path)
        except Exception as exc:  # noqa: BLE001 - one unreadable folder does not hide the others
            warnings.append(f"{path.name}: {exc}")
            continue
        test = read_test(path)
        found.append((str(record["created"]), (path / "model.json").stat().st_mtime_ns, {
            "kind": "model", "path": str(path), "name": path.stem, "family": record["family"]["id"],
            "created": record["created"], "landscapes": [ls["name"] for ls in record["landscapes"]],
            "typology": record["typology"]["id"], "tested": test is not None,
            "rmse": test.get("rmse") if test else None}))
    models = [entry for _created, _written, entry in sorted(found, key=lambda f: f[:2], reverse=True)]  # newest first
    for entry in models:
        typer.echo(f"model {entry['name']}: {entry['family']}, {len(entry['landscapes'])} landscapes, "
                   f"typology {entry['typology']}, {'tested' if entry['tested'] else 'untested'}, {entry['created']}")
    for text in warnings:
        typer.echo(f"warning: {text}")
    available = sum(entry["available"] for entry in families)
    write_json_items(json_out, command="map models", items=[*items, *models], warnings=warnings,
                     summary=[f"{len(families)} families, {available} available; {len(models)} model folders"
                              + (f" in {folder}" if folder is not None else "")])
