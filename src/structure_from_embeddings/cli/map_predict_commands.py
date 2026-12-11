"""`sfe map predict`: the structure map of a box (--bbox) or of a study area (--aoi), and its quicklook."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

from ..base.constants import PT_TM06
from ..base.errors import ConfigError, MissingDependencyError
from ..data.landscapes import choose, load_registry
from ..data.tables import refuse_other_cell_size
from .common import (
    BURNED_FIELD_OPTION,
    BURNED_OPTION,
    DATA_ROOT_OPTION,
    DEM_HELP,
    FOREST_FIELD_HELP,
    FOREST_TABLE_HELP,
    JSON_OUT_OPTION,
    REGISTRY_OPTION,
    RESTART_OPTION,
    cap,
    comma_list,
    default_data_root,
    finish_command,
    parse_bbox,
    product_manifest,
    replay_finished,
    write_json_out,
)
from .groups import map_app

if TYPE_CHECKING:
    from ..data.context import ContextSources


@map_app.command("predict")
def predict(
    ctx: typer.Context,
    bbox: str | None = typer.Option(None, "--bbox", help="min_lon,min_lat,max_lon,max_lat in WGS84; or give --aoi"),
    year: int = typer.Option(..., "--year", help="embedding year to map"),
    output: Path = typer.Option(..., "--output", help="GeoTIFF to write"),
    model_file: Path | None = typer.Option(
        None, "--model-file", help="model folder (.sfemodel) or model file written by `sfe map train`; skips training"
    ),
    train_on: str = typer.Option("", "--train-on", help="comma list of landscapes; all built ones when empty"),
    model: str = typer.Option("trees", "--model", help="ridge, trees, mlp or net"),
    crs: str = typer.Option(
        PT_TM06, "--crs",  # the default of the --bbox map, the project's CRS, kept unchanged (P10)
        help="projected CRS of the output grid, in metres, or auto (the grid CRS of the LiDAR provider with the "
             "largest share, else the UTM zone of the centre); with --aoi the default is auto",
    ),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    max_train_cells: int = typer.Option(
        6000, "--max-train-cells", help="cells per training landscape; 0 for all"
    ),
    aoi: Path | None = typer.Option(
        None, "--aoi", help="polygon layer of the study area (GeoPackage, shapefile, file geodatabase); or give --bbox"
    ),
    aoi_layer: str | None = typer.Option(None, "--aoi-layer", help="layer of --aoi [default: the first]"),
    forest: Path | None = typer.Option(None, "--forest", help="model with forest-type inputs: the forest-type "
                                                              "polygon layer it was trained with"),
    forest_layer: str | None = typer.Option(None, "--forest-layer", help="layer of --forest [default: the first]"),
    forest_field: str | None = typer.Option(None, "--forest-field", help=FOREST_FIELD_HELP),
    forest_table: Path | None = typer.Option(None, "--forest-table", help=FOREST_TABLE_HELP),
    burned: Path | None = BURNED_OPTION,
    burned_field: str | None = BURNED_FIELD_OPTION,
    dem: str = typer.Option("", "--dem", help=DEM_HELP + " [default: the model's, when it is copernicus]"),
    json_out: Path | None = JSON_OUT_OPTION,
    force: bool = RESTART_OPTION,
) -> None:
    """Map canopy cover, height, shrub layer and structure type for a box or a study area.

    The model is loaded from --model-file, or trained on the built landscapes.
    With --aoi the cells whose centre lies inside the polygons are mapped and
    the others are NoData, in tiles of 10 km on the lattice of the grid CRS,
    so that an area of any size needs the memory of one tile; the memory and
    disk the map needs are checked before anything is read (exit 4). The
    embeddings of each tile are kept in <workspace>/cache/embeddings when a
    workspace is set (sfe config set), and any later map of those cells and
    that year reads them from there. The result is a prediction that has not
    been checked at the target location. With --run-dir, an --aoi map that
    finished with the same values is kept, not made again, and one that
    stopped resumes at the tiles it had not done. A model folder with context
    inputs (sfe map train --inputs) maps a study area only. It names its
    sources without the folders of the computer that trained it: give again
    those it reads, --forest, --burned and a --dem file; the Copernicus DEM
    and the tables of the package need nothing.
    """
    if (bbox is None) == (aoi is None):
        raise ConfigError("give --bbox or --aoi, one of the two")
    context = _context_sources(forest, forest_layer, forest_field, forest_table, burned, burned_field, dem)
    if aoi is None and context is not None:
        raise ConfigError("--forest, --burned and --dem go with a model with context inputs, which maps --aoi")
    if aoi is not None:
        given = ctx.get_parameter_source("crs")
        _predict_area(
            aoi=aoi, aoi_layer=aoi_layer, crs=None if given is not None and given.name == "DEFAULT" else crs,
            year=year, output=output, model_file=model_file, train_on=train_on, model=model, registry=registry,
            data_root=data_root, max_train_cells=max_train_cells, json_out=json_out, force=force, context=context,
        )
        return
    from ..base.runs import open_run
    from ..data.subsample import TRAINING_SAMPLE_SEED
    from ..data.targets import TYPOLOGY_SEED
    from ..maps.model_folder import load_trained
    from ..maps.predict import predict_box

    arguments = {
        "bbox": bbox, "year": year, "output": output, "model_file": model_file, "train_on": train_on, "model": model,
        "crs": crs, "registry": registry, "data_root": data_root, "max_train_cells": max_train_cells,
        "aoi": aoi, "aoi_layer": aoi_layer, "json_out": json_out,
    }
    assert bbox is not None  # one of --bbox and --aoi, checked above
    box = parse_bbox(bbox)
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    if crs.strip().lower() == "auto":
        from ..catalog.coverage import bbox_area, grid_crs_for
        from ..catalog.providers import configured_providers

        crs = grid_crs_for(bbox_area(box), configured_providers())[0]
    training = []
    if model_file is None:
        wanted = comma_list(train_on)
        reg = load_registry(registry)
        training = choose(reg, wanted) if wanted else choose(reg, None, data_root, built=True, test_only=False)
    trains = model_file is None
    with open_run(
        product_manifest(output),
        command="map predict",
        config={"bbox": list(box), "year": year, "crs": crs,
                "model_file": None if model_file is None else str(model_file),
                "training": [ls.name for ls in training], "model": model if trains else None,
                "max_train_cells": cap(max_train_cells) if trains else None},
        arguments=arguments,
        seeds={"typology": TYPOLOGY_SEED, "training_sample": TRAINING_SAMPLE_SEED} if trains else {},
        routing={"model": model} if trains else {},
    ) as run:
        trained = load_trained(model_file) if model_file is not None else None
        written = predict_box(
            training,
            data_root,
            box,
            year,
            output,
            kind=model,
            crs=crs,
            max_train_cells=cap(max_train_cells),
            model=trained,
            log=typer.echo,
        )
        _quicklook(written)
        outputs = _map_outputs(written)
        for key, path in outputs.items():
            run.add_output(key, path)
    write_json_out(json_out, command="map predict", outputs=outputs, summary=[f"wrote {written}"])


def _context_sources(forest: Path | None, forest_layer: str | None, forest_field: str | None,
                     forest_table: Path | None, burned: Path | None, burned_field: str | None,
                     dem: str) -> ContextSources | None:
    """The context sources given to a model with context inputs (None when none is given)."""
    from .model_commands import context_sources, forest_inputs

    return context_sources(forest_inputs(forest, forest_layer, forest_field, forest_table), burned, burned_field, dem)


def _map_outputs(written: Path) -> dict[str, Path]:
    """The files of a structure map that exist: the map, its sidecar, the types raster and the quicklook."""
    found = {"map": written, "sidecar": written.with_suffix(".json"),
             "types": written.with_name(f"{written.stem}_types.tif"), "quicklook": written.with_suffix(".png")}
    return {key: path for key, path in found.items() if path.is_file()}


def _predict_area(
    *,
    aoi: Path,
    aoi_layer: str | None,
    crs: str | None,
    year: int,
    output: Path,
    model_file: Path | None,
    train_on: str,
    model: str,
    registry: list[Path],
    data_root: Path | None,
    max_train_cells: int,
    json_out: Path | None,
    force: bool = False,
    context: ContextSources | None = None,
) -> None:
    """``sfe map predict --aoi``: the study area read, laid on its grid and mapped tile by tile (``crs`` None: auto).

    The embeddings of each tile are kept in the cache of the workspace of the
    settings (``<workspace>/cache/embeddings``), when one is set.
    """
    import json

    from ..base.constants import EMBEDDING_YEARS
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..base.settings import load_run_settings
    from ..catalog.coverage import area_grid_for
    from ..catalog.providers import configured_providers
    from ..data.context import check_sources, source_warnings, sources_from_record
    from ..data.embedding_cache import EmbeddingCache, cache_root
    from ..data.subsample import TRAINING_SAMPLE_SEED
    from ..data.targets import TYPOLOGY_SEED
    from ..geo.area import area_record, area_warnings, cell_mask, read_area
    from ..maps.area_map import predict_area, preflight
    from ..maps.context_inputs import context_years
    from ..maps.limits import UNTESTED
    from ..maps.model_file import train_model
    from ..maps.model_folder import load_trained, model_stamp, product_facts, read_model_record
    from ..maps.tiles import area_tiles

    arguments = {
        "aoi": aoi, "aoi_layer": aoi_layer, "crs": crs, "year": year, "output": output, "model_file": model_file,
        "train_on": train_on, "model": model, "registry": registry, "data_root": data_root,
        "max_train_cells": max_train_cells, "json_out": json_out,
        **({} if context is None else {"context": {"forest": None if context.forest is None else str(context.forest.path),
                                                   "burned": context.burned, "burned_field": context.burned_field,
                                                   "dem": context.dem}}),
    }
    if year not in EMBEDDING_YEARS:
        years = list(EMBEDDING_YEARS)
        raise ConfigError(f"Year {year} has no embeddings; available: {years[0]}-{years[-1]}")
    job = current()
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    job.progress("structure map", 0, 4, "reading the study area")
    area = read_area(aoi, aoi_layer)
    auto = crs is None or crs.strip().lower() == "auto"
    grid = area_grid_for(area, configured_providers() if auto else [], crs)
    mask = cell_mask(grid)
    if not mask.any():
        raise ConfigError(f"no cell centre lies inside {area.name}: the study area is smaller than one 40 m cell")
    folder = model_file is not None and model_file.is_dir()  # a model folder is stamped by its records
    model_context = read_model_record(model_file)["inputs"].get("context") if folder and model_file else None
    if context is not None and not model_context:
        raise ConfigError("--forest, --burned and --dem go with a model folder with context inputs (sfe map train "
                          "--inputs)")
    given_warnings: list[str] = []
    if model_context:
        used = sources_from_record(model_context, context)
        check_sources(model_context["blocks"], used)
        given_warnings = source_warnings(model_context, used)
    if replay_finished("map predict", arguments, json_out, force=force,
                       inputs={} if folder else {"model_file": model_file},
                       stamps={"area cells": _cells_stamp(grid, mask),
                               **({"model_file sha256": model_stamp(model_file)} if folder and model_file else {})}):
        return
    settings = load_run_settings()
    root = cache_root(settings.workspace)
    cache = EmbeddingCache(root, grid.cell_m) if root is not None else None
    preflight(grid, mask, area_tiles(grid, mask), year=year, output=output, cache=cache,
              reserve_gb=settings.disk_reserve_gb, years=context_years(model_context, year))
    record = area_record(area, grid, mask)
    warnings = [*area_warnings(area, grid), *given_warnings]
    training = []
    if model_file is None:
        wanted = comma_list(train_on)
        reg = load_registry(registry)
        training = choose(reg, wanted) if wanted else choose(reg, None, data_root, built=True, test_only=False)
    trains = model_file is None
    test, model_warnings = product_facts(model_file)  # a model file of format 2 (.joblib) carries no test
    warnings += model_warnings
    if test is None:
        warnings.append(UNTESTED)
    with open_run(
        product_manifest(output),
        command="map predict",
        config={"aoi": str(aoi), "aoi_layer": area.layer, "year": year, "crs": grid.crs, "crs_rule": grid.crs_rule,
                "model_file": None if model_file is None else str(model_file),
                "training": [ls.name for ls in training], "model": model if trains else None,
                "max_train_cells": cap(max_train_cells) if trains else None},
        arguments=arguments,
        seeds={"typology": TYPOLOGY_SEED, "training_sample": TRAINING_SAMPLE_SEED} if trains else {},
        routing={"model": model} if trains else {},
        warnings=warnings,
    ) as run:
        if aoi.is_file():
            run.add_input("aoi", aoi)
        job.progress("structure map", 1, 4, "loading the model" if model_file is not None else "training the model")
        if model_file is not None:
            trained = load_trained(model_file)
        else:
            trained = train_model(training, data_root, kind=model, max_train_cells=cap(max_train_cells),
                                  log=typer.echo)
        job.progress("structure map", 2, 4, f"{record['cells_inside']} cells: embeddings and prediction")
        made = predict_area(trained, grid, mask, year, output, area=record, test=test,
                            model_file=None if model_file is None else str(model_file), log=typer.echo, cache=cache,
                            sources=context)
        written = made.path
        for text in made.warnings:
            run.warn(text)
            warnings.append(text)
        job.progress("structure map", 3, 4, "quicklook")
        _quicklook(written)
        outputs = _map_outputs(written)
        for key, path in outputs.items():
            run.add_output(key, path)
    job.progress("structure map", 4, 4, "written")
    sidecar = json.loads(written.with_suffix(".json").read_text(encoding="utf-8"))
    summary = [
        f"{area.name}: {record['km2']:,.2f} km2, {record['cells_inside']} cells of 40 m inside, grid {grid.crs}",
        f"year {year}; {trained.kind} model {model_file.name if model_file is not None else '(trained now)'}",
        f"{sidecar['cells_predicted']} cells predicted; {sidecar['cells_without_embeddings']} inside the area "
        "without embeddings (NoData)",
        made.tiles_line(),
        f"wrote {written}",
    ]
    for line in warnings:
        typer.echo(f"warning: {line}")
    finish_command("map predict", json_out, outputs=outputs, summary=summary, warnings=warnings,
                   limits=sidecar["limits"], test=sidecar["test"])


def _cells_stamp(grid: object, mask: object) -> str:
    """The identity of a study area on its grid: the grid and the cells inside, hashed."""
    import hashlib

    import numpy as np

    cells = np.packbits(np.asarray(mask, dtype=bool)).tobytes()
    return hashlib.sha256(repr(grid).encode("utf-8") + cells).hexdigest()


def _quicklook(geotiff: Path) -> None:
    """The PNG preview of a predicted map, titled from the sidecar just written beside it."""
    try:
        from ..figures.structure import prediction_quicklook, prediction_title

        title = prediction_title(geotiff.with_suffix(".json"))
        prediction_quicklook(geotiff, geotiff.with_suffix(".png"), title=title, command="sfe map predict")
    except (ImportError, MissingDependencyError):
        typer.echo("matplotlib is not installed; no quicklook image written")
