"""`sfe figures`: figures redrawn from saved run folders and maps."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from ..base.errors import ConfigError, DataError
from ..data.landscapes import Landscape, load_registry
from ..data.tables import refuse_other_cell_size
from .common import DATA_ROOT_OPTION, JSON_OUT_OPTION, default_data_root, default_output
from .groups import figures_app
from .landscape_sheet import BASEMAP_OPTION

if TYPE_CHECKING:
    import pandas as pd

    from ..figures.study_area import Highlight, PlaceLabel


TITLE_OPTION = typer.Option(None, "--title", help="title drawn on the figure", show_default="the figure's own")
# literals so that --help shows them; tests/cli/test_figures_commands.py pins them to methods.hazard
COVER_CUT_OPTION = typer.Option(0.5, "--cover-cut", help="canopy cover threshold: open below, closed at or above")
HEIGHT_CUT_OPTION = typer.Option(8.0, "--height-cut", help="stand height threshold in m: low below, tall at or above")
NOTE_OPTION = typer.Option(None, "--note", help="NAME=TEXT: TEXT beside the landscape NAME; repeat")
LAYOUTS = ("sheet", "panels")  # hazard-maps: the map sheet (default) or the four equal panels


def _figure_output(value: Path | None, name: str) -> Path:
    """``value``, else ``<paths.outputs>/figures/<name>``."""
    return default_output(value, f"figures/{name}")


def _named(values: Sequence[str], option: str, what: str) -> dict[str, str]:
    """The ``LABEL=VALUE`` items of a repeatable option, in order; a ConfigError for a malformed or repeated label."""
    items: dict[str, str] = {}
    for value in values:
        label, sep, text = (part.strip() for part in value.partition("="))
        if not sep or not label or not text:
            raise ConfigError(f"{option} must be {what}, not {value!r}")
        if label in items:
            raise ConfigError(f"{option} names {label!r} twice")
        items[label] = text
    return items


def _labelled(values: Sequence[str], option: str, what: str) -> dict[str, Path]:
    """The ``LABEL=PATH`` items of a repeatable option, in order; a ConfigError for a malformed or repeated label."""
    return {label: Path(path) for label, path in _named(values, option, f"LABEL={what}").items()}


def _region_names(regions: dict[str, Path]) -> dict[str, list[str]]:
    """Each region's landscape names, from its registry."""
    return {label: list(load_registry([path])) for label, path in regions.items()}


def _registry_entries(registry: Sequence[Path] | None) -> dict[str, Landscape]:
    """The landscapes of the ``--registry`` files; none without them."""
    return load_registry(list(registry)) if registry else {}


def _cuts(cover_cut: float, height_cut: float) -> None:
    """The hazard thresholds, checked before any read; a ConfigError for a cover cut outside (0, 1) or a height cut not above 0."""
    from ..methods.hazard import check_thresholds

    check_thresholds(cover_cut, height_cut)


def _required_file(path: Path, writer: str) -> Path:
    """``path``, or a DataError naming the command that writes it."""
    if not path.is_file():
        raise DataError(f"{path} not found; it is written by {writer}")
    return path


def _numbers(text: str, count: int, problem: str) -> list[float]:
    """``count`` comma-separated numbers; the ConfigError ``problem`` otherwise."""
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        raise ConfigError(problem) from None
    if len(values) != count:
        raise ConfigError(problem)
    return values


def _highlight(value: str) -> Highlight:
    """``NAME=TEXT[@DX,DY[,ALIGN]]`` (DX and DY in km); a ConfigError otherwise."""
    from ..figures.study_area import ALIGNS, HIGHLIGHT_OFFSET_KM, Highlight

    problem = (f"--highlight must be NAME=TEXT[@DX,DY[,ALIGN]] with DX, DY in km and ALIGN one of "
               f"{', '.join(ALIGNS)}, not {value!r}")
    name, sep, rest = (part.strip() for part in value.partition("="))
    text, at, place = rest.rpartition("@")
    if not at:
        text, place = rest, ""
    parts = [part.strip() for part in place.split(",")] if place else []
    if not sep or not name or not text.strip() or len(parts) not in (0, 2, 3):
        raise ConfigError(problem)
    align = parts[2] if len(parts) == 3 else ALIGNS[0]
    if align not in ALIGNS:
        raise ConfigError(problem)
    dx, dy = _numbers(",".join(parts[:2]), 2, problem) if parts else HIGHLIGHT_OFFSET_KM
    return Highlight(name, text.strip(), dx, dy, align)


def _place(value: str) -> PlaceLabel:
    """``TEXT@LON,LAT``; a ConfigError otherwise."""
    from ..figures.study_area import PlaceLabel

    problem = f"--label must be TEXT@LON,LAT, not {value!r}"
    text, at, place = value.rpartition("@")
    if not at or not text.strip():
        raise ConfigError(problem)
    lon, lat = _numbers(place, 2, problem)
    return PlaceLabel(text.strip(), lon, lat)


def _frame(text: str) -> tuple[float, float, float, float]:
    """``W,S,E,N`` in degrees, west of east and south of north; a ConfigError otherwise."""
    west, south, east, north = _numbers(text, 4, f"--frame must be W,S,E,N in degrees, not {text!r}")
    if west >= east or south >= north:
        raise ConfigError(f"--frame must be W,S,E,N with W < E and S < N, not {text!r}")
    return west, south, east, north


def _group_members(source: Path, known: dict[str, Landscape]) -> list[Landscape]:
    """The landscapes of a registry file, or those named by a run folder's ``cells.parquet`` (boxes from ``known``)."""
    import pandas as pd

    if not source.is_dir():
        return list(load_registry([source]).values())
    cells = _required_file(source / "cells.parquet", "sfe evaluate structure, update or hazard (saved cells)")
    names = [str(name) for name in pd.unique(pd.read_parquet(cells, columns=["landscape"])["landscape"])]
    missing = [name for name in names if name not in known]
    if missing:
        raise ConfigError(f"{', '.join(missing)} of {source} in no --registry; give the registries with their boxes")
    return [known[name] for name in names]


def _run_table(folder: Path, name: str, writer: str, experiment: str | None = None) -> pd.DataFrame:
    """``folder/name`` (its ``experiment`` rows when given); a DataError naming the command that writes it."""
    import pandas as pd

    path = _required_file(folder / name, writer)
    table = pd.read_csv(path)
    if experiment is not None:
        table = table[table["experiment"] == experiment]
        if table.empty:
            raise DataError(f"{path} has no {experiment} rows; they are written by {writer}")
    return table


@figures_app.command("curve")
def figures_curve(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate structure` run with the curve experiment"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/curve.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: Unseen-landscape error against the number of training landscapes."""
    from ..figures.structure import CURVE_TITLE, learning_curve_figure

    output = _figure_output(output, "curve.png")
    curve = _run_table(run, "results.csv", "sfe evaluate structure --experiments curve", "curve")
    drawn = learning_curve_figure(curve, output, title=title or CURVE_TITLE, command="sfe figures curve")
    typer.echo(f"wrote {drawn}")


@figures_app.command("layers")
def figures_layers(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate structure` run with the layers experiment"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/layers.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: Skill per height layer, with and without the canopy height and cover."""
    from ..figures.structure import LAYERS_TITLE, layer_skill_figure

    output = _figure_output(output, "layers.png")
    layers = _run_table(run, "results.csv", "sfe evaluate structure --experiments layers", "layers")
    drawn = layer_skill_figure(layers, output, title=title or LAYERS_TITLE, command="sfe figures layers")
    typer.echo(f"wrote {drawn}")


@figures_app.command("prediction")
def figures_prediction(
    map_path: Path = typer.Option(..., "--map", help="GeoTIFF written by `sfe map predict`"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/<map name>.png"),
    title: str | None = typer.Option(
        None, "--title", help="title drawn on the figure", show_default="year and model from the map's .json"
    ),
) -> None:
    """Research: A picture of a predicted map, one panel per band."""
    from ..figures.structure import prediction_quicklook, prediction_title

    output = _figure_output(output, f"{map_path.stem}.png")
    if not map_path.is_file():
        raise DataError(f"{map_path} not found; it is written by sfe map predict")
    title = title or prediction_title(map_path.with_suffix(".json"))
    drawn = prediction_quicklook(map_path, output, title=title, command="sfe figures prediction")
    typer.echo(f"wrote {drawn}")


@figures_app.command("scaling")
def figures_scaling(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate structure` run with the scaling experiment"),
    region: list[str] = typer.Option(
        ..., "--region", help="LABEL=REGISTRY: a line for the test landscapes of the registry; repeat (at most 4)"
    ),
    reference: list[str] | None = typer.Option(
        None, "--reference",
        help="LABEL=DIR: an `sfe evaluate structure` run with unseen or transfer, a diamond in the region LABEL; repeat",
    ),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/scaling.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: Cover error, height error and structure type against random training landscapes, by region."""
    from ..figures.results import scaling_figure

    output = _figure_output(output, "scaling.png")
    regions = _region_names(_labelled(region, "--region", "REGISTRY"))
    runs = _labelled(reference or [], "--reference", "DIR")
    unknown = [label for label in runs if label not in regions]
    if unknown:
        raise ConfigError(f"--reference {unknown[0]} names no --region")
    results = _run_table(run, "results.csv", "sfe evaluate structure --experiments scaling", "scaling")
    references = {label: _run_table(folder, "results.csv", "sfe evaluate structure") for label, folder in runs.items()}
    drawn = scaling_figure(results, regions, output, references=references, title=title,
                           command="sfe figures scaling")
    typer.echo(f"wrote {drawn}")


@figures_app.command("scaling-regions")
def figures_scaling_regions(
    pool: list[str] = typer.Option(
        ..., "--pool", help="LABEL=DIR: an `sfe evaluate structure` run with the scaling experiment, a line each; repeat (at most 4)"
    ),
    region: list[str] = typer.Option(
        ..., "--region", help="LABEL=REGISTRY: a panel for the test landscapes of the registry; repeat"
    ),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/scaling_regions.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: Structure type right against random training landscapes: one panel per region, one line per pool."""
    from ..base.palette import SERIES
    from ..figures.results import scaling_regions_figure

    output = _figure_output(output, "scaling_regions.png")
    pools = _labelled(pool, "--pool", "DIR")
    if len(pools) > len(SERIES):
        raise ConfigError(f"--pool takes at most {len(SERIES)} runs, one per colour of the palette")
    regions = _region_names(_labelled(region, "--region", "REGISTRY"))
    tables = {
        label: _run_table(folder, "results.csv", "sfe evaluate structure --experiments scaling", "scaling")
        for label, folder in pools.items()
    }
    drawn = scaling_regions_figure(tables, regions, output, title=title, command="sfe figures scaling-regions")
    typer.echo(f"wrote {drawn}")


@figures_app.command("map-age")
def figures_map_age(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate trajectory` run"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/map_age.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: Error in changed cells against how many years the embeddings lag the LiDAR."""
    from ..figures.results import map_age_figure

    output = _figure_output(output, "map_age.png")
    results = _run_table(run, "results.csv", "sfe evaluate trajectory", "trajectory")
    drawn = map_age_figure(results, output, title=title, command="sfe figures map-age")
    typer.echo(f"wrote {drawn}")


@figures_app.command("attribution")
def figures_attribution(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate attribution` run"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/attribution.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: What explains the common model's errors: each covariate group alone, and without it."""
    from ..figures.results import attribution_figure

    output = _figure_output(output, "attribution.png")
    blocks = _run_table(run, "blocks.csv", "sfe evaluate attribution")
    drawn = attribution_figure(blocks, output, title=title, command="sfe figures attribution")
    typer.echo(f"wrote {drawn}")


@figures_app.command("model-heads")
def figures_model_heads(
    spatial: Path = typer.Option(..., "--spatial", help="folder of an `sfe evaluate spatial` run"),
    mlp: Path | None = typer.Option(None, "--mlp", help="folder of an `sfe evaluate structure` run with unseen and --models mlp"),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/model_heads.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: Trees, MLP, one-cell network and CNN on the same held-out landscapes."""
    from ..figures.results import model_heads_figure

    output = _figure_output(output, "model_heads.png")
    heads = _run_table(spatial, "results.csv", "sfe evaluate spatial", "spatial")
    mlp_table = None if mlp is None else _run_table(mlp, "results.csv", "sfe evaluate structure --models mlp", "unseen")
    drawn = model_heads_figure(heads, mlp_table, output, title=title, command="sfe figures model-heads")
    typer.echo(f"wrote {drawn}")


@figures_app.command("landscape-maps")
def figures_landscape_maps(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate structure --save-cells` run"),
    landscape: str = typer.Option(..., "--landscape", help="the landscape drawn"),
    model: str | None = typer.Option(
        None, "--model", help="ridge, trees, mlp or net",
        show_default="the run's map model: trees when it fitted it, else the first of its --models",
    ),
    registry: list[Path] | None = typer.Option(
        None, "--registry", help="landscape registry (YAML) for the landscape's label; repeat to merge several",
        show_default="none: the landscape's name",
    ),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/maps_<landscape>.png"),
    title: str | None = TITLE_OPTION,
) -> None:
    """Research: LiDAR beside a model's held-out prediction in one landscape, from the cells the run saved."""
    import pandas as pd

    from ..figures.structure import saved_landscape_maps

    output = _figure_output(output, f"maps_{landscape}.png")
    known = _registry_entries(registry)
    writer = "sfe evaluate structure --save-cells"
    cells = pd.read_parquet(_required_file(run / "cells.parquet", writer))
    types = pd.read_csv(_required_file(run / "types.csv", writer), index_col=0)
    label = known[landscape].label if landscape in known else landscape
    drawn = saved_landscape_maps(cells, types, output, landscape=landscape, model=model, label=label, title=title,
                                 command="sfe figures landscape-maps")
    typer.echo(f"wrote {drawn}")


@figures_app.command("study-area")
def figures_study_area(
    group: list[str] = typer.Option(
        ..., "--group",
        help="LABEL=SOURCE: the landscapes of a registry (YAML) or of a run folder's cells.parquet, one colour each, "
        "in order; {n} in LABEL is their number; repeat (at most 4)",
    ),
    registry: list[Path] | None = typer.Option(
        None, "--registry", help="landscape registry (YAML) with the boxes of the run folders' landscapes; repeat"
    ),
    basemap: Path | None = typer.Option(
        None, "--basemap", help="country outlines (a vector file, e.g. the Natural Earth admin 0 countries)"
    ),
    highlight: list[str] | None = typer.Option(
        None, "--highlight",
        help="NAME=TEXT[@DX,DY[,ALIGN]]: mark a landscape and write TEXT DX, DY km away, aligned left (default), "
        "center or right; repeat",
    ),
    label: list[str] | None = typer.Option(None, "--label", help="TEXT@LON,LAT: a place name on the map; repeat"),
    frame: str | None = typer.Option(
        None, "--frame", help="W,S,E,N: the map frame in degrees", show_default="the landscapes with a margin"
    ),
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/study_area.png"),
) -> None:
    """Research: Where the landscapes are: each group as squares on an equal-area map."""
    from ..figures.study_area import GROUP_COLOURS, study_area_figure

    output = _figure_output(output, "study_area.png")
    sources = _labelled(group, "--group", "SOURCE")
    if len(sources) > len(GROUP_COLOURS):
        raise ConfigError(f"--group takes at most {len(GROUP_COLOURS)} groups, one per colour of the map")
    highlights = [_highlight(value) for value in highlight or []]
    places = [_place(value) for value in label or []]
    frame_box = None if frame is None else _frame(frame)
    if basemap is not None and not basemap.is_file():
        raise DataError(f"--basemap {basemap} not found")
    known = _registry_entries(registry)
    groups = {name: _group_members(source, known) for name, source in sources.items()}
    drawn = study_area_figure(groups, output, highlights=highlights, labels=places, frame_box=frame_box,
                              basemap=basemap, command="sfe figures study-area")
    typer.echo(f"wrote {drawn}")


@figures_app.command("hazard-maps")
def figures_hazard_maps(
    cells: Path = typer.Option(
        ..., "--cells", help="cells.parquet of an `sfe evaluate hazard --test space` run that fitted its models"
    ),
    landscape: str = typer.Option(..., "--landscape", help="the landscape drawn"),
    registry: list[Path] | None = typer.Option(
        None, "--registry", help="landscape registry (YAML) for the flight year in the panel titles; repeat",
        show_default="none: no year",
    ),
    data_root: Path | None = DATA_ROOT_OPTION,
    cover_cut: float = COVER_CUT_OPTION,
    height_cut: float = HEIGHT_CUT_OPTION,
    layout: str = typer.Option(
        "sheet", "--layout",
        help="sheet: the map sheet (predicted groups over the relief, LiDAR groups, errors, frame and tables); "
        "panels: the four equal panels of LiDAR, embeddings, land-cover map and differences",
    ),
    basemap: Path | None = BASEMAP_OPTION,
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/hazard_maps_<landscape>.png"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Research: Hazard groups of one landscape predicted and from LiDAR, as a map sheet over the relief when it is built."""
    import pandas as pd

    from ..figures.hazard import SPACE_WRITER, hazard_maps_figure

    if layout not in LAYOUTS:
        raise ConfigError(f"--layout must be one of {', '.join(LAYOUTS)}, not {layout!r}")
    output = _figure_output(output, f"hazard_maps_{landscape}.png")
    _cuts(cover_cut, height_cut)
    known = _registry_entries(registry)
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the figures of maps")
    if layout == "sheet":
        from .landscape_sheet import default_basemap, draw_landscape_sheet, space_sheet

        if output.suffix.lower() != ".png":
            raise ConfigError(f"the map sheet is written as a PNG: give an --output ending in .png, not {output.name}")
        outlines = default_basemap(basemap)
        table = pd.read_parquet(_required_file(cells, f"{SPACE_WRITER} when it fits its models"))
        sheet = space_sheet(table, landscape, data_root / landscape, known, record=cells.parent / "manifest.json",
                            basemap=outlines, cover_cut=cover_cut, height_cut=height_cut, writer=SPACE_WRITER)
        read = {"cells": cells, **({"terrain": sheet.terrain} if sheet.terrain else {}),
                **({"basemap": outlines} if outlines else {})}
        arguments = {"cells": cells, "landscape": landscape, "registry": registry, "data_root": data_root,
                     "cover_cut": cover_cut, "height_cut": height_cut, "layout": layout, "basemap": basemap,
                     "output": output, "json_out": json_out}
        draw_landscape_sheet(sheet, output, command="figures hazard-maps", read=read, arguments=arguments,
                             json_out=json_out)
        return
    table = pd.read_parquet(_required_file(cells, f"{SPACE_WRITER} when it fits its models"))
    year = known[landscape].year if landscape in known else None
    drawn = hazard_maps_figure(table, landscape, data_root / landscape, output, year=year, cover_cut=cover_cut,
                               height_cut=height_cut, command="sfe figures hazard-maps")
    typer.echo(f"wrote {drawn}")


@figures_app.command("hazard-landscapes")
def figures_hazard_landscapes(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate hazard --test space` run"),
    registry: list[Path] | None = typer.Option(
        None, "--registry", help="landscape registry (YAML) for the labels; repeat", show_default="none: the names"
    ),
    note: list[str] | None = NOTE_OPTION,
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/hazard_landscapes.png"),
) -> None:
    """Research: Forest cells in the LiDAR hazard group per landscape: embeddings against the land-cover map alone."""
    from ..figures.hazard import SPACE_WRITER, hazard_landscapes_figure

    output = _figure_output(output, "hazard_landscapes.png")
    notes = _named(note or [], "--note", "NAME=TEXT")
    labels = {name: entry.label for name, entry in _registry_entries(registry).items()}
    landscapes = _run_table(run, "landscapes.csv", SPACE_WRITER)
    results = _run_table(run, "results.csv", SPACE_WRITER)
    drawn = hazard_landscapes_figure(landscapes, results, output, labels=labels, notes=notes,
                                     command="sfe figures hazard-landscapes")
    typer.echo(f"wrote {drawn}")


@figures_app.command("update-plane")
def figures_update_plane(
    run: Path = typer.Option(..., "--run", help="folder of an `sfe evaluate hazard --test time` run"),
    note: list[str] | None = NOTE_OPTION,
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/update_plane.png"),
) -> None:
    """Research: The updated map against the old one per landscape, and changed cells caught against unchanged cells moved."""
    from ..figures.hazard import TIME_WRITER, update_plane_figure

    output = _figure_output(output, "update_plane.png")
    notes = _named(note or [], "--note", "NAME=TEXT")
    results = _run_table(run, "results.csv", TIME_WRITER)
    landscapes = _run_table(run, "landscapes.csv", TIME_WRITER)
    drawn = update_plane_figure(results, landscapes, output, notes=notes, command="sfe figures update-plane")
    typer.echo(f"wrote {drawn}")


@figures_app.command("update-maps")
def figures_update_maps(
    cells: Path = typer.Option(..., "--cells", help="cells.parquet of an `sfe evaluate update --save-cells` run"),
    landscape: str = typer.Option(..., "--landscape", help="the landscape drawn (its new flight)"),
    data_root: Path | None = DATA_ROOT_OPTION,
    registry: list[Path] | None = typer.Option(
        None, "--registry", help="landscape registries (YAML) of both flights, for their years in the titles; repeat",
        show_default="none: no years",
    ),
    suffix: str | None = typer.Option(
        None, "--pair-suffix", help="old flight of X is named X<suffix>, e.g. _2017 (its year in the titles)"
    ),
    forest: str = typer.Option("diverse", "--forest", help="forest type given to every cell, as in the time test"),
    cover_cut: float = COVER_CUT_OPTION,
    height_cut: float = HEIGHT_CUT_OPTION,
    output: Path | None = typer.Option(None, "--output", show_default="paths.outputs/figures/update_maps_<landscape>.png"),
) -> None:
    """Research: Hazard classes of one landscape from the old and new LiDAR and the updated map, over the relief when it is built."""
    import pandas as pd

    from ..figures.hazard import update_maps_figure
    from ..methods.hazard import GROUPS

    output = _figure_output(output, f"update_maps_{landscape}.png")
    _cuts(cover_cut, height_cut)
    if forest not in GROUPS:
        raise ConfigError(f"--forest must be one of {', '.join(GROUPS)}, not {forest!r}")
    known = _registry_entries(registry)
    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the figures of maps")
    table = pd.read_parquet(_required_file(cells, "sfe evaluate update --save-cells"))
    old = known.get(f"{landscape}{suffix}") if suffix else None
    new = known.get(landscape)
    years = (old.year if old else None, new.year if new else None)
    drawn = update_maps_figure(table, landscape, data_root / landscape, output, years=years, forest=forest,
                               cover_cut=cover_cut, height_cut=height_cut, command="sfe figures update-maps")
    typer.echo(f"wrote {drawn}")
