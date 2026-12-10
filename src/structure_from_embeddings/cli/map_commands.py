"""`sfe map hazard` and `sfe map forest-table`: the structural fire hazard map and the mapping table it reads."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import typer

from ..base.errors import ConfigError
from .common import (
    DATA_ROOT_OPTION,
    FOREST_FIELD_HELP,
    FOREST_TABLE_HELP,
    JSON_OUT_OPTION,
    RESTART_OPTION,
    SHIPPED_FIELD,
    SHIPPED_TABLE,
    finish_command,
    product_manifest,
    replay_finished,
)
from .cos_hazard import COS_OPTION, IN_PLACE_OF_COS, cos_hazard, refuse_cos_with_forest
from .groups import map_app
from .legacy import renamed_options


@map_app.command("hazard")
def hazard_command(
    structure: Path = typer.Option(
        ..., "--structure", help="GeoTIFF written by `sfe map predict` or `sfe map update` (bands cover and height)"
    ),
    output: Path = typer.Option(..., "--output", help="GeoTIFF to write"),
    cos: Path | None = COS_OPTION,
    cover_cut: float = typer.Option(0.5, "--cover-cut", help="canopy cover from which a stand is closed, 0-1"),
    height_cut: float = typer.Option(8.0, "--height-cut", help="stand height from which a stand is tall, m"),
    data_root: Path | None = DATA_ROOT_OPTION,
    forest: Path | None = typer.Option(
        None, "--forest",
        help="forest-type polygon layer in any CRS (GeoPackage, shapefile, file geodatabase)" + IN_PLACE_OF_COS,
    ),
    forest_layer: str | None = typer.Option(None, "--forest-layer", help="layer of --forest [default: the first]"),
    forest_field: str | None = typer.Option(None, "--forest-field", help=FOREST_FIELD_HELP + SHIPPED_FIELD),
    forest_table: Path | None = typer.Option(None, "--forest-table", help=FOREST_TABLE_HELP + SHIPPED_TABLE),
    json_out: Path | None = JSON_OUT_OPTION,
    force: bool = RESTART_OPTION,
) -> None:
    """Classify a structure map into the structural fire hazard groups of Fernandes (2009).

    With --forest, the forest type of each cell is the dominant value of a
    polygon layer in any CRS, mapped to the forest types by --forest-table;
    cells whose value is not a forest type are class 0 (not assessed), cells
    without a structure value or a forest polygon are no data. Without it,
    the forest type is the dominant COS 2025 class; cells outside the COS
    forest classes are class 0, and the map must be in the CRS of the COS map
    (EPSG:3763). The groups are a structural potential under one simulated
    scenario, from predicted structure, not an observation of fire behaviour.
    With --run-dir, a --forest map that finished with the same values is kept:
    the same structure and table files and the same forest features (a new
    export of the same features is the same layer).
    """
    from ..maps.hazard import check_cuts

    # keywords, not keys: the research parameter cos stays a name, which the region scan leaves out
    arguments = dict(
        structure=structure, output=output, cos=cos, cover_cut=cover_cut, height_cut=height_cut,
        data_root=data_root, forest=forest, forest_layer=forest_layer, forest_field=forest_field,
        forest_table=forest_table, json_out=json_out,
    )
    check_cuts(cover_cut, height_cut)
    refuse_cos_with_forest(cos, forest)
    if forest is not None:
        _forest_hazard(structure=structure, output=output, forest=forest, layer=forest_layer, field=forest_field,
                       table=forest_table, cover_cut=cover_cut, height_cut=height_cut, arguments=arguments,
                       json_out=json_out, force=force)
        return
    if forest_layer is not None or forest_field is not None or forest_table is not None:
        raise ConfigError("--forest-layer, --forest-field and --forest-table go with --forest")
    cos_hazard(structure=structure, output=output, cos=cos, cover_cut=cover_cut, height_cut=height_cut,
               data_root=data_root, arguments=arguments, json_out=json_out)


def _forest_hazard(
    *,
    structure: Path,
    output: Path,
    forest: Path,
    layer: str | None,
    field: str | None,
    table: Path | None,
    cover_cut: float,
    height_cut: float,
    arguments: Mapping[str, object],
    json_out: Path | None,
    force: bool = False,
) -> None:
    """``sfe map hazard --forest``: the forest types of any polygon layer through a mapping table.

    With a run folder the forest layer is stamped by its features
    (``data.forest.layer_stamp``), as ``map train`` and ``map test`` stamp
    it: tool 3.3 exports a filtered or non-file layer again at each run, and
    a new export of the same features has other bytes.
    """
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..data.forest import layer_stamp, resolve_mapping
    from ..maps.forest_hazard import cut_warnings, forest_hazard_map

    layer_name, field_name, table_path, shipped = resolve_mapping(forest, layer, field, table)
    stamps = {"forest features": layer_stamp(forest, layer_name, field_name)} if current().folder else {}
    if replay_finished("map hazard", arguments, json_out, force=force,
                       inputs={"structure": structure, "forest_table": table_path}, stamps=stamps):
        return
    current().progress("hazard map", 0, 1, "forest types and hazard groups")
    with open_run(
        product_manifest(output),
        command="map hazard",
        config={"structure": str(structure), "forest": str(forest), "forest_layer": layer_name,
                "forest_field": field_name, "forest_table": table_path.name if shipped else str(table_path),
                "shipped_table": shipped,
                "cover_cut": cover_cut, "height_cut": height_cut},
        arguments=arguments,
        warnings=cut_warnings(cover_cut, height_cut),
    ) as run:
        if not shipped:  # a shipped table is recorded by name and sha256 in the sidecar
            run.add_input("forest_table", table_path)
        if forest.is_file():
            run.add_input("forest", forest)
        sidecar = forest_hazard_map(structure, forest, output, layer=layer_name, field=field_name,
                                    table=table_path, cover_cut=cover_cut, height_cut=height_cut)
        for text in sidecar["warnings"]:
            if text not in run.warnings:
                run.warn(text)
        outputs = {key: path for key, path in (("map", output), ("sidecar", output.with_suffix(".json")))
                   if path.is_file()}
        for key, path in outputs.items():
            run.add_output(key, path)
    cells = sidecar["cells"]
    groups = ", ".join(str(cells[f"group_{g}"]) for g in range(1, 5))
    lines = [
        f"{cells['total']} cells: groups 1-4 {groups}; not assessed {cells['not_assessed']}; "
        f"no data {cells['no_structure'] + cells['no_forest_polygon']}",
        f"forest types from {layer_name} ({field_name}) through {table_path.name}",
        f"wrote {output}",
    ]
    for line in lines:
        typer.echo(line)
    for text in sidecar["warnings"]:
        typer.echo(f"warning: {text}")
    current().progress("hazard map", 1, 1, "written")
    finish_command("map hazard", json_out, outputs=outputs, summary=lines, warnings=sidecar["warnings"],
                   limits=sidecar["limits"], test=sidecar["test"])


@map_app.command("forest-table", cls=renamed_options("map forest-table"))
def forest_table_command(
    forest: Path = typer.Option(
        ..., "--forest", help="forest-type polygon layer in any CRS (GeoPackage, shapefile, file geodatabase)"
    ),
    forest_field: str = typer.Option(
        ..., "--forest-field", help="text or integer field of --forest whose values the table maps"
    ),
    output: Path = typer.Option(..., "--output", help="CSV to write: value, area_ha, hazard_type, label"),
    forest_layer: str | None = typer.Option(None, "--forest-layer", help="layer of --forest [default: the first]"),
    aoi: Path | None = typer.Option(
        None, "--aoi", help="study area polygon layer: only the values inside it, with their area inside it"
    ),
    aoi_layer: str | None = typer.Option(None, "--aoi-layer", help="layer of --aoi [default: the first]"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Write the table from the values of a forest layer's field to the hazard types, for a user to fill.

    One row per value with its hectares (on an equal-area projection), largest
    first. hazard_type is pre-filled where a shipped table declares the field,
    and the types already filled in an existing --output are kept. The
    comments at the top list the allowed hazard types and none. Fill the
    table in a text editor or a spreadsheet, save it as CSV UTF-8 and give it
    to `sfe map hazard --forest-table`.
    """
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..data.forest import layer_fields, write_forest_table
    from ..geo.area import read_area
    from ..methods.hazard import GROUPS

    arguments = {"forest": forest, "field": forest_field, "output": output, "forest_layer": forest_layer, "aoi": aoi,
                 "aoi_layer": aoi_layer, "json_out": json_out}
    if output.suffix.lower() != ".csv":
        raise ConfigError(f"the mapping table is a CSV: give an --output ending in .csv, not {output.name}")
    layer, _crs, _fields = layer_fields(forest, forest_layer)
    area = read_area(aoi, aoi_layer) if aoi is not None else None
    current().progress("mapping table", 0, 1, f"areas of the values of {forest_field}")
    with open_run(product_manifest(output), command="map forest-table",
                  config={"forest": str(forest), "forest_layer": layer, "field": forest_field,
                          "aoi": None if aoi is None else str(aoi), "aoi_layer": None if area is None else area.layer},
                  arguments=arguments) as run:
        for key, path in (("forest", forest), ("aoi", aoi)):
            if path is not None and path.is_file():
                run.add_input(key, path)
        record = write_forest_table(forest, output, layer=layer, field_name=forest_field, allowed=GROUPS,
                                    within=None if area is None else area.geometry,
                                    within_crs=None if area is None else area.crs,
                                    within_name=None if area is None else area.layer)
        for text in record["warnings"]:
            run.warn(text)
        run.add_output("table", output)
    where = f" inside {record['study_area']}" if record["study_area"] else ""
    summary = [
        f"{record['values']} values of {forest_field} in {layer}{where}: {record['area_ha']:,.0f} ha",
        *([f"{record['prefilled']} hazard types pre-filled from {record['prefilled_from']}"]
          if record["prefilled_from"] else []),
        *([f"{record['kept']} hazard types kept from the table already at {output.name}"] if record["kept"] else []),
        f"{record['to_fill']} values to fill with one of: {record['hazard_types']}",
        f"wrote {output}",
    ]
    for line in summary:
        typer.echo(line)
    for text in record["warnings"]:
        typer.echo(f"warning: {text}")
    current().progress("mapping table", 1, 1, "written")
    finish_command("map forest-table", json_out, outputs={"table": output}, summary=summary,
                   warnings=record["warnings"])
