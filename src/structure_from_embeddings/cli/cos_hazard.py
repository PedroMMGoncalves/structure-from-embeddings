"""The research part of `sfe map hazard`: ``--cos``, the forest types of the COS 2025 map, kept for the research.

The option, its check against ``--forest``, the end of the help of
``--forest`` that names it, and the map it makes. The product path,
``--forest`` with the forest types of any polygon layer through a mapping
table, is in ``cli.map_commands``; it imports these under names that the
region scan lists as research (``RESEARCH_NAMES`` in
``tests/test_region_agnostic.py``) and is scanned otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import typer

from ..base.errors import ConfigError, DataError
from ..data.tables import refuse_other_cell_size
from .common import default_data_root, product_manifest, settings_workspace, write_json_out

COS_OPTION = typer.Option(None, "--cos", help="COS 2025 GeoPackage [default: raw/cos/cos2025v1.gpkg under the data root, else under the workspace]")
IN_PLACE_OF_COS = ", in place of --cos"  # the end of the help of --forest


def refuse_cos_with_forest(cos: Path | None, forest: Path | None) -> None:
    """``--cos`` and ``--forest`` are two sources of the forest types: one of them at most."""
    if cos is not None and forest is not None:
        raise ConfigError("give --cos or --forest, not both")


def found_cos(data_root: Path) -> Path:
    """The COS 2025 GeoPackage under the data root, else under the workspace; a DataError naming both ways out."""
    from ..data.landcover import default_cos_path

    workspace = settings_workspace(required=False)
    places = [default_cos_path(data_root)] + ([default_cos_path(workspace)] if workspace else [])
    for place in places:
        if place.is_file():
            return place
    looked = " and ".join(str(place) for place in places)
    raise DataError(
        "no forest types: give a forest layer of the area with --forest, --forest-field and --forest-table, or, "
        "for mainland Portugal, the COS 2025 GeoPackage with --cos (published by the DGT, "
        f"https://snig.dgterritorio.gov.pt/); no COS file at {looked}")


def cos_hazard(*, structure: Path, output: Path, cos: Path | None, cover_cut: float, height_cut: float,
               data_root: Path | None, arguments: Mapping[str, object], json_out: Path | None) -> None:
    """``sfe map hazard`` without ``--forest``: the dominant COS 2025 class of each cell gives its forest type."""
    from ..base.runs import open_run
    from ..maps.cos_hazard import hazard_map

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "maps")
    cos_path = cos or found_cos(data_root)
    with open_run(
        product_manifest(output),
        command="map hazard",
        config={"structure": str(structure), "cos": str(cos_path), "cover_cut": cover_cut, "height_cut": height_cut},
        arguments=arguments,
    ) as run:
        sidecar = hazard_map(structure, cos_path, output, cover_cut=cover_cut, height_cut=height_cut)
        outputs = {key: path for key, path in (("map", output), ("sidecar", output.with_suffix(".json")))
                   if path.is_file()}
        for key, path in outputs.items():
            run.add_output(key, path)
    cells = sidecar["cells"]
    groups = ", ".join(str(cells[f"group_{g}"]) for g in range(1, 5))
    lines = [f"{cells['total']} cells: groups 1-4 {groups}; outside the COS forest classes "
             f"{cells['outside_forest']}; no data {cells['no_land_cover'] + cells['no_structure']}",
             f"wrote {output}"]
    for line in lines:
        typer.echo(line)
    write_json_out(json_out, command="map hazard", outputs=outputs, summary=lines)
