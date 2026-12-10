"""The map sheet of a test landscape from the command line: its inputs, its run manifest and its result.

``sfe figures map-sheet --predictions`` (any head's file of per-cell
predictions, the landscape's tables from the configured data roots) and
``sfe figures hazard-maps`` (the cells of a test in space) both end in
``draw_landscape_sheet``: the PNG, its manifest ``<stem>.manifest.json``
(with a warning when the landscape has no terrain model) and the
``--json-out`` result.

The outlines of the locator come from ``--basemap``, else from ``basemap``
in the ``[figures]`` table of ``settings.toml`` (a path, relative to the
project root); with neither the locator shows the landscapes only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from ..base.errors import ConfigError, DataError
from .common import finish_command, product_manifest

if TYPE_CHECKING:
    import pandas as pd

    from ..data.landscapes import Landscape
    from ..figures.map_sheet import SheetInput

SECTION = "figures"
BASEMAP_OPTION = typer.Option(
    None, "--basemap", help="country outlines for the locator (a vector file, e.g. the Natural Earth admin 0 countries)",
    show_default="basemap of [figures] in settings.toml, else none",
)


def default_basemap(value: Path | None) -> Path | None:
    """``value``, else ``basemap`` of ``[figures]``; a DataError for a file that does not exist."""
    from ..base.settings import load_paths, load_section

    if value is None:
        paths = load_paths()
        found = load_section(SECTION, project_root=paths.project_root).get("basemap")
        if not found:
            return None
        if not isinstance(found, str):
            raise ConfigError(f"basemap in [{SECTION}] of settings.toml must be a path")
        value = Path(found).expanduser()
        value = value if value.is_absolute() else paths.project_root / value
        if not value.is_file():
            raise ConfigError(f"basemap {value} of [{SECTION}] in settings.toml not found")
        return value
    if not value.is_file():
        raise DataError(f"--basemap {value} not found")
    return value


def predictions_sheet(predictions: Path, landscape: str, *, cells_meta: Path | None, record: Path | None,
                      registry: Sequence[Path] | None, data_roots: Sequence[Path], reference_root: Path | None,
                      basemap: Path | None, title: str | None, cover_cut: float,
                      height_cut: float) -> tuple[SheetInput, dict[str, Path], dict[str, Any]]:
    """The sheet of ``landscape`` from a predictions file, the files it read and what the manifest adds (the
    variant name of a head, which the note leaves out)."""
    from ..data.landscapes import DEFAULT_REGISTRY, load_registry
    from ..experiments.hazard_heads.roots import resolve_roots
    from ..experiments.hazard_heads.sheet_inputs import (
        default_record,
        landscape_cells,
        lidar_of,
        prediction_note,
        read_predictions,
        record_head,
        terrain_file,
    )
    from ..figures.map_sheet import OTHER_COLUMNS, sheet_input
    from ..methods.hazard import check_thresholds

    check_thresholds(cover_cut, height_cut)
    known = load_registry(list(registry) if registry else DEFAULT_REGISTRY)
    if landscape not in known:
        raise ConfigError(f"landscape {landscape!r} is in no --registry")
    outlines = default_basemap(basemap)
    roots = resolve_roots(data_roots, reference_root)
    table = lidar_of(read_predictions(predictions, cells_meta), known, roots)
    names = [str(n) for n in table["landscape"].unique()]
    if landscape not in names:
        raise DataError(f"{predictions} has no predictions of landscape {landscape!r}; it has {', '.join(names)}")
    entry = known[landscape]
    mine = table.loc[table["landscape"] == landscape, ["cell_id", "cover_hat", "height_hat"]]
    cells = landscape_cells(entry, roots).merge(mine, on="cell_id", how="left")
    terrain = terrain_file(landscape, roots)
    record = record if record is not None else default_record(predictions)
    note = prediction_note(record, table, landscape, entry.label, cells_meta)
    boxes = {n: known[n].bbox for n in names if n in known}
    sheet = sheet_input(landscape, cells, table[list(OTHER_COLUMNS)], landscape=entry, terrain=terrain, boxes=boxes,
                        basemap=outlines, note=note, title=title, cover_cut=cover_cut, height_cut=height_cut)
    read = {"predictions": predictions, **({"cells_meta": cells_meta} if cells_meta else {}),
            **({"record": record} if record.is_file() else {}), **({"terrain": terrain} if terrain else {}),
            **({"basemap": outlines} if outlines else {})}
    return sheet, read, {"head": record_head(record)}


def space_sheet(cells: pd.DataFrame, landscape: str, directory: Path, known: Mapping[str, Landscape], *,
                record: Path, basemap: Path | None, cover_cut: float, height_cut: float,
                writer: str) -> SheetInput:
    """The sheet of ``landscape`` from the cells of a test in space (``writer`` wrote them)."""
    import pandas as pd

    from ..experiments.hazard import SPACE_COLUMNS
    from ..experiments.hazard_heads.sheet_inputs import prediction_note
    from ..figures.map_sheet import OTHER_COLUMNS, sheet_input
    from ..figures.terrain import TERRAIN_FILE, cell_rows_cols

    missing = [c for c in SPACE_COLUMNS if c not in cells.columns]
    if missing:
        raise DataError(f"the cells have no columns {', '.join(missing)}; they are written by {writer}")
    names = [str(n) for n in pd.unique(cells["landscape"])]
    if landscape not in names:
        raise DataError(f"no cells of landscape {landscape!r}; the cells are of {', '.join(names)}")
    table = cells.rename(columns={"pred_cover": "cover_hat", "pred_height": "height_hat"})
    table = table.assign(forest_type=table["forest_type"].fillna("").astype(str))
    part = table[table["landscape"] == landscape].reset_index(drop=True)
    rows, cols = cell_rows_cols(part["cell_id"])
    mine = part[["forest_type", "cover", "height", "cover_hat", "height_hat"]].assign(row=rows, col=cols)
    terrain = directory / TERRAIN_FILE
    entry = known.get(landscape)
    note = prediction_note(record, table, landscape, entry.label if entry else landscape)
    boxes = {n: known[n].bbox for n in names if n in known}
    return sheet_input(landscape, mine, table[list(OTHER_COLUMNS)], landscape=entry,
                       terrain=terrain if terrain.is_file() else None, boxes=boxes, basemap=basemap, note=note,
                       cover_cut=cover_cut, height_cut=height_cut)


def draw_landscape_sheet(sheet: SheetInput, output: Path, *, command: str, read: Mapping[str, Path],
                         arguments: Mapping[str, Any], json_out: Path | None,
                         config: Mapping[str, Any] | None = None) -> None:
    """Draw the sheet to ``output`` with its manifest (``config`` added to its record); echo and record the summary
    and the warnings."""
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..figures.map_sheet import map_sheet_figure

    if output.suffix.lower() != ".png":
        raise ConfigError(f"the map sheet of a landscape is written as a PNG: give an --output ending in .png, "
                          f"not {output.name}")
    current().progress("map sheet", 0, 1, f"drawing {sheet.name}")
    record = {"landscape": sheet.name, "title": sheet.title, "cover_cut": sheet.cover_cut,
              "height_cut": sheet.height_cut, "note": sheet.note, **(config or {})}
    with open_run(product_manifest(output), command=command, config=record, arguments=dict(arguments)) as run:
        for key, path in read.items():
            run.add_input(key, path)
        result = map_sheet_figure(sheet, output, command=f"sfe {command}")
        for text in result.warnings:
            run.warn(text)
        run.add_output("sheet", result.path)
    classes = "hazard groups" if result.hazard else "structure classes (no forest type)"
    summary = []
    for where, table in ((sheet.label, result.here), ("all landscapes", result.everywhere)):
        row = table.loc["all"].astype(float).to_dict()
        summary.append(f"{where}: {int(row['cells']):,} forest cells, {row['right']:.1%} in the LiDAR class"
                       + (f", {row['under']:.1%} under, {row['over']:.1%} over" if result.hazard else ""))
    summary.insert(0, f"{sheet.label}: {classes}")
    if result.missing:
        summary.append(f"{result.missing:,} forest cells without a prediction")
    summary.append(f"wrote {result.path}")
    for line in summary:
        typer.echo(line)
    for text in result.warnings:
        typer.echo(f"warning: {text}")
        current().warning(text)
    current().progress("map sheet", 1, 1, "written")
    finish_command(command, json_out, outputs={"sheet": result.path}, summary=summary, warnings=list(result.warnings))


__all__ = ["BASEMAP_OPTION", "SECTION", "default_basemap", "draw_landscape_sheet", "predictions_sheet", "space_sheet"]
