"""`sfe figures map-sheet`: the sheet of a map (tool 3.5), or the map sheet of a test landscape.

With ``--map`` it draws the one-page A4 sheet of a hazard or structure
GeoTIFF; with ``--predictions`` and ``--landscape``, the map sheet of a
landscape with LiDAR: the predicted classes over the relief, the LiDAR
classes, the differences, the frame and the tables (``figures.map_sheet``).
It runs in a tool's run folder and writes its JSON result (``--json-out``)
for the toolbox; it is not resumed, as it takes seconds to make again.
"""

from __future__ import annotations

from pathlib import Path

import typer

from ..base.errors import ConfigError
from .common import JSON_OUT_OPTION, default_output, finish_command, product_manifest
from .groups import figures_app
from .landscape_sheet import BASEMAP_OPTION

# literals so that --help shows them; tests/cli/test_figures_commands.py pins them to methods.hazard
SHEET_COVER_CUT = typer.Option(0.5, "--cover-cut", help="canopy cover threshold: open below, closed at or above")
SHEET_HEIGHT_CUT = typer.Option(8.0, "--height-cut", help="stand height threshold in m: low below, tall at or above")


@figures_app.command("map-sheet")
def figures_map_sheet(
    map_file: Path | None = typer.Option(
        None, "--map", help="GeoTIFF of `sfe map hazard` or `sfe map predict`, with its sidecar <stem>.json: "
        "the one-page sheet of the map"
    ),
    predictions: Path | None = typer.Option(
        None, "--predictions",
        help="per-cell predictions of any head (cover_hat and height_hat, by cell_id or by row of --cells-meta): "
        "the map sheet of --landscape against its LiDAR",
    ),
    landscape: str | None = typer.Option(None, "--landscape", help="the landscape drawn, with --predictions"),
    cells_meta: Path | None = typer.Option(
        None, "--cells-meta",
        help="cells table whose rows the index of --predictions numbers (the base meta of the hazard heads); its "
        "LiDAR cover, height and forest types serve the table of all landscapes",
    ),
    record: Path | None = typer.Option(
        None, "--record", help="run record of the predictions, for the note under the map",
        show_default="<predictions stem>.json, else manifest.json beside the predictions",
    ),
    registry: list[Path] | None = typer.Option(
        None, "--registry", help="landscape registry (YAML) of the landscapes; repeat to merge several",
        show_default="configs/landscapes.yaml",
    ),
    data_root: list[Path] | None = typer.Option(
        None, "--data-root", help="folder of built landscapes, searched in order; repeat",
        show_default="data_roots of [hazard_heads], else paths.data",
    ),
    reference_root: Path | None = typer.Option(
        None, "--reference-root", help="folder of <name>/reference_40m.parquet, the forest types of the cells",
        show_default="reference_root of [hazard_heads], else the first data root",
    ),
    basemap: Path | None = BASEMAP_OPTION,
    cover_cut: float = SHEET_COVER_CUT,
    height_cut: float = SHEET_HEIGHT_CUT,
    title: str | None = typer.Option(
        None, "--title", help="title of the sheet (with --map at most 80 characters)",
        show_default="from the sidecar: 'Structural fire hazard, {area}, {year}'; with --predictions "
        "'{label} – Structural fire hazard predicted from satellite embeddings'",
    ),
    output: Path | None = typer.Option(
        None, "--output", help="with --map the PDF to write, the PNG beside it; with --predictions the PNG",
        show_default="<map stem>_sheet.pdf; paths.outputs/figures/map_sheet_<landscape>.png",
    ),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """A one-page sheet of a map, or the map sheet of a test landscape against LiDAR.

    With --map: an A4 sheet of a hazard or structure map, as PDF and PNG, for
    a report: the map with the study area, a legend with the area of each
    class in ha and %, the inputs, the model's unseen-landscape test, the
    limits of the product and the sources with their licences, all from the
    product's records.

    With --predictions and --landscape: the predicted hazard groups over the
    relief, the LiDAR groups, the under- and over-predicted cells, a
    graticule, legend, scale bar, north arrow and locator, the tables of the
    landscape and of every landscape of the predictions, and a note from the
    run record; structure classes when the landscape has no forest types.
    """
    if (map_file is None) == (predictions is None):
        raise ConfigError("give --map (the sheet of a map) or --predictions with --landscape (the map sheet of a "
                          "test landscape), one of the two")
    if predictions is not None:
        from .landscape_sheet import draw_landscape_sheet, predictions_sheet

        if not landscape:
            raise ConfigError("--predictions needs --landscape, the landscape drawn")
        output = default_output(output, f"figures/map_sheet_{landscape}.png")
        arguments = {"predictions": predictions, "landscape": landscape, "cells_meta": cells_meta, "record": record,
                     "registry": registry, "data_root": data_root, "reference_root": reference_root,
                     "basemap": basemap, "cover_cut": cover_cut, "height_cut": height_cut, "title": title,
                     "output": output, "json_out": json_out}
        if output.suffix.lower() != ".png":
            raise ConfigError(f"the map sheet of a landscape is written as a PNG: give an --output ending in .png, "
                              f"not {output.name}")
        sheet, read, config = predictions_sheet(predictions, landscape, cells_meta=cells_meta, record=record,
                                        registry=registry, data_roots=data_root or (), reference_root=reference_root,
                                        basemap=basemap, title=title, cover_cut=cover_cut, height_cut=height_cut)
        draw_landscape_sheet(sheet, output, command="figures map-sheet", read=read, arguments=arguments,
                             json_out=json_out, config=config)
        return
    assert map_file is not None
    _product_sheet(map_file, title, output, json_out)


def _product_sheet(map_file: Path, title: str | None, output: Path | None, json_out: Path | None) -> None:
    from ..base.jobs import current
    from ..base.runs import open_run
    from ..figures.sheet import CUT_WARNING, WRITER, draw_sheet, sheet_content

    output = output if output is not None else map_file.with_name(f"{map_file.stem}_sheet.pdf")
    arguments = {"map": map_file, "title": title, "output": output, "json_out": json_out}
    if output.suffix.lower() != ".pdf":
        raise ConfigError(f"the sheet is written as a PDF: give an --output ending in .pdf, not {output.name}")
    current().progress("map sheet", 0, 1, "reading the product and its records")
    sheet = sheet_content(map_file, title)
    with open_run(product_manifest(output), command="figures map-sheet",
                  config={"map": str(map_file), "title": sheet.title, "kind": sheet.kind}, arguments=arguments) as run:
        for key, path in (("map", map_file), ("sidecar", map_file.with_suffix(".json"))):
            run.add_input(key, path)
        pdf, png, cut = draw_sheet(sheet, output, command=WRITER)
        warnings = [CUT_WARNING.format(lines=cut)] if cut else []
        for text in warnings:
            run.warn(text)
        run.add_output("sheet", pdf)
        run.add_output("png", png)
    summary = [f"{sheet.title}: {len(sheet.classes)} classes, {sheet.total_hectares:,.0f} ha with a class",
               sheet.test_line, f"wrote {pdf} and {png.name}"]
    for line in summary:
        typer.echo(line)
    for text in warnings:
        typer.echo(f"warning: {text}")
        current().warning(text)
    current().progress("map sheet", 1, 1, "written")
    finish_command("figures map-sheet", json_out, outputs={"sheet": pdf, "png": png}, summary=summary,
                   warnings=warnings, limits=list(sheet.limits))
