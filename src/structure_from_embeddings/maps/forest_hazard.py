"""Structural fire hazard map of a structure map, with the forest types of any polygon layer.

``forest_hazard_map`` reads the ``cover`` and ``height`` bands of a GeoTIFF
written by ``sfe map predict`` or ``sfe map update`` (any projected CRS), lays
the forest layer on its grid (``data.forest.dominant_values``: reprojected as
vectors, dominant value per cell from 10 m pixel centres), maps the values to
forest types through a mapping table, and writes the hazard group of
Fernandes (2009) of each cell (``methods.hazard``) as an 8-bit raster with
its colour table, class names and limit tags, with a JSON sidecar. The
limits are those of a hazard map followed by any line of the structure map's
own limits that they lack (the update line of a map of ``sfe map update``).

The class of a cell is decided in this order: no data (255) where the
structure map has no value, which covers the cells outside a study area, and
where no forest polygon lies; 0 (not assessed) where the cell's value is not
a forest type in the table (``none``, or not listed); else the group 1-4.
With the shipped COS 2025 table this gives the classes of ``maps.cos_hazard``
on every cell that has a structure value.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..base.files import write_text_atomic
from ..base.palette import HAZARD, TERRAIN_SWATCH, hex_colour, rgb
from ..data.forest import NOT_A_FOREST_TYPE, dominant_values, mappings_dir, read_table
from ..methods.hazard import COVER_CUT, COVER_CUTS, GROUPS, HEIGHT_CUT, HEIGHT_CUTS, hazard_group
from .geotiff import write_class_raster
from .hazard import (
    HAZARD_DESCRIPTION,
    HAZARD_NODATA,
    HAZARD_WARNING,
    check_cuts,
    read_structure_bands,
)
from .limits import hazard_limits, inherited, write_limit_tags

FOREST_HAZARD_CLASSES = {
    0: "not assessed (not a forest type in the mapping)",
    1: "group 1 (lowest)",
    2: "group 2",
    3: "group 3",
    4: "group 4 (highest)",
}
FOREST_NO_DATA_CLASS = "no data (outside the area, no forest polygon, or no structure value)"
FOREST_HAZARD_RULE = (
    "dominant value of the forest layer per cell from 10 m pixel centres, mapped to forest types by the table; "
    "structures and groups from structure_from_embeddings.methods.hazard"
)
UNMAPPED_LISTED = 8  # the unmapped values named in the warning, largest first


def legend() -> list[dict[str, Any]]:
    """Value, label and colour of each class, no data last (``colour`` None: transparent)."""
    colours = {0: TERRAIN_SWATCH, **{g: rgb(HAZARD[g - 1]) for g in range(1, 5)}}
    entries: list[dict[str, Any]] = [
        {"value": value, "label": label, "colour": hex_colour(colours[value])}
        for value, label in FOREST_HAZARD_CLASSES.items()
    ]
    entries.append({"value": HAZARD_NODATA, "label": FOREST_NO_DATA_CLASS, "colour": None})
    return entries


def cut_warnings(cover_cut: float, height_cut: float) -> list[str]:
    """Warnings for thresholds outside the range the hazard rules were tested on."""
    found = []
    if not min(COVER_CUTS) <= cover_cut <= max(COVER_CUTS):
        found.append(f"The cover threshold {cover_cut:g} lies outside the tested range "
                     f"{min(COVER_CUTS):g}-{max(COVER_CUTS):g}")
    if not min(HEIGHT_CUTS) <= height_cut <= max(HEIGHT_CUTS):
        found.append(f"The height threshold {height_cut:g} m lies outside the tested range "
                     f"{min(HEIGHT_CUTS):g}-{max(HEIGHT_CUTS):g} m")
    return found


def _structure_record(structure: Path) -> dict[str, Any]:
    sidecar = structure.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    try:
        found = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def forest_hazard_map(
    structure: str | Path,
    forest: str | Path,
    output: str | Path,
    *,
    layer: str,
    field: str,
    table: str | Path,
    cover_cut: float = COVER_CUT,
    height_cut: float = HEIGHT_CUT,
) -> dict[str, Any]:
    """Write the hazard raster ``output`` and its sidecar ``<output stem>.json``; return the sidecar.

    ``forest`` is a polygon layer in any CRS whose ``field`` holds the values
    that ``table`` (``data.forest.read_table``) maps to the forest types of
    ``methods.hazard.GROUPS`` or to ``none``.
    """
    from .. import __version__  # noqa: PLC0415

    check_cuts(cover_cut, height_cut)
    structure, forest, output = Path(structure), Path(forest), Path(output)
    mapping = read_table(table, allowed=GROUPS)
    shipped = Path(table).resolve().parent == mappings_dir()
    read = read_structure_bands(structure, pixel_m=10.0, pixel_name="pixel of the forest layer",
                                no_crs=": write the structure map with sfe map predict or sfe map update")
    transform, (n_rows, n_cols) = read["transform"], read["shape"]
    values = dominant_values(forest, layer=layer, field_name=field, left=transform.c, top=transform.f,
                             n_rows=n_rows, n_cols=n_cols, cell_m=transform.a, crs=read["crs"])
    kinds = np.array([mapping.types.get(v, "") for v in values.ravel()], dtype=object).reshape(values.shape)
    forest_types = np.where(kinds == NOT_A_FOREST_TYPE, "", kinds).astype(object)
    cover, height = read["cover"], read["height"]
    group = hazard_group(forest_types.ravel(), cover.ravel(), height.ravel(), cover_cut, height_cut)
    group = group.reshape(values.shape)
    valid = np.isfinite(cover) & np.isfinite(height)
    polygon = values != ""
    is_forest = forest_types != ""
    not_assessed = valid & polygon & ~is_forest
    mapped = valid & is_forest
    grid = np.full(values.shape, HAZARD_NODATA, dtype=np.uint8)
    grid[not_assessed] = 0
    grid[mapped] = group[mapped]
    colours = {0: (*TERRAIN_SWATCH, 255), **{g: (*rgb(HAZARD[g - 1]), 255) for g in range(1, 5)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_class_raster(grid, output, transform=transform, crs=read["crs"], colours=colours,
                       description=HAZARD_DESCRIPTION, class_names=FOREST_HAZARD_CLASSES, nodata=HAZARD_NODATA)
    cell_ha = float(transform.a) ** 2 / 1e4
    unlisted = valid & polygon & (kinds == "")
    names, counts = np.unique(values[unlisted].astype(str), return_counts=True)
    ranked = sorted(zip(names.tolist(), counts.tolist(), strict=True), key=lambda pair: (-pair[1], pair[0]))
    unmapped = [{"value": str(v), "cells": int(n), "ha": round(int(n) * cell_ha, 2)} for v, n in ranked]
    warnings = cut_warnings(cover_cut, height_cut)
    if unmapped:
        shown = ", ".join(f"'{e['value']}' {e['ha']:,.0f} ha" for e in unmapped[:UNMAPPED_LISTED])
        warnings.append(f"Values without a mapping are shown as class 0: {shown}"
                        + (", ..." if len(unmapped) > UNMAPPED_LISTED else ""))
    if not (valid & polygon).any():
        warnings.append("No cell with a structure value lies on a forest polygon: the map holds no data")
    upstream = _structure_record(structure)
    test = upstream.get("test")
    limits = inherited(hazard_limits(test, layer=layer, field=field, table=mapping.name), upstream.get("limits"))
    write_limit_tags(output, limits)
    cells = {
        "no_structure": int((~valid).sum()),
        "no_forest_polygon": int((valid & ~polygon).sum()),
        "not_assessed": int(not_assessed.sum()),
        **{f"group_{g}": int((mapped & (grid == g)).sum()) for g in range(1, 5)},
        "total": int(grid.size),
    }
    sidecar = {
        "warning": HAZARD_WARNING,
        "structure_raster": str(structure),
        "structure_sidecar": str(structure.with_suffix(".json")) if upstream else None,
        # a shipped table is named, not located: its place depends on where the package is installed
        "forest": {"path": str(forest), "layer": layer, "field": field,
                   "table": mapping.name if shipped else mapping.path, "shipped_table": shipped,
                   "table_sha256": mapping.sha256, "table_declares": mapping.declares},
        "crs": read["crs"],
        "cell_size_m": float(transform.a),
        "cover_cut": cover_cut,
        "height_cut": height_cut,
        "rule": FOREST_HAZARD_RULE,
        "classes": {**{str(i): name for i, name in FOREST_HAZARD_CLASSES.items()},
                    str(HAZARD_NODATA): FOREST_NO_DATA_CLASS},
        "legend": legend(),
        "groups": GROUPS,
        "cells": cells,
        "hazard_type_cells": {name: int((valid & (forest_types == name)).sum()) for name in GROUPS},
        "unmapped": unmapped,
        "unfilled_in_table": list(mapping.unfilled),
        "area": upstream.get("area"),
        "year": upstream.get("year"),
        "limits": limits,
        "test": test,
        "warnings": warnings,
        "version": __version__,
    }
    write_text_atomic(output.with_suffix(".json"), json.dumps(sidecar, indent=2))
    return sidecar


__all__ = [
    "FOREST_HAZARD_CLASSES",
    "FOREST_HAZARD_RULE",
    "FOREST_NO_DATA_CLASS",
    "cut_warnings",
    "forest_hazard_map",
    "legend",
]
