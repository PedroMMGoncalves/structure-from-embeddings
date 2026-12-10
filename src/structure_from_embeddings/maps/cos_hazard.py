"""Structural fire hazard map of a structure map, with the forest types of the COS 2025 map (``map hazard --cos``).

``hazard_map`` reads the ``cover`` and ``height`` bands of a GeoTIFF written
by ``sfe map predict`` or ``sfe map update``, takes the forest type of each
cell from the dominant COS 2025 level-4 class (``data.landcover``) and writes
the hazard group of Fernandes (2009) of each cell (``methods.hazard``) as an
8-bit raster with its colour table and class names, on the input's grid, with
a JSON sidecar. The class of a cell is decided in this order: no data where
no COS class covers it; 0 where the class is not a forest class, whatever the
structure; no data where cover or height is missing; else the group 1-4.

The groups describe a structural potential under one simulated scenario, from
predicted structure; they are not an observation of fire behaviour and have
not been checked at the mapped location.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..base.constants import PT_TM06
from ..base.errors import ConfigError, DataError
from ..base.files import write_text_atomic
from ..base.palette import HAZARD, TERRAIN_SWATCH, rgb
from ..data.landcover import (
    COS_CODE_FIELD,
    COS_LAYER,
    COS_PIXEL_M,
    cos_crs,
    dominant_classes,
    same_crs,
)
from ..methods.hazard import (
    COVER_CUT,
    FOREST_TYPES,
    GROUPS,
    HEIGHT_CUT,
    forest_type,
    hazard_group,
)
from .geotiff import write_class_raster
from .hazard import (
    HAZARD_DESCRIPTION,
    HAZARD_NODATA,
    HAZARD_WARNING,
    check_cuts,
    read_structure_bands,
)
from .limits import hazard_limits, inherited, write_limit_tags

HAZARD_CLASSES = {
    0: "outside the COS forest classes",
    1: "group 1 (lowest)",
    2: "group 2",
    3: "group 3",
    4: "group 4 (highest)",
}
NO_DATA_CLASS = "no data (no COS class, or a forest cell without a structure value)"
HAZARD_RULE = (
    "dominant COS level-4 class per cell from 10 m pixel centres; forest types, structures and groups "
    "from structure_from_embeddings.methods.hazard"
)


def _read_structure(path: Path) -> dict[str, Any]:
    """The grid, the CRS and the cover and height of a structure map; missing values are NaN.

    A map without a CRS is refused (ConfigError) before the COS map is read:
    the COS 2025 map is in ``PT_TM06`` and nothing is reprojected.
    """
    return read_structure_bands(
        path, pixel_m=COS_PIXEL_M, pixel_name="COS pixel",
        no_crs=f"; the COS map is in {PT_TM06}; write the structure map with --crs {PT_TM06}",
    )


BUILT_IN_RULE = "the package's built-in rule"
COS_DECLARES = {"attribution": "Direção-Geral do Território (DGT), Carta de Uso e Ocupação do Solo 2025",
                "licence": "CC BY 4.0"}


def _structure_record(sidecar: Path) -> dict[str, Any]:
    """The record of the structure map, or nothing when it is missing or unreadable."""
    if not sidecar.is_file():
        return {}
    try:
        found = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def hazard_map(
    structure: str | Path,
    cos: str | Path,
    output: str | Path,
    *,
    cover_cut: float = COVER_CUT,
    height_cut: float = HEIGHT_CUT,
) -> dict[str, Any]:
    """Write the hazard raster ``output`` and its sidecar ``<output stem>.json``; return the sidecar.

    ``structure`` is a GeoTIFF of ``sfe map predict`` or ``sfe map update``
    (bands found by their descriptions ``cover`` and ``height``); ``cos`` the
    COS 2025 GeoPackage, in whose CRS the structure map must be.
    """
    from .. import __version__  # noqa: PLC0415

    check_cuts(cover_cut, height_cut)
    structure, cos, output = Path(structure), Path(cos), Path(output)
    read = _read_structure(structure)
    if not cos.is_file():
        raise DataError(f"COS file not found: {cos}; give the COS 2025 GeoPackage with --cos")
    land_crs = cos_crs(cos)
    if not same_crs(read["crs"], land_crs):
        raise ConfigError(f"{structure} is in {read['crs']}; the COS map is in {land_crs}; "
                          f"write the structure map with --crs {land_crs}")
    transform, (n_rows, n_cols) = read["transform"], read["shape"]
    codes = dominant_classes(cos, left=transform.c, top=transform.f, n_rows=n_rows, n_cols=n_cols,
                             cell_m=transform.a, crs=read["crs"])
    forest = forest_type(codes.ravel()).reshape(codes.shape)
    cover, height = read["cover"], read["height"]
    group = hazard_group(forest.ravel(), cover.ravel(), height.ravel(), cover_cut, height_cut).reshape(codes.shape)
    valid = np.isfinite(cover) & np.isfinite(height)
    no_land_cover = codes == ""
    outside_forest = ~no_land_cover & (forest == "")
    in_forest = forest != ""
    mapped = in_forest & valid
    grid = np.full(codes.shape, HAZARD_NODATA, dtype=np.uint8)
    grid[outside_forest] = 0
    grid[mapped] = group[mapped]
    colours = {0: (*TERRAIN_SWATCH, 255), **{g: (*rgb(HAZARD[g - 1]), 255) for g in range(1, 5)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_class_raster(grid, output, transform=transform, crs=read["crs"], colours=colours,
                       description=HAZARD_DESCRIPTION, class_names=HAZARD_CLASSES, nodata=HAZARD_NODATA)
    structure_sidecar = structure.with_suffix(".json")
    upstream = _structure_record(structure_sidecar)
    test = upstream.get("test")
    limits = inherited(hazard_limits(test, layer=COS_LAYER, field=COS_CODE_FIELD, table=BUILT_IN_RULE),
                       upstream.get("limits"))
    write_limit_tags(output, limits)
    cells = {
        "no_land_cover": int(no_land_cover.sum()),
        "outside_forest": int(outside_forest.sum()),
        "no_structure": int((in_forest & ~valid).sum()),
        **{f"group_{g}": int((mapped & (grid == g)).sum()) for g in range(1, 5)},
        "total": int(grid.size),
    }
    sidecar = {
        "warning": HAZARD_WARNING,
        "structure_raster": str(structure),
        "structure_sidecar": str(structure_sidecar) if structure_sidecar.is_file() else None,
        "land_cover": {"path": str(cos), "layer": COS_LAYER, "field": COS_CODE_FIELD, "crs": land_crs,
                       "table_declares": dict(COS_DECLARES)},
        "crs": read["crs"],
        "cell_size_m": float(transform.a),
        "cover_cut": cover_cut,
        "height_cut": height_cut,
        "rule": HAZARD_RULE,
        "classes": {**{str(i): name for i, name in HAZARD_CLASSES.items()}, str(HAZARD_NODATA): NO_DATA_CLASS},
        "forest_types": FOREST_TYPES,
        "groups": GROUPS,
        "cells": cells,
        "forest_type_cells": {name: int((forest == name).sum()) for name in GROUPS},
        "area": upstream.get("area"),
        "year": upstream.get("year"),
        "limits": limits,
        "test": test,
        "version": __version__,
    }
    write_text_atomic(output.with_suffix(".json"), json.dumps(sidecar, indent=2))
    return sidecar


__all__ = [
    "HAZARD_CLASSES",
    "HAZARD_RULE",
    "NO_DATA_CLASS",
    "hazard_map",
]
