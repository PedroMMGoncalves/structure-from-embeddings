"""What the tools name their products by: the records beside a raster, sheet titles, layer names and the sheet file.

Reads the JSON records the package writes (the sidecar ``<stem>.json`` of a
product raster, the ``summary.json`` of a run); starts no process.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing

STRETCHES = {"cover": (0.0, 1.0), "height": (0.0, 30.0)}  # the stretch of the band layers of 3.1 and 3.3
TITLE_MAX = 80  # the longest sheet title (copies of figures/sheet, tested equal to the package's)
HAZARD_TITLE = "Structural fire hazard"
STRUCTURE_TITLE = "Vegetation structure types"
UNNAMED_AREA = "aoi"  # the layer of an exported study area whose name leaves no character a table name may hold


def read_record(path: str) -> dict[str, object] | None:
    """A JSON object read from ``path``; None when there is none or it cannot be read."""
    try:
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def sidecar(raster: str) -> dict[str, object] | None:
    """The record of a product raster, ``<stem>.json`` beside it; None when there is none or it cannot be read."""
    return read_record(os.path.splitext(raster)[0] + ".json")


def area_layer(name: object) -> str:
    """The layer a tool exports a study area into (``<run>/aoi.gpkg``): the user's layer name as a table name.

    As ``arcpy.ValidateTableName`` makes it, and as ArcGIS needs it to export:
    a character that is not a letter, a digit or ``_`` becomes ``_``, and a
    name that does not start with a letter takes a ``T`` (``Serra da Lousã``:
    ``Serra_da_Lousã``; ``2024 área``: ``T2024_área``). The package records
    this name as the study area's, so that products, sheets and tables name
    the user's area.
    """
    text = re.sub(r"\W", "_", str(name or "").strip())
    if not text.strip("_"):
        return UNNAMED_AREA
    return text if text[0].isalpha() else f"T{text}"


def name_area(gpkg: str, layer: str, name: object) -> bool:
    """Record the user's own spelling of a study area in the GeoPackage it was exported to (``area_layer`` made
    its table name): the layer's identifier in ``gpkg_contents``, which the package records as the area's name
    (``area.name`` of a product's record), so that titles show "Serra da Lousã", not "Serra_da_Lousã".

    False when there is nothing to record or the file cannot be written; the products then name the table.
    """
    text = str(name or "").strip()
    if not text or text == layer or not os.path.isfile(gpkg):  # sqlite3 would make a file that is not there
        return False
    try:
        with closing(sqlite3.connect(gpkg)) as database, database:
            changed = database.execute("UPDATE gpkg_contents SET identifier = ? WHERE table_name = ?",
                                       (text, layer)).rowcount
    except sqlite3.Error:
        return False
    return changed == 1


def area_name(record: Mapping[str, object]) -> str | None:
    """The study area a product's record names: its own name as the user wrote it, else its layer."""
    area = record.get("area")
    name = (area.get("name") or area.get("layer")) if isinstance(area, Mapping) else None
    return str(name) if name else None


def default_sheet(raster: str) -> str:
    """3.5 and the sheet of 3.3: ``<raster stem>_sheet.pdf`` beside the raster."""
    return os.path.splitext(raster)[0] + "_sheet.pdf"


def _short_title(head: str, name: object, year: object) -> str:
    """``head, name, year`` within ``TITLE_MAX`` characters, the name shortened when it is too long."""
    parts = [str(part) for part in (head, name, year) if part]
    title = ", ".join(parts)
    if len(title) > TITLE_MAX and name:
        room = TITLE_MAX - (len(title) - len(str(name))) - 3
        parts[1] = str(name)[:max(room, 1)] + "..."
        title = ", ".join(parts)
    return title[:TITLE_MAX]


def hazard_title(area: str, year: object) -> str:
    """The sheet title 3.3 gives: ``Structural fire hazard, {area}, {year}`` with the study area's layer name."""
    return _short_title(HAZARD_TITLE, area, year)


def sheet_title(raster: str) -> str | None:
    """3.5: the default title from the raster's sidecar, as the package makes it; None without a sidecar.

    A study area the tools exported is recorded under the user's own spelling (``name_area``).
    """
    record = sidecar(raster)
    if record is None:
        return None
    name = area_name(record)
    if not name:  # a map of `map update`, or a hazard map of one: the landscape its record or its structure's names
        upstream = read_record(str(record["structure_sidecar"])) if record.get("structure_sidecar") else None
        name = record.get("landscape") or (upstream or {}).get("landscape")
    return _short_title(HAZARD_TITLE if "cover_cut" in record else STRUCTURE_TITLE, name, record.get("year"))


def _product_name(raster: str, year: object = None) -> str:
    """The name of a product file, without the suffix of a structure map (``lousa_structure.tif``: lousa) and
    without the map's ``year`` at its end (``lousa 2024.tif``: lousa), which the names and titles add."""
    stem = os.path.splitext(os.path.basename(raster))[0]
    stem = stem[: -len("_structure")] if stem.endswith("_structure") else stem
    if year not in (None, "") and not isinstance(year, bool):
        for separator in (" ", "_", "-"):
            if stem.endswith(f"{separator}{year}") and len(stem) > len(str(year)) + 1:
                return stem[: -len(str(year)) - 1].rstrip(" _-")
    return stem


def structure_area(raster: str) -> tuple[str, object]:
    """3.4: the study area and year of a structure raster, from its sidecar: what its hazard map is named after.

    The area is the record's name (the user's spelling of an area the tools
    exported, ``name_area``) or the landscape of an updated LiDAR map;
    the product's name for a raster without either in its record.
    """
    record = sidecar(raster)
    name = area_name(record) if record is not None else None
    if not name and record is not None:  # a map of `map update` names its landscape
        name = record.get("landscape")
    year = record.get("year") if record is not None else None
    return (str(name) if name else _product_name(raster, year)), year


def hazard_layer_name(area: str, year: object) -> str:
    """The map layer of a hazard raster: ``{area} {year} structural fire hazard``."""
    return " ".join(str(part) for part in (area, year) if part not in (None, "")) + " structural fire hazard"
