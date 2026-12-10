"""The validation of each tool's dialog: ``check`` gives its messages, before any command runs.

A mapping table is read here, from its header, so that a table the package
would refuse is refused in the dialog. Starts no process and makes no
request.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping
from functools import partial

from .command_lines import (
    LOCAL_PREFIX,
    MODEL_SUFFIX,
    class_list,
    landscape_names,
    model_folder,
    run_folder,
)
from .products import TITLE_MAX, read_record, sidecar
from .registry import (
    ACCOUNT_ACTIONS,
    AUTO,
    CORES,
    EXTRAPOLATION_REQUIRED,
    FAMILY_AUTO,
    FOREST_TOGETHER,
    LANDSCAPE_COUNT,
    LATEST,
    NAME_PATTERN,
    NAME_RULE,
    NO_PYTHON,
    SAVE_AND_TEST,
    SHOW_STATE,
    SIDE_KM,
    TOOLS,
    Tool,
    ToolError,
)
from .tables import table_messages

COVER_TESTED = (0.4, 0.6)  # the ranges the hazard rules were tested on
HEIGHT_TESTED = (6.0, 10.0)
MAX_PATH = 240
SYNCED_FOLDERS = ("onedrive", "dropbox", "google drive", "icloud")
SYSTEM_DRIVE_MIN_GB = 50.0
CLOUD_SUFFIXES = (".las", ".laz")  # .copc.laz ends in .laz
CELL_KM = 0.04
MAX_LANDSCAPES = 200
MIN_TESTED = 3  # landscapes the unseen-landscape test needs (maps/test.MIN_LANDSCAPES)
FEW_TESTED = 8  # below this, the test's ranges are wide (maps/test.FEW_LANDSCAPES)
FOREST_TRIPLE = ("forest", "forest_field", "table")
STRUCTURE_BANDS = ("cover", "height")  # the bands map hazard reads from a structure raster (maps/hazard.py)
OUTPUT_EXISTS = "The output exists: delete it or allow geoprocessing to overwrite outputs."
SHEET_LEFT = ("The output exists, made by a run that ended without its map sheet: run 3.5 Draw Map Sheet on it to draw "
              "the sheet, or allow geoprocessing to overwrite outputs to make the maps again.")
SUMMARY = "summary.json"  # the runner's record of a run in its run folder (sfe_runner.SUMMARY_FILE)


def check(key: str, values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """The validation messages of a tool: ``(parameter, "error" or "warning", text)``.

    ``values`` holds plain values: numbers, paths as text, ``overwrite`` (the
    overwrite setting of Pro) and ``grid_crs`` as a mapping with ``code``,
    ``projected`` and ``unit`` when one is set. For a feature layer ``x``,
    ``x_crs`` says whether it has a coordinate system and ``x_features`` how
    many features it has in use; either is left out (or None) when the layer
    could not be read. The mapping table is read here, from its header, so
    that a table the package would refuse is refused before any command
    runs. Starts no process and makes no request. A key that is no tool has no messages.
    """
    messages = CHECKS.get(key)
    return messages(values) if messages is not None else []


def _structure_map_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.1: the study area, a .tif output, the model and the grid coordinate system."""
    return (_layer_messages(TOOLS["3.1"], values) + _map_output_messages("3.1", values) + _model_check(values)
            + _crs_messages("grid_crs", values.get("grid_crs"), "grid coordinate system"))


def _hazard_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.3: the layers, a .tif output, the thresholds, the mapping table, the model and the grid coordinate system."""
    found = _layer_messages(TOOLS["3.3"], values) + _map_output_messages("3.3", values) + _cut_messages(values)
    table = str(values.get("table") or "")
    if table:
        found += table_messages("table", table)
    return found + _model_check(values) + _crs_messages("grid_crs", values.get("grid_crs"), "grid coordinate system")


def _hazard_raster_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.4: the structure raster, the forest layer, a .tif output, the thresholds and the mapping table."""
    found = _structure_messages(values) + _layer_messages(TOOLS["3.4"], values) + _map_output_messages("3.4", values)
    return found + _cut_messages(values) + (table_messages("table", str(values["table"]))
                                            if values.get("table") else [])


def _map_output_messages(key: str, values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.1, 3.3, 3.4 and 3.6: a .tif output in a folder; one whose run ended without its sheet points to 3.5."""
    output = str(values.get("output") or "")
    if not output:
        return []
    record = read_record(os.path.join(run_folder(output), SUMMARY)) if os.path.exists(output) else None
    refusal = SHEET_LEFT if record and record.get("tool") == key and record.get("missed") else OUTPUT_EXISTS
    return _output_messages("output", output, (".tif", ".tiff"), bool(values.get("overwrite")), refusal=refusal)


def _structure_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.4: the structure raster is a .tif with its sidecar, whose bands hold cover and height; it is not the output.

    The bands are read from the sidecar that ``map predict`` and ``map update``
    write, so the dialog opens no raster.
    """
    raster = str(values.get("structure") or "")
    if not raster:
        return []
    if not raster.lower().endswith((".tif", ".tiff")):
        return [("structure", "error", "The structure raster must be a .tif written by 3.1 Make Structure Map or 3.6 "
                                       "Update an Old LiDAR Map.")]
    output = str(values.get("output") or "")
    if output and os.path.normcase(os.path.abspath(output)) == os.path.normcase(os.path.abspath(raster)):
        return [("output", "error", "The output must not be the structure raster.")]
    if not os.path.isfile(raster):
        return []  # Pro reports a missing input
    record = sidecar(raster)
    if record is None:
        return [("structure", "error", f"{raster} has no sidecar: the hazard map needs the structure record")]
    bands = record.get("bands")
    if not isinstance(bands, Mapping) or any(band not in bands for band in STRUCTURE_BANDS):
        return [("structure", "error", f"{raster} has no band named cover or height: it was not written by 3.1 "
                                       "Make Structure Map or 3.6 Update an Old LiDAR Map.")]
    return []


def _update_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.6: a built landscape, a year not before its LiDAR, a .joblib update model, the tick, a .tif output.

    ``built`` in ``values`` maps the built landscapes of the landscape list
    to their LiDAR year, when there is one; without it the package checks the
    landscape and the year.
    """
    found: list[tuple[str, str, str]] = []
    name = str(values.get("landscape") or "")
    built = values.get("built")
    year = values.get("year")
    if name.startswith("-"):
        found.append(("landscape", "error", "A landscape name does not start with '-'."))
    elif name and isinstance(built, Mapping) and built:
        lidar = built.get(name)
        if name not in built:
            found.append(("landscape", "error", f"{name} is not a built landscape of the workspace: build it with 1.4 "
                                                "Build LiDAR Landscapes, or run 0.1 Check Settings to refresh "
                                                "the landscape list."))
        elif isinstance(year, int) and not isinstance(year, bool) and isinstance(lidar, int):
            if year < lidar:  # the package's message (maps/update.update_landscape)
                found.append(("year", "error", f"Year {year} is before the LiDAR year {lidar} of {name}: the update "
                                               "model only moves a map forward"))
            elif year == lidar:
                found.append(("year", "warning", f"{year} is the LiDAR year of {name}: its LiDAR map is the better "
                                                 "map of that year."))
    model = str(values.get("model") or "")
    if model and not model.lower().endswith(".joblib"):
        found.append(("model", "error", "The update model must be a .joblib file, which the command line writes "
                                        "(sfe map train-update)."))
    if values.get("extrapolation") is not True:
        found.append(("extrapolation", "error", EXTRAPOLATION_REQUIRED))
    return found + _map_output_messages("3.6", values)


def _cut_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.3 and 3.4: the thresholds in their ranges, with a warning outside the ranges the rules were tested on."""
    found: list[tuple[str, str, str]] = []
    cover, height = values.get("cover_cut"), values.get("height_cut")
    if isinstance(cover, (int, float)):
        if not 0.0 < cover < 1.0:
            found.append(("cover_cut", "error", "The cover threshold must lie between 0 and 1."))
        elif not COVER_TESTED[0] <= cover <= COVER_TESTED[1]:
            found.append(("cover_cut", "warning", f"Outside the tested range {COVER_TESTED[0]}-{COVER_TESTED[1]}."))
    if isinstance(height, (int, float)):
        if not height > 0.0:
            found.append(("height_cut", "error", "The height threshold must be positive."))
        elif not HEIGHT_TESTED[0] <= height <= HEIGHT_TESTED[1]:
            found.append(("height_cut", "warning",
                          f"Outside the tested range {HEIGHT_TESTED[0]:g}-{HEIGHT_TESTED[1]:g} m."))
    return found


def _model_check(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.1 and 3.3: a model folder that holds model.json, or a .joblib file."""
    model = str(values.get("model") or "")
    if model and not model.lower().rstrip("\\/").endswith((".joblib", MODEL_SUFFIX)):
        return [("model", "error", "The model must be a model folder (.sfemodel) from 2.1 Train a Model, or a "
                                   ".joblib file of an earlier version.")]
    if model and os.path.isdir(model) and not os.path.isfile(os.path.join(model, "model.json")):
        return [("model", "error", "The model folder holds no model.json: choose a folder written by 2.1 Train a "
                                   "Model.")]
    return []


def _crs_messages(name: str, crs: object, what: str) -> list[tuple[str, str, str]]:
    """A coordinate system that is set is projected, in metres, with an EPSG code."""
    if not isinstance(crs, Mapping) or not crs:
        return []
    if not crs.get("projected") or str(crs.get("unit", "")).lower() not in ("meter", "metre"):
        return [(name, "error", f"The {what} must be projected, in metres.")]
    if not crs.get("code"):
        return [(name, "error", f"The {what} needs an EPSG code.")]
    return []


def _accounts_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """0.2: a provider for every action but Show state, one of the list; for Save and test, one that needs an
    account, a user name and a password. ``values["providers"]`` and ``values["accounts"]`` come from the list
    cache, when there is one."""
    found: list[tuple[str, str, str]] = []
    action = str(values.get("action") or SHOW_STATE)
    if action not in ACCOUNT_ACTIONS:
        return [("action", "error", f"The action must be one of {', '.join(ACCOUNT_ACTIONS)}.")]
    if action == SHOW_STATE:
        return found
    provider = str(values.get("provider") or "")
    listed, needing = values.get("providers") or (), values.get("accounts") or ()
    if not provider:
        found.append(("provider", "error", "Choose the provider."))
    elif isinstance(listed, (list, tuple)) and listed and provider not in listed:
        found.append(("provider", "error", f"No provider {provider}: run 0.1 Check Settings to refresh the "
                                           "provider list."))
    elif action == SAVE_AND_TEST and isinstance(needing, (list, tuple)) and listed and provider not in needing:
        found.append(("provider", "error", f"{provider} needs no account: choose Test to check that it answers."))
    if action == SAVE_AND_TEST:
        if not str(values.get("user") or "").strip():
            found.append(("user", "error", "Give the user name of the account."))
        if not values.get("password"):
            found.append(("password", "error", "Give the password of the account."))
    return found


def _plan_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """1.1: the study area as in 3.3, a .gpkg output in a folder, the years, the grid coordinate system."""
    found = _layer_messages(TOOLS["1.1"], values)
    output = str(values.get("output") or "")
    if output:
        found += _output_messages("output", output, (".gpkg",), bool(values.get("overwrite")))
    years = values.get("years")
    if isinstance(years, (list, tuple)) and not years:
        found.append(("years", "error", "Give at least one year."))
    return found + _crs_messages("grid_crs", values.get("grid_crs"), "grid coordinate system")


def _propose_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """1.2: the study area, the number and side of the squares, the forest inputs (all three or none), the output."""
    found = _layer_messages(TOOLS["1.2"], values)
    n, side, share, seed = values.get("n"), values.get("size_km"), values.get("min_forest"), values.get("seed")
    if isinstance(n, int) and not LANDSCAPE_COUNT[0] <= n <= LANDSCAPE_COUNT[1]:
        found.append(("n", "error", f"The number of landscapes must lie between {LANDSCAPE_COUNT[0]} and "
                                    f"{LANDSCAPE_COUNT[1]}."))
    if isinstance(side, (int, float)) and not isinstance(side, bool):
        if not SIDE_KM[0] <= side <= SIDE_KM[1]:
            found.append(("size_km", "error", f"The side must lie between {SIDE_KM[0]} and {SIDE_KM[1]:g} km."))
        elif abs(side / CELL_KM - round(side / CELL_KM)) > 1e-6:
            found.append(("size_km", "error", "The side must be a multiple of 0.04 km (one 40 m cell)."))
    found += _forest_messages(values)
    if isinstance(share, (int, float)) and not 0.0 <= share <= 1.0:
        found.append(("min_forest", "error", "The minimum forest share must lie between 0 and 1."))
    if isinstance(seed, int) and seed < 0:
        found.append(("seed", "error", "The seed must be 0 or more."))
    table = str(values.get("table") or "")
    if table:
        found += table_messages("table", table)
    output = str(values.get("output") or "")
    if output:
        found += _output_messages("output", output, (".gpkg",), bool(values.get("overwrite")))
    return found


def _forest_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """1.2, 2.1 and 2.2: the forest layer, its field and the mapping table together or none; an error on each
    one missing when another is given."""
    if not any(values.get(name) for name in FOREST_TRIPLE):
        return []
    return [(name, "error", FOREST_TOGETHER) for name in FOREST_TRIPLE if not values.get(name)]


def _build_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """1.4: 1 to 200 landscapes, a provider and survey of the provider list (``providers``, ``surveys``)."""
    found = _layer_messages(TOOLS["1.4"], values)
    used = values.get("landscapes_features")
    if isinstance(used, int) and used > MAX_LANDSCAPES:
        found.append(("landscapes", "error", f"The layer has {used} features in use; at most {MAX_LANDSCAPES} "
                                             "landscapes are built at once."))
    provider = str(values.get("provider") or AUTO)
    survey = str(values.get("survey") or LATEST)
    listed = values.get("providers") or ()
    surveys = values.get("surveys") or {}
    if provider != AUTO and isinstance(listed, (list, tuple)) and listed and provider not in listed:
        found.append(("provider", "error", f"No provider {provider}: run 0.1 Check Settings to refresh the "
                                           "provider list."))
    elif provider != AUTO and survey != LATEST and isinstance(surveys, Mapping) and provider in surveys \
            and survey not in surveys[provider]:
        known = ", ".join(str(s) for s in surveys[provider])
        found.append(("survey", "error", f"{provider} has no survey {survey}; its surveys: {known}."))
    return found


def holds_point_clouds(folder: str, recursive: bool) -> bool:
    """Whether a folder (and its subfolders when ``recursive``) holds a LAS, LAZ or COPC file; stops at the first."""
    for _root, folders, files in os.walk(folder):
        if any(name.lower().endswith(CLOUD_SUFFIXES) for name in files):
            return True
        if not recursive:
            folders.clear()
    return False


def _local_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """1.3: the name and its use among the providers, the folder's files, the classes, the CRS and the year.

    ``values["providers"]`` holds the provider ids of the list cache, when there is one.
    """
    found: list[tuple[str, str, str]] = []
    name = str(values.get("name") or "")
    taken = values.get("providers") or ()
    if name and not NAME_PATTERN.match(name):
        found.append(("name", "error", NAME_RULE))
    elif name and isinstance(taken, (list, tuple, set)) and f"{LOCAL_PREFIX}{name}" in taken \
            and not values.get("overwrite"):
        found.append(("name", "error", f"The provider {LOCAL_PREFIX}{name} exists: choose another name, or allow "
                                       "geoprocessing to overwrite outputs to replace it."))
    folder = str(values.get("folder") or "")
    if folder and os.path.isdir(folder) and not holds_point_clouds(folder, bool(values.get("recursive"))):
        found.append(("folder", "error", f"No LAS/LAZ file in {folder}"
                                         + (" or its subfolders." if values.get("recursive") else ".")))
    for param, label in (("ground", "ground classes"), ("exclude", "excluded classes")):
        if class_list(values.get(param)) is None:
            found.append((param, "error", f"The {label} must be integers from 0 to 255 separated by commas."))
    ground, excluded = class_list(values.get("ground")) or [], class_list(values.get("exclude")) or []
    if set(ground) & set(excluded):
        found.append(("exclude", "error", "A class cannot be ground and excluded at once."))
    year = values.get("year")
    if isinstance(year, int) and not 1990 <= year <= 2100:
        found.append(("year", "error", "The year must be a flight year, such as 2023."))
    return found + _crs_messages("crs", values.get("crs"), "coordinate system")


def _settings_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """0.1: the Python exists; the workspace is writable, not synced, with room; threads and reserve in range."""
    found: list[tuple[str, str, str]] = []
    python = str(values.get("python") or "")
    if python and not os.path.isfile(python):
        found.append(("python", "error", NO_PYTHON.format(python=python)))
    workspace = str(values.get("workspace") or "")
    if workspace:
        if os.path.isdir(workspace) and not os.access(workspace, os.W_OK):
            found.append(("workspace", "error", f"Workspace {workspace} is not writable."))
        if any(folder in workspace.lower() for folder in SYNCED_FOLDERS):
            found.append(("workspace", "warning", "This folder is synced: caches, landscapes and products will be "
                                                  "uploaded. A folder outside it is better."))
        system = os.environ.get("SystemDrive", "C:").upper()
        if os.path.isdir(workspace) and os.path.splitdrive(os.path.abspath(workspace))[0].upper() == system:
            try:
                free: float | None = shutil.disk_usage(workspace).free / 1e9
            except OSError:
                free = None
            if free is not None and free < SYSTEM_DRIVE_MIN_GB:
                found.append(("workspace", "warning", f"{free:.0f} GB free on the system drive: a workspace on a "
                                                      f"drive with {SYSTEM_DRIVE_MIN_GB:g} GB or more is better."))
    threads = values.get("threads")
    if isinstance(threads, int) and not 1 <= threads <= CORES:
        found.append(("threads", "error", f"The threads per process must lie between 1 and {CORES}."))
    reserve = values.get("disk_reserve")
    if isinstance(reserve, (int, float)) and reserve < 0:
        found.append(("disk_reserve", "error", "The disk reserve must be 0 GB or more."))
    return found


def _model_messages(key: str, values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """2.1 and 2.2: the landscapes, the family and its settings, the typology file, the forest triple, the output.

    ``families`` in ``values`` are the family items of the model list
    (``map models``), when there is one: what each needs and its settings.
    """
    found = _layer_messages(TOOLS[key], values) + _forest_messages(values)
    if values.get("table"):
        found += table_messages("table", str(values["table"]))
    if key == "2.2":
        model = str(values.get("model") or "")
        if model and not os.path.isfile(os.path.join(model, "model.json")):
            found.append(("model", "error", "The model must be a model folder (.sfemodel) that holds model.json."))
        return found
    landscapes = landscape_names(values.get("landscapes"))
    if landscapes and len(landscapes) < MIN_TESTED:
        found.append(("landscapes", "warning", f"{len(landscapes)} landscapes: the model can be trained but cannot "
                                               "be tested; its error will be unknown."))
    elif landscapes and len(landscapes) < FEW_TESTED:
        found.append(("landscapes", "warning", f"{len(landscapes)} landscapes: the test's ranges will be wide; "
                                               f"{FEW_TESTED} or more are better."))
    family = str(values.get("family") or FAMILY_AUTO)
    families = values.get("families")
    declared = {str(item["id"]): item for item in families if isinstance(item, dict)} \
        if isinstance(families, (list, tuple)) else {}
    entry = declared.get(family)
    if entry is not None and not entry.get("available", True):
        found.append(("family", "error", str(entry.get("reason") or f"Family {family} cannot run here.")))
    try:
        settings = parse_settings(str(values.get("settings") or ""))
    except ToolError as error:
        found.append(("settings", "error", str(error)))
    else:
        allowed = [str(s["name"]) for s in entry.get("settings", [])] if entry is not None else []
        unknown = [name for name in settings if entry is not None and name not in allowed]
        if settings and family == FAMILY_AUTO:
            found.append(("settings", "error", "Model settings need a family: choose one instead of auto."))
        elif unknown:
            found.append(("settings", "error", f"Unknown setting '{unknown[0]}' for {family}; allowed: "
                                               f"{', '.join(allowed) or 'none'}"))
    if values.get("typology") == "file" and not values.get("typology_file"):
        found.append(("typology_file", "error", "Give the typology.json of an earlier model, or choose own or "
                                                "project."))
    output = model_folder(str(values.get("output") or ""))
    if output:
        # an output that holds no model.json (only its _run, after a training that stopped) is a run to resume
        overwrite = bool(values.get("overwrite"))
        found += _output_messages("output", output, (MODEL_SUFFIX,), overwrite,
                                  exists=os.path.isfile(output) or os.path.isfile(os.path.join(output, "model.json")))
    return found


def parse_settings(text: str) -> dict[str, str]:
    """``name=value; name=value`` as the package reads ``--params``; ToolError for another form."""
    found: dict[str, str] = {}
    for part in text.replace("\n", ";").split(";"):
        if not part.strip():
            continue
        name, equals, value = part.partition("=")
        if not equals or not name.strip() or not value.strip():
            raise ToolError(f"Model settings are name=value; name=value, not {part.strip()!r}.")
        found[name.strip()] = value.strip()
    return found


def _table_tool_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.2: the layers' coordinate systems and features; a .csv output, refused when it exists and may not be replaced."""
    found = _layer_messages(TOOLS["3.2"], values)
    output = str(values.get("output") or "")
    if output:
        found += _output_messages("output", output, (".csv",), True)
        if not values.get("overwrite") and os.path.exists(output):
            found.append(("output", "error", "The table exists: allow geoprocessing to overwrite outputs to write it "
                                             "again (the hazard types already filled are kept), or choose another file."))
    return found


def _sheet_messages(values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """3.5: a .tif with its sidecar; a title that fits; a .pdf output whose PNG may be written beside it."""
    found: list[tuple[str, str, str]] = []
    raster = str(values.get("raster") or "")
    if raster:
        if not raster.lower().endswith((".tif", ".tiff")):
            found.append(("raster", "error", "The product raster must be a .tif written by a map tool."))
        elif os.path.isfile(raster) and not os.path.isfile(os.path.splitext(raster)[0] + ".json"):
            found.append(("raster", "error", f"{raster} has no sidecar: the sheet needs the product record"))
    title = str(values.get("title") or "")
    if len(title) > TITLE_MAX:
        found.append(("title", "error", f"The title has {len(title)} characters; at most {TITLE_MAX} fit."))
    output = str(values.get("output") or "")
    if output:
        overwrite = bool(values.get("overwrite"))
        found += _output_messages("output", output, (".pdf",), overwrite)
        png = os.path.splitext(output)[0] + ".png"
        if not overwrite and not os.path.exists(output) and os.path.exists(png):
            found.append(("output", "error", f"{os.path.basename(png)} exists beside the sheet: delete it or allow "
                                             "geoprocessing to overwrite outputs."))
    return found


def _layer_messages(tool: Tool, values: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """Every feature layer has a coordinate system, and the features in use the tool needs."""
    found: list[tuple[str, str, str]] = []
    for param in tool.parameters:
        if param.datatype != "GPFeatureLayer":
            continue
        what = param.label.lower()
        has = "have" if what.endswith("s") else "has"  # "The landscape polygons have ..."
        if values.get(f"{param.name}_crs") is False:
            found.append((param.name, "error", f"The {what} {has} no coordinate system: define one with Define "
                                               "Projection."))
        used = values.get(f"{param.name}_features")
        if not param.min_features or not isinstance(used, int) or used >= param.min_features:
            continue
        if used == 0:
            text = f"The {what} {has} no feature in use: clear the selection or change the definition query."
        else:
            text = f"The {what} {has} {used} features in use; at least {param.min_features} are needed."
        found.append((param.name, "error", text))
    return found


def _output_messages(name: str, path: str, suffixes: tuple[str, ...], overwrite: bool,
                     exists: bool | None = None, refusal: str = OUTPUT_EXISTS) -> list[tuple[str, str, str]]:
    """The checks of an output path; ``exists`` (default: the path exists) says whether it holds an output, and
    ``refusal`` is the error for one that exists while overwriting is off."""
    found: list[tuple[str, str, str]] = []
    lower = path.lower()
    if ".gdb\\" in lower.replace("/", "\\") or lower.endswith(".gdb"):
        found.append((name, "error", f"Geodatabase outputs are not supported: choose a {suffixes[0]} in a folder."))
    elif not lower.endswith(suffixes):
        found.append((name, "error", f"The output must end with {suffixes[0]}."))
    if len(path) > MAX_PATH:
        found.append((name, "error", f"The path has {len(path)} characters; at most {MAX_PATH} are supported."))
    if any(folder in lower for folder in SYNCED_FOLDERS):
        found.append((name, "warning", "This folder is synced: large outputs and run folders will be uploaded."))
    if not overwrite and (os.path.exists(path) if exists is None else exists):
        found.append((name, "error", refusal))
    return found


# the checks of each tool, in the order of TOOLS (a test holds them to the same keys)
CHECKS: dict[str, Callable[[Mapping[str, object]], list[tuple[str, str, str]]]] = {
    "0.1": _settings_messages,
    "0.2": _accounts_messages,
    "1.1": _plan_messages,
    "1.2": _propose_messages,
    "1.3": _local_messages,
    "1.4": _build_messages,
    "2.1": partial(_model_messages, "2.1"),
    "2.2": partial(_model_messages, "2.2"),
    "3.1": _structure_map_messages,
    "3.2": _table_tool_messages,
    "3.3": _hazard_messages,
    "3.4": _hazard_raster_messages,
    "3.5": _sheet_messages,
    "3.6": _update_messages,
}
