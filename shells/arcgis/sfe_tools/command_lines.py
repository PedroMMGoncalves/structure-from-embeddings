"""The command lines a tool runs, and where its files go: the workspace's folders and each tool's run folder.

``calls`` gives the argument lists of the package commands a tool runs,
which the runner (``sfe_runner``) starts as ``<python> -m
structure_from_embeddings.cli <argv>``. Numbers are written with ``repr``
from the values Pro gives (``.value``), so a decimal comma in the system
locale never reaches a command line, and every option is one ``--flag=value``
argument, so that a value starting with a minus is never read as an option.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from functools import partial

from .products import default_sheet
from .registry import (
    ACCOUNT_ACTIONS,
    AUTO,
    CONTRACT,
    DEVICES,
    EXTRAPOLATION_REQUIRED,
    FAMILY_AUTO,
    FOREST_TOGETHER,
    LATEST,
    MAX_DOWNLOAD_GB,
    NAME_PATTERN,
    NAME_RULE,
    REMOVE,
    SAVE_AND_TEST,
    SHOW_STATE,
    TEST,
    TOOLS,
    TYPOLOGIES,
    ToolError,
)

LISTS = ("cache", "lists")  # <workspace>/cache/lists: status, years, providers, landscapes, models
PROVIDERS = "providers"  # <workspace>/providers: the user's provider entries, local point clouds among them
LOCAL_PREFIX = "local-"  # the provider id of a local folder: local-<name>
LANDSCAPES_FOLDER = "landscapes"  # <workspace>/landscapes: the built landscapes, their status layer and the registry
REGISTRY_FILE = "landscapes.yaml"  # <workspace>/landscapes.yaml: the landscapes of the workspace
STATUS_FILE = "landscapes.gpkg"  # <workspace>/landscapes/landscapes.gpkg (layer landscapes)
MODELS_FOLDER = "models"
MODEL_SUFFIX = ".sfemodel"
SECRET_ENV = "SFE_SECRET"  # the password of `config accounts set`, in the child's environment only
ACCOUNTS_RUN = "accounts_run"  # the run folder of 0.2, in the profile folder of toolbox.json: never the workspace
SHEET_MISSED = "the map sheet was not drawn; the maps are written. Run 3.5 Draw Map Sheet on {raster} to draw it."
LANDSCAPES_MISSED = ("the landscape list was not refreshed; the settings are saved. Check {registry}, or run 1.4 "
                     "Build LiDAR Landscapes, which writes the list again.")


def model_folder(output: str) -> str:
    """The model folder of 2.1's output: ``.sfemodel`` added to a name without an extension.

    ArcGIS Pro drops the extension of a folder output that does not exist yet ("hgb.sfemodel" becomes "hgb"),
    so the tool puts it back; a name with another extension is left for the check to refuse.
    """
    if output and not os.path.splitext(os.path.basename(os.path.normpath(output)))[1]:
        return output + MODEL_SUFFIX
    return output


def run_folder(output: str) -> str:
    """The run folder of a file output: ``<output stem>_run`` beside it."""
    return os.path.splitext(output)[0] + "_run"


def lists_folder(workspace: str) -> str:
    """``<workspace>/cache/lists``: the list caches of the dialogs."""
    return os.path.join(workspace, *LISTS)


def tool_run_folder(key: str, values: Mapping[str, object]) -> str:
    """The run folder of a tool: beside its file output, or ``_run`` inside its folder output."""
    if key == "0.1":
        return os.path.join(lists_folder(str(values["workspace"])), "_run")
    if key == "0.2":  # beside toolbox.json and the accounts: nothing in the workspace or the project
        return os.path.join(str(values["app_folder"]), ACCOUNTS_RUN)
    if key == "1.3":  # beside the entry it writes, <workspace>/providers/local-<name>.yaml
        return os.path.join(str(values["workspace"]), PROVIDERS, f"{LOCAL_PREFIX}{values['name']}_run")
    if key == "1.4":  # its output is the folder of the landscapes: <workspace>/landscapes/_run
        return os.path.join(str(values["workspace"]), LANDSCAPES_FOLDER, "_run")
    if key in ("2.1", "2.2"):  # its output, or its input, is a model folder: <folder>/_run
        return os.path.join(model_folder(str(values["output"])) if key == "2.1" else str(values["model"]), "_run")
    return run_folder(str(values["output"]))


def _number(value: object, name: str) -> str:
    """A number as the command line reads it, whatever the locale: ``repr`` of a float, an int as is."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError(f"{name} must be a number, not {value!r}")
    return repr(float(value)) if isinstance(value, float) else str(int(value))


def _option(flag: str, value: object) -> str:
    """``--flag=value``: one argument, so that a value starting with a minus is never read as an option."""
    return f"--{flag}={value}"


# the options that go with --forest when they are given: (flag, name in the values)
FOREST_OPTIONS = (("forest-layer", "forest_layer"), ("forest-field", "forest_field"), ("forest-table", "table"))


def _forest_options(values: Mapping[str, object],
                    parts: tuple[tuple[str, str], ...] = FOREST_OPTIONS) -> list[str]:
    """``--forest`` and those of its ``parts`` that are given: its layer, its field, the mapping table."""
    return [_option("forest", values["forest"]),
            *(_option(flag, values[name]) for flag, name in parts if values.get(name))]


# the context inputs of the dialog of 2.1 as the package names them (sfe map train --inputs)
INPUT_BLOCKS = {"study (all five)": "study", "neighbourhood": "ctx", "forest type": "type", "fire history": "fire",
                "terrain": "terrain", "yearly embeddings": "years"}


def _context_options(values: Mapping[str, object], *, inputs: bool) -> list[str]:
    """``--inputs`` (2.1), ``--burned``, ``--burned-field`` and ``--dem`` of those given."""
    found = []
    if inputs:
        names = landscape_names(values.get("inputs"))
        unknown = [str(n) for n in names if str(n) not in INPUT_BLOCKS]
        if unknown:
            raise ToolError(f"Unknown context input {unknown[0]}; choose from {', '.join(INPUT_BLOCKS)}.")
        if names:
            found.append(_option("inputs", ",".join(INPUT_BLOCKS[str(n)] for n in names)))
    found += [_option(flag, values[name]) for flag, name in (("burned", "burned"), ("burned-field", "burned_field"),
                                                             ("dem", "dem")) if values.get(name)]
    return found


def model_blocks(model: object) -> list[str]:
    """The context blocks a model folder records (its ``model.json``); none for a model file or an unreadable one."""
    path = os.path.join(str(model), "model.json")
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        return list(((record.get("inputs") or {}).get("context") or {}).get("blocks") or [])
    except (OSError, ValueError, AttributeError):
        return []


def _crs_option(epsg: object, what: str) -> list[str]:
    """``--crs=EPSG:<code>`` of a coordinate system that is set; nothing for one the package chooses."""
    return [_option("crs", f"EPSG:{_number(epsg, what)}")] if epsg else []


def _with_force(argv: list[str], values: Mapping[str, object]) -> list[str]:
    """``argv`` and ``--force`` when ``force`` (the overwrite setting) is on: start again rather than resume."""
    return [*argv, "--force"] if values.get("force") else argv


def _workspace_options(workspace: str) -> list[str]:
    """``--registry`` and ``--data-root`` of the workspace: its ``landscapes.yaml`` and ``landscapes/``."""
    return [_option("registry", os.path.join(workspace, REGISTRY_FILE)),
            _option("data-root", os.path.join(workspace, LANDSCAPES_FOLDER))]


def _keep_clouds_flag(values: Mapping[str, object]) -> str:
    """``--keep-point-clouds`` or ``--no-keep-point-clouds``, as ``keep_point_clouds`` says (0.1 and 1.4)."""
    return "--keep-point-clouds" if values.get("keep_point_clouds") else "--no-keep-point-clouds"


def without_schema(name: str) -> str:
    """A GeoPackage layer's name without the ``main.`` Pro puts before it: ``main.lousa`` -> ``lousa``.

    Pro names a layer added from a GeoPackage ``main.<layer>``; taken as given, the prefix went into default
    outputs (``main.lousa_plan.gpkg``), landscape names (``main_lousa_01``), layer names and sheet titles
    (toolbox trial).
    """
    return name.split(".", 1)[1] if name.lower().startswith("main.") and len(name) > 5 else name


def split_catalog_path(path: str) -> tuple[str, str | None]:
    """A feature class path as a file and a layer: ``x.gpkg\\main.roads`` -> ``(x.gpkg, roads)``.

    A file geodatabase gives its folder and the feature class (also inside a
    feature dataset); a shapefile or another single-layer file gives itself
    and None.
    """
    normal = path.replace("/", "\\")
    lower = normal.lower()
    for suffix in (".gpkg", ".gdb", ".sqlite"):
        marker = lower.find(suffix + "\\")
        if marker >= 0:
            end = marker + len(suffix)
            layer = normal[end + 1:].split("\\")[-1]
            return normal[:end], without_schema(layer)
    return normal, None


def class_list(text: object) -> list[int] | None:
    """Classes written as integers separated by commas, or None when the text is not that.

    A copy of the rule of ``data providers add-local`` (``cli/provider_commands._class_numbers``), tested equal.
    """
    try:
        classes = [int(part) for part in str(text or "").split(",") if part.strip()]
    except ValueError:
        return None
    return classes if all(0 <= value <= 255 for value in classes) else None


def landscape_names(value: object) -> list[str]:
    """The names of a multivalue parameter (``A;B`` as Pro gives it, quotes removed) or of a list."""
    parts = value if isinstance(value, (list, tuple)) else str(value or "").split(";")
    names = [str(part).strip().strip("'\"") for part in parts]
    return [name for name in names if name]


def calls(key: str, values: Mapping[str, object]) -> list[list[str]]:
    """The argument lists of the package commands a tool runs, in order (without the interpreter).

    For 0.1, ``values`` holds ``workspace``, ``threads``, ``device``,
    ``disk_reserve``, ``keep_point_clouds`` and ``test_connections``: it saves
    the settings, checks the machine and writes the list caches. For 3.3,
    ``values`` holds ``aoi`` (the exported study area), ``year``, ``model``,
    ``forest`` and ``forest_layer`` (the forest file and its layer, or None),
    ``forest_field`` and ``table`` (None for the package's default),
    ``output``, ``cover_cut``, ``height_cut``, ``grid_epsg`` (None: auto) and
    ``force`` (the overwrite setting: start again rather than resume),
    ``sheet`` (draw the map sheet too) and ``title`` (its title). For 3.1:
    ``aoi``, ``year``, ``model``, ``output``, ``grid_epsg`` and ``force``. For
    3.4: ``structure`` (the structure raster) and the values of 3.3 from
    ``forest`` on, without ``grid_epsg``. For 3.2:
    ``forest``, ``forest_layer``, ``forest_field``, ``aoi`` (the exported study
    area, or None) and ``output``. For 3.5: ``raster``, ``title`` (None: the
    package's default) and ``output`` (None: ``<raster stem>_sheet.pdf``). For
    3.6: ``workspace`` (its ``landscapes.yaml`` and ``landscapes/``),
    ``landscape``, ``model`` (the update model), ``year``, ``output``,
    ``extrapolation`` (the tick, which must be True) and ``force``.
    """
    build = CALLS.get(key)
    if build is None:
        raise ToolError(f"no tool {key}; the tools are {', '.join(TOOLS)}")
    return build(values)


def _structure_calls(values: Mapping[str, object]) -> list[list[str]]:
    """3.1: ``map predict`` of the exported study area into the output."""
    output = str(values["output"])
    return [_predict_call(values, output, run_folder(output))]


def _hazard_calls(key: str, values: Mapping[str, object]) -> list[list[str]]:
    """3.3: ``map predict`` into ``<stem>_structure.tif``, then ``map hazard`` of it; 3.4: ``map hazard`` of the
    structure raster given. Each with its sheet when ``sheet`` is set."""
    output = str(values["output"])
    run = run_folder(output)
    structure = str(values["structure"]) if key == "3.4" else os.path.splitext(output)[0] + "_structure.tif"
    found = [_predict_call(values, structure, run)] if key == "3.3" else []
    found.append(_hazard_call(values, structure, output, run))
    if values.get("sheet"):
        found.append(_sheet_call(output, run, values.get("title")))
    return found


def _sheet_calls(values: Mapping[str, object]) -> list[list[str]]:
    """3.5: ``figures map-sheet`` of a product raster into the output, by default ``<raster stem>_sheet.pdf``."""
    output = str(values.get("output") or default_sheet(str(values["raster"])))
    return [_sheet_call(str(values["raster"]), run_folder(output), values.get("title"), output)]


def _predict_call(values: Mapping[str, object], output: str, run: str) -> list[str]:
    """3.1 and 3.3: ``map predict`` of the exported study area into ``output``, its JSON result in ``run``."""
    predict = ["map", "predict", _option("aoi", values["aoi"]), _option("year", _number(values["year"], "Year")),
               _option("model-file", values["model"]), _option("output", output)]
    if values.get("forest") and "type" in model_blocks(values["model"]):  # the forest layer of the model's inputs
        predict += _forest_options(values)
    predict += [*_context_options(values, inputs=False), *_crs_option(values.get("grid_epsg"), "Grid coordinate system"),
                _option("json-out", os.path.join(run, "predict.json"))]
    return _with_force(predict, values)


def _hazard_call(values: Mapping[str, object], structure: str, output: str, run: str) -> list[str]:
    """3.3 and 3.4: ``map hazard`` of a structure raster with the forest layer, its field and table, the cuts."""
    hazard = ["map", "hazard", _option("structure", structure), *_forest_options(values),
              _option("cover-cut", _number(values["cover_cut"], "Cover threshold")),
              _option("height-cut", _number(values["height_cut"], "Height threshold")),
              _option("output", output), _option("json-out", os.path.join(run, "hazard.json"))]
    return _with_force(hazard, values)


def _model_calls(key: str, values: Mapping[str, object]) -> list[list[str]]:
    """2.1: ``map train`` into the model folder; 2.2: ``map test`` of a model folder; then the model list.

    ``values`` holds ``workspace`` (its ``landscapes.yaml`` and
    ``landscapes/``), ``force`` and the forest inputs (``forest``,
    ``forest_layer``, ``forest_field``, ``table``, or None); 2.1 also
    ``landscapes``, ``family``, ``settings``, ``typology``,
    ``typology_file``, ``test`` and ``output``; 2.2 ``model``.
    """
    workspace = str(values["workspace"])
    folder = model_folder(str(values["output"])) if key == "2.1" else str(values["model"])
    run = tool_run_folder(key, values)
    common = _workspace_options(workspace)
    forest = _forest_options(values) if values.get("forest") else []
    if key == "2.2":
        command = ["map", "test", _option("model-file", folder), *common, *forest,
                   *_context_options(values, inputs=False), _option("json-out", os.path.join(run, "test.json"))]
    else:
        names = landscape_names(values.get("landscapes"))
        if not names:
            raise ToolError("Choose at least one built landscape.")
        typology = str(values.get("typology") or "own")
        if typology not in TYPOLOGIES:
            raise ToolError(f"The typology must be one of {', '.join(TYPOLOGIES)}, not {typology}.")
        if typology == "file":
            if not values.get("typology_file"):
                raise ToolError("Give the typology file, or choose own or project.")
            typology = str(values["typology_file"])
        command = ["map", "train", *common, _option("train-on", ",".join(names)),
                   _option("model", values.get("family") or FAMILY_AUTO)]
        if str(values.get("settings") or "").strip():
            command.append(_option("params", str(values["settings"]).strip()))
        command += [_option("typology", typology),
                    _option("test", "none" if values.get("test") is False else "unseen"),
                    *forest, *_context_options(values, inputs=True), _option("output", folder),
                    _option("json-out", os.path.join(run, "train.json"))]
    return [_with_force(command, values), _models_call(workspace)]


def byproducts(key: str, values: Mapping[str, object]) -> list[str]:
    """The texts of the last calls of a tool that draw from its outputs, for ``sfe_runner.run_calls``.

    3.3 and 3.4 with their sheet: the sheet. Its failure or cancel leaves the maps,
    which are the tool's outputs, a finished run: the tool ends with a
    warning that points to 3.5 rather than failing, so that an existing
    output still means finished maps and nothing has to be resumed. 0.1 with
    a workspace registry: the landscape list, so that a registry that cannot
    be read never stops the settings from being saved.
    """
    if key in ("3.3", "3.4") and values.get("sheet"):
        return [SHEET_MISSED.format(raster=values["output"])]
    registry = os.path.join(str(values.get("workspace") or ""), REGISTRY_FILE)
    if key == "0.1" and values.get("workspace") and os.path.isfile(registry):
        return [LANDSCAPES_MISSED.format(registry=registry)]
    return []


def _update_calls(values: Mapping[str, object]) -> list[list[str]]:
    """3.6: ``map update`` of a built landscape of the workspace into ``output``, its JSON result in the run folder."""
    if values.get("extrapolation") is not True:
        raise ToolError(EXTRAPOLATION_REQUIRED)
    name = str(values.get("landscape") or "").strip()
    if not name or name.startswith("-"):  # a positional NAME cannot take the --flag=value form of the options
        raise ToolError("Choose a built landscape.")
    workspace = str(values["workspace"])
    output = str(values["output"])
    argv = ["map", "update", name, _option("year", _number(values["year"], "Year")),
            _option("model-file", values["model"]), _option("output", output), *_workspace_options(workspace),
            _option("json-out", os.path.join(run_folder(output), "update.json"))]
    return [_with_force(argv, values)]


def _table_calls(values: Mapping[str, object]) -> list[list[str]]:
    """3.2: ``map forest-table`` on the forest layer (and its layer), its field, the study area if any."""
    if not values.get("forest_field"):
        raise ToolError("Choose the field whose values the table maps.")
    output = str(values["output"])
    # the forest file, its layer and the field whose values the table maps; 3.2 takes no mapping table
    argv = ["map", "forest-table", *_forest_options(values, FOREST_OPTIONS[:2])]
    if values.get("aoi"):
        argv.append(_option("aoi", values["aoi"]))
    run = run_folder(output)
    return [[*argv, _option("output", output), _option("json-out", os.path.join(run, "forest_table.json"))]]


def _sheet_call(raster: str, run: str, title: object = None, output: str | None = None) -> list[str]:
    """``figures map-sheet`` of a product raster: the sheet as ``output`` (``<stem>_sheet.pdf``), a PNG beside it."""
    argv = ["figures", "map-sheet", _option("map", raster)]
    if title:
        argv.append(_option("title", title))
    sheet = output or default_sheet(raster)
    return [*argv, _option("output", sheet), _option("json-out", os.path.join(run, "sheet.json"))]


def _settings_calls(values: Mapping[str, object]) -> list[list[str]]:
    """0.1: ``config set``, ``config check`` and the list commands, each with its JSON result."""
    workspace = str(values["workspace"])
    lists = lists_folder(workspace)
    device = str(values.get("device") or "auto")
    if device not in DEVICES:
        raise ToolError(f"The device must be one of {', '.join(DEVICES)}, not {device}.")
    settings = ["config", "set", _option("workspace", workspace),
                _option("threads", _number(values["threads"], "Threads per process")), _option("device", device),
                _option("disk-reserve-gb", _number(values["disk_reserve"], "Disk reserve")),
                _keep_clouds_flag(values),
                _option("json-out", os.path.join(tool_run_folder("0.1", values), "settings.json"))]
    check = ["config", "check", *(["--online"] if values.get("test_connections") else []),
             _option("toolbox-contract", CONTRACT), _option("json-out", os.path.join(lists, "status.json"))]
    years = ["data", "years", _option("json-out", os.path.join(lists, "years.json"))]
    # the landscape list of the model tools, once 1.4 has made the workspace registry (a by-product, `byproducts`)
    listed = [_landscapes_call(workspace)] if os.path.isfile(os.path.join(workspace, REGISTRY_FILE)) else []
    return [settings, check, years, _providers_call(workspace), _models_call(workspace), *listed]


def _landscapes_call(workspace: str) -> list[str]:
    """``data landscapes`` of the workspace registry into the list cache ``landscapes.json`` (0.1 and 1.4)."""
    return ["data", "landscapes", *_workspace_options(workspace),
            _option("json-out", os.path.join(lists_folder(workspace), "landscapes.json"))]


def _models_call(workspace: str) -> list[str]:
    """``map models`` of the workspace's models into the list cache ``models.json`` (0.1, 2.1 and 2.2)."""
    return ["map", "models", _option("folder", os.path.join(workspace, MODELS_FOLDER)),
            _option("json-out", os.path.join(lists_folder(workspace), "models.json"))]


def _providers_call(workspace: str) -> list[str]:
    """``data providers list`` into the list cache ``providers.json``."""
    return ["data", "providers", "list", _option("json-out", os.path.join(lists_folder(workspace), "providers.json"))]


def _accounts_calls(values: Mapping[str, object]) -> list[list[str]]:
    """0.2: ``config accounts list``, ``set`` then ``test``, ``test`` or ``remove``; no password in any of them.

    ``values`` holds ``action``, ``provider``, ``user`` and ``app_folder`` (the
    folder of toolbox.json, where the run folder goes). The password reaches
    ``set`` in its environment only (`secret_calls`).
    """
    action = str(values.get("action") or SHOW_STATE)
    run = tool_run_folder("0.2", values)
    if action == SHOW_STATE:
        return [["config", "accounts", "list", _option("json-out", os.path.join(run, "accounts.json"))]]
    if action not in ACCOUNT_ACTIONS:
        raise ToolError(f"The action must be one of {', '.join(ACCOUNT_ACTIONS)}, not {action}.")
    provider = str(values.get("provider") or "")
    if not provider or provider.startswith("-"):
        raise ToolError("Choose the provider.")
    test = ["config", "accounts", "test", provider, _option("json-out", os.path.join(run, "test.json"))]
    if action == TEST:
        return [test]
    if action == REMOVE:
        return [["config", "accounts", "remove", provider, _option("json-out", os.path.join(run, "remove.json"))]]
    user = str(values.get("user") or "").strip()
    if not user:
        raise ToolError("Give the user name of the account.")
    return [["config", "accounts", "set", provider, _option("user", user),
             _option("json-out", os.path.join(run, "set.json"))], test]


def secret_calls(key: str, values: Mapping[str, object]) -> tuple[int, ...]:
    """The calls of a tool that read the password from ``SFE_SECRET``: the first (``set``) of the action Save
    and test of 0.2."""
    return (0,) if key == "0.2" and values.get("action") == SAVE_AND_TEST else ()


def _plan_calls(values: Mapping[str, object]) -> list[list[str]]:
    """1.1: ``data plan`` of the exported study area."""
    output = str(values["output"])
    years = values.get("years") or ()
    if not isinstance(years, (list, tuple)):
        years = (years,)
    plan = ["data", "plan", _option("aoi", values["aoi"])]
    if years:
        plan.append(_option("years", ",".join(_number(year, "Years") for year in years)))
    plan += [*_crs_option(values.get("grid_epsg"), "Grid coordinate system"), _option("output", output), _option("json-out", os.path.join(run_folder(output), "plan.json"))]
    return [plan]


def _propose_calls(values: Mapping[str, object]) -> list[list[str]]:
    """1.2: ``data propose`` of the exported study area (and forest layer, when one is given).

    ``prefix`` is the name of the user's study area layer, which names the landscapes. With a ``workspace`` the
    squares keep away from its landscapes, which 1.4 would refuse or flag.
    """
    output = str(values["output"])
    propose = ["data", "propose", _option("aoi", values["aoi"]), _option("n", _number(values["n"], "Number")),
               _option("size-km", _number(values["size_km"], "Landscape side")),
               _option("seed", _number(values["seed"], "Seed"))]
    if values.get("prefix"):  # the layer's own name, as the user wrote it (the export holds it as a table name)
        propose.append(_option("prefix", values["prefix"]))
    if values.get("forest"):
        if not values.get("forest_field") or not values.get("table"):
            raise ToolError(FOREST_TOGETHER)
        propose += [*_forest_options(values),
                    _option("min-forest", _number(float(values.get("min_forest") or 0.0), "Minimum forest share"))]
    if values.get("workspace"):
        propose += _workspace_options(str(values["workspace"]))
    propose += [_option("output", output), _option("json-out", os.path.join(run_folder(output), "propose.json"))]
    return [propose]


def _build_calls(values: Mapping[str, object]) -> list[list[str]]:
    """1.4: ``data add --aoi`` into the workspace registry, ``data build`` of what it names, the landscape list.

    ``values`` holds ``workspace``, ``aoi`` (the exported landscapes), ``name_field``, ``provider``, ``survey``,
    ``keep_point_clouds``, ``allow_above_budget`` and ``force``.
    """
    workspace = str(values["workspace"])
    run = tool_run_folder("1.4", values)
    registry = os.path.join(workspace, REGISTRY_FILE)
    added = os.path.join(run, "add.json")
    add = ["data", "add", _option("aoi", values["aoi"])]
    if values.get("name_field"):
        add.append(_option("name-field", values["name_field"]))
    add += [_option("provider", str(values.get("provider") or AUTO)), _option("survey", str(values.get("survey")
                                                                                          or LATEST)),
            _option("registry", registry), _option("json-out", added)]
    build = ["data", "build", *_workspace_options(workspace), _option("names-from", added),
             _option("max-download-gb", _number(MAX_DOWNLOAD_GB, "Budget")), _keep_clouds_flag(values),
             _option("cell-sizes", "40")]  # the maps are of 40 m cells: no 20 and 10 m tables
    if values.get("allow_above_budget"):
        build.append("--allow-above-budget")
    build = [*_with_force(build, values), _option("json-out", os.path.join(run, "build.json"))]
    return [add, build, _landscapes_call(workspace)]


def _local_calls(values: Mapping[str, object]) -> list[list[str]]:
    """1.3: ``data providers add-local``, then the provider list cache again, so the dialogs see the new entry."""
    workspace = str(values["workspace"])
    classes = {}
    for param in ("ground", "exclude"):
        found = class_list(values.get(param))
        if found is None:
            raise ToolError(f"The {param} classes must be integers separated by commas, not {values.get(param)!r}.")
        classes[param] = ",".join(str(c) for c in found)
    name = str(values["name"])
    if not NAME_PATTERN.match(name):  # a positional NAME cannot take the --flag=value form of the options
        raise ToolError(NAME_RULE)
    add = ["data", "providers", "add-local", name, _option("folder", values["folder"])]
    if values.get("recursive"):
        add.append("--recursive")
    add += _crs_option(values.get("crs_epsg"), "Coordinate system")
    if values.get("year") is not None:
        add.append(_option("year", _number(values["year"], "Year")))
    add += [_option("ground", classes["ground"]), _option("exclude", classes["exclude"]),
            _option("json-out", os.path.join(tool_run_folder("1.3", values), "add-local.json"))]
    return [_with_force(add, values), _providers_call(workspace)]


# the command lines of each tool, in the order of TOOLS (a test holds them to the same keys)
CALLS: dict[str, Callable[[Mapping[str, object]], list[list[str]]]] = {
    "0.1": _settings_calls,
    "0.2": _accounts_calls,
    "1.1": _plan_calls,
    "1.2": _propose_calls,
    "1.3": _local_calls,
    "1.4": _build_calls,
    "2.1": partial(_model_calls, "2.1"),
    "2.2": partial(_model_calls, "2.2"),
    "3.1": _structure_calls,
    "3.2": _table_calls,
    "3.3": partial(_hazard_calls, "3.3"),
    "3.4": partial(_hazard_calls, "3.4"),
    "3.5": _sheet_calls,
    "3.6": _update_calls,
}
