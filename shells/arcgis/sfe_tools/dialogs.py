"""What a dialog opens with and fills in: defaults, value lists, enabled parameters, derived values and messages.

The dialogs start no process and make no request: their lists come from the
caches that tool 0.1 writes in ``<workspace>/cache/lists`` (`list_cache`),
and the values they fill come from the other parameters and, for a raster,
its sidecar.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence

from .command_lines import MODEL_SUFFIX, MODELS_FOLDER, lists_folder
from .products import default_sheet, sheet_title
from .registry import (
    AUTO,
    EARLIER_FAMILIES,
    FAMILY_AUTO,
    LATEST,
    SAVE_AND_TEST,
    SHOW_STATE,
    TOOLS,
    ToolError,
)

NAME_CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789-"
NAME_LENGTH = (3, 40)
LIST_MAX_AGE_DAYS = 7  # a list cache older than this is named in the dialog
DEFAULT_VENV = os.path.join("structure-from-embeddings", "venv", "Scripts", "python.exe")  # under LOCALAPPDATA
MAPPINGS = "mappings"  # <workspace>/mappings: the default folder of the tables of 3.2
MAPS = "maps"  # <workspace>/maps: the default folder of the maps of 3.1, 3.3, 3.4 and 3.6
# <workspace>/proposals: the squares of 1.2, inputs to edit, kept out of the store of built landscapes
PROPOSALS = "proposals"


def file_name(text: str) -> str:
    """A name for a default file: a character that is not a letter, a digit, '-', '_' or '.' becomes '_'."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def next_free(path: str, taken: Callable[[str], bool] = os.path.exists) -> str:
    """``path``, or the first of ``<stem>_2<ext>``, ``<stem>_3<ext>``, ... that is not ``taken``: a default output
    never names one a run has written, so a dialog does not open on an error."""
    if not taken(path):
        return path
    stem, extension = os.path.splitext(path)
    number = 2
    while taken(f"{stem}_{number}{extension}"):
        number += 1
    return f"{stem}_{number}{extension}"


def holds_model(path: str) -> bool:
    """Whether a model output is taken: a file, or a folder with its model.json (a folder that holds only the
    ``_run`` of a training that stopped is a run to resume, not a model)."""
    return os.path.isfile(path) or os.path.isfile(os.path.join(path, "model.json"))


def default_proposal(workspace: str, layer: str) -> str:
    """The default output of 1.2: ``<workspace>/proposals/<layer>_proposed.gpkg``, or the next free name."""
    return next_free(os.path.join(workspace, PROPOSALS, f"{file_name(layer)}_proposed.gpkg"))


def default_map(workspace: str, name: str) -> str:
    """The default output of a map tool: ``<workspace>/maps/<name>.tif``, or the next free name."""
    return next_free(os.path.join(workspace, MAPS, f"{file_name(name)}.tif"))


def local_name(folder: str) -> str:
    """A provider name from a folder name: lower case, other characters as hyphens, 3 to 40 characters."""
    base = os.path.basename(os.path.normpath(folder)).lower() if folder else ""
    name = "".join(c if c in NAME_CHARACTERS else "-" for c in base)
    name = "-".join(part for part in name.split("-") if part)[: NAME_LENGTH[1]].strip("-")
    return name if len(name) >= NAME_LENGTH[0] else (name + "-clouds" if name else "")


def default_plan(workspace: str, layer: str) -> str:
    """The default output of 1.1: ``<workspace>/plans/<layer>_plan.gpkg``, or the next free name."""
    return next_free(os.path.join(workspace, "plans", f"{file_name(layer)}_plan.gpkg"))


def default_table(workspace: str | None, layer: str, field: str) -> str:
    """3.2: ``<workspace>/mappings/<layer>_<field>.csv``; ToolError without a workspace."""
    if not workspace:
        raise ToolError("Choose an output table: no workspace is saved (run 0.1 Check Settings).")
    return os.path.join(workspace, MAPPINGS, f"{file_name(f'{layer}_{field}')}.csv")


def derived_values(key: str, values: Mapping[str, object], layers: Mapping[str, str],
                   workspace: str | None) -> dict[str, object]:
    """The values a dialog fills from others where the user has set none: 1.1 and 1.2 their output, 1.3 its
    name, 1.4 its name field, 3.2 its table, 3.5 its sheet and title, and the maps of 3.1, 3.3, 3.4 and 3.6
    their raster in ``<workspace>/maps`` (``default_map``).

    ``layers`` holds the name of each feature layer that is set. Reads the
    sidecar of a raster only; starts no process and makes no request.
    """
    found: dict[str, object] = {}
    if key == "1.1" and workspace and layers.get("study_area"):
        found["output"] = default_plan(workspace, layers["study_area"])
    if key == "1.2" and workspace and layers.get("study_area"):
        found["output"] = default_proposal(workspace, layers["study_area"])
    if key == "1.4" and layers.get("landscapes"):
        found["name_field"] = "name"  # the field 1.2 writes; Pro refuses it when the layer has no such field
    if key == "1.3" and values.get("folder"):
        name = local_name(str(values["folder"]))
        if name:
            found["name"] = name
    if key == "3.2" and workspace and layers.get("forest") and values.get("forest_field"):
        found["output"] = default_table(workspace, layers["forest"], str(values["forest_field"]))
    if workspace:
        found.update(_map_outputs(key, values, layers, workspace))
    if key == "3.5" and values.get("raster"):
        raster = str(values["raster"])
        found["output"] = next_free(default_sheet(raster))  # 3.3 and 3.4 drew <raster>_sheet.pdf already
        title = sheet_title(raster)
        if title:
            found["title"] = title
    return found


def _map_outputs(key: str, values: Mapping[str, object], layers: Mapping[str, str],
                 workspace: str) -> dict[str, object]:
    """3.1 ``<layer>_<year>_structure``, 3.3 ``<layer>_<year>_hazard``, 3.4 ``<structure>_hazard`` (its
    ``_structure`` left out) and 3.6 ``<landscape>_<year>``, each in ``<workspace>/maps``."""
    year, area = values.get("year"), layers.get("study_area")
    if key in ("3.1", "3.3") and area and year:
        return {"output": default_map(workspace, f"{area}_{year}_{'structure' if key == '3.1' else 'hazard'}")}
    if key == "3.4" and values.get("structure"):
        stem = os.path.splitext(os.path.basename(str(values["structure"])))[0]
        return {"output": default_map(workspace, f"{stem.removesuffix('_structure')}_hazard")}
    if key == "3.6" and values.get("landscape") and year:
        return {"output": default_map(workspace, f"{values['landscape']}_{year}")}
    return {}


def list_cache(workspace: str | None, name: str, now: float | None = None) -> tuple[list[object], float] | None:
    """The items of ``<workspace>/cache/lists/<name>.json`` and their age in days; None when there is none."""
    if not workspace:
        return None
    path = os.path.join(lists_folder(workspace), f"{name}.json")
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
        age = ((time.time() if now is None else now) - os.path.getmtime(path)) / 86400.0
    except (OSError, ValueError):
        return None
    items = loaded.get("items") if isinstance(loaded, dict) else None
    return (list(items), age) if isinstance(items, list) else None


def dialog_values(key: str, saved: Mapping[str, object], environ: Mapping[str, str] | None = None
                  ) -> tuple[dict[str, object], dict[str, tuple[object, ...]]]:
    """The defaults and value lists a dialog opens with, from the saved settings and the list caches.

    0.1: the saved Python, else the environment ``install.ps1`` makes by
    default when it exists, and the saved workspace, threads and device.
    0.2: the providers of the provider list, the first that needs an account
    by default. 1.1 and 3.3: the years of the year list; 3.3 also the newest
    model of the model list, as 3.1. 2.1 and 2.2: ``_model_dialog``. 3.6: the
    built landscapes of the landscape list and the years. Reads files only.
    """
    env = os.environ if environ is None else environ
    defaults: dict[str, object] = {}
    lists: dict[str, tuple[object, ...]] = {}
    workspace = str(saved.get("workspace") or "") or None
    if key == "0.1":
        python = str(saved.get("python") or "")
        if not python and env.get("LOCALAPPDATA"):
            candidate = os.path.join(env["LOCALAPPDATA"], DEFAULT_VENV)
            python = candidate if os.path.isfile(candidate) else ""
        for name, value in (("python", python), ("workspace", workspace), ("threads", saved.get("threads")),
                            ("device", saved.get("device"))):
            if value:
                defaults[name] = value
    if key == "0.2":
        providers = _cached_providers(workspace)
        if providers:
            lists["provider"] = tuple(item["id"] for item in providers)
            needing = [item["id"] for item in providers if item.get("access") == "account"]
            defaults["provider"] = needing[0] if needing else providers[0]["id"]
    if key == "1.4":
        providers = _cached_providers(workspace)
        if providers:
            lists["provider"] = (AUTO, *(str(item["id"]) for item in providers))
            lists["survey"] = _survey_list(providers, AUTO)
        if isinstance(saved.get("keep_point_clouds"), bool):
            defaults["keep_point_clouds"] = saved["keep_point_clouds"]
    years = list_cache(workspace, "years")
    if key in ("1.1", "3.1", "3.3", "3.6") and years is not None and years[0]:
        name = "years" if key == "1.1" else "year"
        lists[name] = tuple(years[0])
        defaults[name] = years[0][-1]
    if key in ("2.1", "2.2"):
        _model_dialog(key, workspace, defaults, lists)
    if key in ("3.1", "3.3"):
        newest = next((str(item["path"]) for item in _cached_models(workspace) if item.get("kind") == "model"), None)
        if newest:
            defaults["model"] = newest
    if key == "3.6":
        built = built_landscapes(workspace)
        if built:
            lists["landscape"] = tuple(built)
    return defaults, lists


def _model_dialog(key: str, workspace: str | None, defaults: dict[str, object],
                  lists: dict[str, tuple[object, ...]]) -> None:
    """2.1: the built landscapes (all by default), the families and the output; 2.2: the newest model.

    2.2's model is a folder parameter, which takes no value list in Pro: the newest model is its default, and
    the others are a Browse away.
    """
    items = _cached_models(workspace)
    if key == "2.2":
        paths = tuple(str(item["path"]) for item in items if item.get("kind") == "model")
        if paths:
            defaults["model"] = paths[0]
        return
    landscapes = list_cache(workspace, "landscapes")
    built = tuple(str(item["name"]) for item in (landscapes[0] if landscapes else [])
                  if isinstance(item, dict) and item.get("built") and not item.get("test_only"))
    if built:  # one value per landscape: a multivalue parameter given "a;b" holds one value named "a;b"
        lists["landscapes"], defaults["landscapes"] = built, built
    families = [item for item in items if item.get("kind") == "family"]
    if families:  # each a distinct choice: the aliases and the former kinds stay on the command line
        lists["family"] = (FAMILY_AUTO, *(str(item["id"]) for item in families
                                          if not item.get("alias_of") and item["id"] not in EARLIER_FAMILIES))
    picked = next((str(item["id"]) for item in families if item.get("auto")), FAMILY_AUTO)
    if workspace:  # the next free name: a second training on one day does not open on an error
        defaults["output"] = next_free(os.path.join(workspace, MODELS_FOLDER,
                                                    f"{picked}_{time.strftime('%Y%m%d')}{MODEL_SUFFIX}"), holds_model)


def _survey_list(providers: Sequence[Mapping[str, object]], provider: str) -> tuple[str, ...]:
    """``latest`` and the surveys of the chosen provider, or of every provider for ``auto``, in order."""
    chosen = [item for item in providers if provider == AUTO or item["id"] == provider]
    return (LATEST, *sorted({str(s["id"]) for item in chosen for s in _surveys(item)}))


def value_lists(key: str, values: Mapping[str, object], workspace: str | None) -> dict[str, tuple[str, ...]]:
    """The value lists that follow another parameter as the user changes it: 1.4's surveys are those of the
    chosen provider (every provider's for ``auto``), so that every survey offered is one the check accepts."""
    providers = _cached_providers(workspace) if key == "1.4" else []
    if not providers:
        return {}
    return {"survey": _survey_list(providers, str(values.get("provider") or AUTO))}


def _cached_models(workspace: str | None) -> list[dict[str, object]]:
    """The items of the model list cache (``map models``): families and model folders."""
    found = list_cache(workspace, "models")
    return [item for item in found[0] if isinstance(item, dict)] if found is not None else []


def built_landscapes(workspace: str | None) -> dict[str, object]:
    """The built landscapes of the landscape list cache (``data landscapes``), with their LiDAR year, in order."""
    found = list_cache(workspace, "landscapes")
    return {str(item["name"]): item.get("year") for item in (found[0] if found else [])
            if isinstance(item, dict) and item.get("name") and item.get("built")}


def _cached_providers(workspace: str | None) -> list[dict[str, object]]:
    """The items of the provider list cache that have an id."""
    found = list_cache(workspace, "providers")
    return [item for item in found[0] if isinstance(item, dict) and item.get("id")] if found is not None else []


def _surveys(item: Mapping[str, object]) -> list[Mapping[str, object]]:
    found = item.get("surveys")
    return [s for s in found if isinstance(s, Mapping) and s.get("id") is not None] if isinstance(found, list) else []


def dialog_facts(key: str, workspace: str | None) -> dict[str, object]:
    """What a dialog's checks read from the list caches: for 1.3, 1.4 and 0.2 the provider ids. Reads files only.

    0.2 also gets the ids of the providers that need an account (``accounts``), 1.4 the survey ids of each
    provider (``surveys``), 2.1 the family items of the model list (``families``: what each needs and its
    settings), and 3.6 the built landscapes with their LiDAR year (``built``).
    """
    if key == "2.1":
        return {"families": [item for item in _cached_models(workspace) if item.get("kind") == "family"]}
    if key == "3.6":
        return {"built": built_landscapes(workspace)}
    if key not in ("1.3", "1.4", "0.2"):
        return {}
    providers = _cached_providers(workspace)
    facts: dict[str, object] = {"providers": [str(item["id"]) for item in providers]}
    if key == "0.2":
        facts["accounts"] = [str(item["id"]) for item in providers if item.get("access") == "account"]
    if key == "1.4":
        facts["surveys"] = {str(item["id"]): [str(s["id"]) for s in _surveys(item)] for item in providers}
    return facts


def enabled(key: str, values: Mapping[str, object]) -> dict[str, bool]:
    """Which parameters a dialog enables: in 0.2, the provider for every action but Show state, and the user
    name and password for Save and test only; in 1.2, the minimum forest share with a forest layer; in every
    tool, a parameter with ``enabled_when`` when the other parameter has that value (2.1: the typology file)."""
    found = {param.name: values.get(param.enabled_when[0]) == param.enabled_when[1]
             for param in TOOLS[key].parameters if param.enabled_when} if key in TOOLS else {}
    if key == "1.2":
        found["min_forest"] = bool(values.get("forest"))
    if key == "0.2":
        action = str(values.get("action") or SHOW_STATE)
        found.update(provider=action != SHOW_STATE, user=action == SAVE_AND_TEST, password=action == SAVE_AND_TEST)
    return found


def list_messages(key: str, workspace: str | None, now: float | None = None) -> list[tuple[str, str, str]]:
    """Warnings for the list caches a dialog uses that are older than 7 days."""
    found: list[tuple[str, str, str]] = []
    for parameter, name, what in LISTS_USED.get(key, ()):
        cached = list_cache(workspace, name, now)
        if cached is not None and cached[1] > LIST_MAX_AGE_DAYS:
            found.append((parameter, "warning", f"The {what} list is {cached[1]:.0f} days old: run 0.1 Check "
                                                "Settings again to refresh it."))
    return found


def parameter_messages(found: Sequence[tuple[str, str, str]]) -> dict[str, tuple[str, str]]:
    """The one message each parameter shows, from the ``(parameter, level, text)`` of the checks.

    A parameter in Pro keeps only the last message set on it, so an error
    followed by a warning on the same parameter showed the warning alone
    (a ``.png`` output in a synced folder was not refused). An error wins
    over warnings; the texts of the same level are joined in order.
    """
    texts: dict[str, dict[str, list[str]]] = {}
    for name, level, text in found:
        texts.setdefault(name, {}).setdefault("error" if level == "error" else "warning", []).append(text)
    return {name: ("error", " ".join(by_level["error"])) if "error" in by_level
            else ("warning", " ".join(by_level["warning"])) for name, by_level in texts.items()}


# the list caches each dialog reads: (parameter that shows the age, cache name, what it lists)
LISTS_USED: dict[str, tuple[tuple[str, str, str], ...]] = {
    "1.1": (("years", "years", "year"),),
    "1.3": (("name", "providers", "provider"),),
    "1.4": (("provider", "providers", "provider"),),
    "2.1": (("landscapes", "landscapes", "landscape"), ("family", "models", "model")),
    "2.2": (("model", "models", "model"),),
    "3.1": (("year", "years", "year"), ("model", "models", "model")),
    "3.3": (("year", "years", "year"), ("model", "models", "model")),
    "3.6": (("landscape", "landscapes", "landscape"), ("year", "years", "year")),
}
