# -*- coding: utf-8 -*-
"""structure-from-embeddings toolbox, version 1, for ArcGIS Pro.

One class per tool of ``sfe_tools.TOOLS``, made by ``_tool_class``. Every tool
runs package commands in the package's own Python (``sfe_runner``); the same
command lines, echoed in the messages, give the same result from a terminal.
arcpy is used only here and in ``sfe_edge``: parameters, messages, the
progressor, the user's geometry and the layers added to the map. The toolbox
holds no scientific logic and never imports the package.

Setup: see README.md beside this file.
"""

import os
import sys

import arcpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sfe_edge as edge  # noqa: E402
import sfe_runner as runner  # noqa: E402
import sfe_tools as tools  # noqa: E402


class RunFailed(Exception):
    """A run that ended with an error: its messages, the header among them, are shown already."""


def _parameter(spec, default=None, values=None):
    """An arcpy parameter from its description in the registry (``default`` and ``values`` from the caches).

    A tuple of types is a composite parameter (3.3's model: a model folder or a ``.joblib`` file). A value
    list goes only on the types that take one (``tools.VALUE_LIST_TYPES``): Pro refuses to change the filter of
    a folder, a file or a layer.
    """
    parameter = arcpy.Parameter(
        displayName=spec.label,
        name=spec.name,
        datatype=list(spec.datatype) if isinstance(spec.datatype, tuple) else spec.datatype,
        parameterType="Required" if spec.required else "Optional",
        direction=spec.direction,
        category=spec.category,
        multiValue=spec.multivalue,
    )
    listed = values or spec.values
    if listed and spec.datatype in tools.VALUE_LIST_TYPES:
        parameter.filter.type = "ValueList"
        parameter.filter.list = list(listed)
    elif spec.limits:
        parameter.filter.type = "Range"
        parameter.filter.list = list(spec.limits)
    elif spec.file_types:
        parameter.filter.list = list(spec.file_types)
    elif spec.geometry:
        parameter.filter.list = [spec.geometry]
    elif spec.field_types:
        parameter.filter.list = list(spec.field_types)
    if spec.depends_on:
        parameter.parameterDependencies = [spec.depends_on]
    value = default if default is not None else spec.default
    if value is not None and spec.multivalue:
        parameter.values = list(value) if isinstance(value, (list, tuple)) else [value]
    elif value is not None:
        parameter.value = value
    return parameter


def _plain(spec, parameters):
    """The plain values of a tool's parameters: numbers and ticks from ``.value``, the rest as text."""
    values = {"overwrite": bool(arcpy.env.overwriteOutput)}
    for described, parameter in zip(spec.parameters, parameters):
        if described.multivalue:
            values[described.name] = list(parameter.values or [])
        elif described.datatype in ("GPLong", "GPDouble", "GPBoolean"):
            values[described.name] = parameter.value
        elif described.datatype == "GPCoordinateSystem":
            values[described.name] = edge.grid_crs(parameter.value) if parameter.value else None
        elif described.datatype == "DERasterDataset" and described.direction == "Input":
            values[described.name] = edge.dataset_path(parameter.value, parameter.valueAsText)
        else:
            values[described.name] = parameter.valueAsText
    return values


def _layers(spec, parameters):
    """``(description, value)`` of each feature layer parameter that is set, by name; each value read once.

    In Pro a read of a layer parameter's ``value`` costs tens of milliseconds, and the dialogs must answer in
    under 200 ms (SPEC_v1 6.2).
    """
    found = {}
    for described, parameter in zip(spec.parameters, parameters):
        if described.datatype == "GPFeatureLayer":
            value = parameter.value
            if value is not None:
                found[described.name] = (described, value)
    return found


def _layer_facts(spec, parameters):
    """For each feature layer ``x`` that is set: ``x_crs`` and ``x_features`` (counted where the tool needs it)."""
    facts = {}
    for name, (described, value) in _layers(spec, parameters).items():
        state = edge.layer_state(value, count=described.min_features > 0)
        facts[f"{name}_crs"] = state["crs"]
        facts[f"{name}_features"] = state["features"]
    return facts


def _validate(spec, parameters):
    """The registry's validation messages on the parameters; no process starts and no request is made."""
    by_name = {p.name: p for p in parameters}
    if spec.key != "0.1" and not runner.has_settings():
        parameters[0].setErrorMessage(runner.SETUP_FIRST)
        return
    workspace = runner.saved_settings().get("workspace")
    values = {**_plain(spec, parameters), **_layer_facts(spec, parameters), **tools.dialog_facts(spec.key, workspace)}
    found = tools.check(spec.key, values) + tools.list_messages(spec.key, workspace)
    for name, (level, text) in tools.parameter_messages(found).items():  # Pro keeps a parameter's last message
        if level == "error":
            by_name[name].setErrorMessage(text)
        else:
            by_name[name].setWarningMessage(text)


def _layer_names(spec, parameters):
    """The name of each feature layer that is set, by parameter."""
    return {name: edge.layer_name(value) for name, (_described, value) in _layers(spec, parameters).items()}


def _workspace():
    return os.environ.get(runner.WORKSPACE_ENV) or runner.saved_settings().get("workspace")


# the value each dialog last filled in, by tool and parameter: Pro marks a value set here as altered, so a default
# output stayed on the first study area chosen (toolbox trial); one the user typed is never replaced
_FILLED = {}


def _update(spec, parameters):
    """Enable the parameters an action uses, narrow the value lists that follow a choice (1.4's surveys), and fill
    the outputs, names and titles a tool derives, where the user set none."""
    if spec.key == "0.1" or not runner.has_settings():
        return
    by_name = {p.name: p for p in parameters}
    plain = _plain(spec, parameters)
    for name, on in tools.enabled(spec.key, plain).items():
        by_name[name].enabled = on
    for name, items in tools.value_lists(spec.key, plain, _workspace()).items():  # lists that follow a choice
        by_name[name].filter.list = list(items)
        if plain.get(name) not in (None, "", *items):
            by_name[name].value = items[0]
    layers = _layer_names(spec, parameters)
    for name, value in tools.derived_values(spec.key, plain, layers, _workspace()).items():
        parameter = by_name[name]
        ours = _FILLED.get((spec.key, name))
        if not getattr(parameter, "altered", False) or (ours is not None and parameter.valueAsText == ours):
            parameter.value = value
            _FILLED[(spec.key, name)] = str(value)


def _derived(spec, parameters, plain, name):
    """A parameter left empty, as the dialog would have filled it (RunnerError when it cannot be)."""
    if plain.get(name):
        return plain[name]
    found = tools.derived_values(spec.key, plain, _layer_names(spec, parameters), _workspace()).get(name)
    if not found:
        raise runner.RunnerError(f"Give the {tools.TOOLS[spec.key].parameter(name).label.lower()}.")
    return found


def _run(spec, values, calls, python, threads, secrets=None):
    """Record the request, run the calls with progress and cancel, and show the closing messages.

    ``secrets`` (call number to variables) reach only the child of their call; ``values`` never hold one.
    A run that fails raises RunFailed once its messages are shown, so that the caller adds no layer.

    A by-product that is not made (the sheet of 3.3) is a warning: the run
    still succeeds, and the caller adds its layers.
    """
    run_dir = tools.tool_run_folder(spec.key, values)
    try:
        runner.write_request(run_dir, spec.key, values, calls, tools.CONTRACT)
    except OSError as error:
        raise runner.RunnerError(f"The run folder {run_dir} cannot be written ({error}).") from error
    cancelled = edge.watch_cancel()
    try:
        outcome = runner.run_calls(
            calls, runner.command_line(python, [], run_dir=run_dir, progress="events", threads=threads),
            edge.message, run_dir=run_dir, env=runner.child_environment(threads=threads), cancelled=cancelled,
            on_event=edge.Progressor(), tool=spec.key, secrets=secrets,
            byproducts=tools.byproducts(spec.key, values),
        )
    finally:
        edge.end_progress()
    edge.messages(runner.final_messages(outcome, spec.key))
    if outcome.code != 0:
        raise RunFailed(outcome.header)
    return outcome


def _made(folder):
    """``folder``, created if it does not exist."""
    os.makedirs(folder, exist_ok=True)
    return folder


def _prepare(spec, parameters, output=None, *, run=False, workspace=False):
    """What a run starts from: the plain values, the settings and the run folder (None without one), made.

    ``output`` names the parameter the run folder goes with (a file output, 2.1's model folder, 2.2's model);
    one left empty is filled as the dialog fills it. ``run`` makes the run folder of a tool without such a
    parameter (1.4). A tool that reads the ``workspace`` refuses to run without one, before anything is written.
    """
    plain = _plain(spec, parameters)
    settings = runner.load_settings()
    if workspace and not settings.workspace:
        raise runner.RunnerError(runner.SETUP_FIRST)
    if output is not None:
        plain[output] = _derived(spec, parameters, plain, output)
    run_dir = None
    if output is not None or run:
        run_dir = _made(tools.tool_run_folder(spec.key, {**plain, "workspace": settings.workspace}))
    return plain, settings, run_dir


def _export_area(value, run_dir):
    """The features in use of a polygon layer, exported to ``<run>/aoi.gpkg`` into a layer named after the user's
    (``tools.area_layer``) that records the user's own spelling (``tools.name_area``), which the products then
    name: the file's path."""
    name = edge.layer_name(value)
    path = edge.export_features(value, os.path.join(run_dir, "aoi.gpkg"), layer=tools.area_layer(name))[0]
    tools.name_area(path, tools.area_layer(name), name)
    return path


def _forest_source(value, run_dir):
    """A forest layer for the package, ``(file, layer)``: its own file, or an export to ``<run>/forest.gpkg``;
    ``(None, None)`` when none is given."""
    if value is None:
        return None, None
    return edge.feature_source(value, os.path.join(run_dir, "forest.gpkg"))


def _context_sources(by_name, plain, run_dir):
    """The burned areas (a folder as it is, a layer as its own file or an export), their year field and the DEM."""
    value, burned = by_name["burned"].value, None
    if value is not None:
        text = by_name["burned"].valueAsText or ""
        if os.path.isdir(text) and not text.lower().endswith((".gdb", ".gpkg")):
            burned = text  # the folder of the ICNF layers
        else:
            burned, layer = edge.feature_source(value, os.path.join(run_dir, "burned.gpkg"))
            if layer is not None:  # a layer of a multi-layer file: the package reads one file
                burned, _used, _total = edge.export_features(value, os.path.join(run_dir, "burned.gpkg"))
    return {"burned": burned, "burned_field": plain.get("burned_field"), "dem": plain.get("dem")}


def _epsg(crs):
    """The EPSG code of a coordinate system parameter's plain value; None when it is not set."""
    return crs["code"] if crs else None


def _settings_and_check(spec, parameters):
    """0.1: save the settings, check the machine, write the list caches, then save toolbox.json.

    The only tool that runs before the settings exist: it reads its own parameters, not the settings.
    """
    plain = _plain(spec, parameters)
    python = plain["python"]
    if not python or not os.path.isfile(python):
        raise runner.RunnerError(runner.NO_PYTHON.format(python=python))
    threads = int(plain["threads"] or 1)
    values = {
        "workspace": plain["workspace"], "threads": threads, "device": plain["device"] or "auto",
        "disk_reserve": plain["disk_reserve"], "keep_point_clouds": bool(plain["keep_point_clouds"]),
        "test_connections": bool(plain["test_connections"]),
    }
    _run(spec, values, tools.calls(spec.key, values), python, threads)
    saved = runner.save_settings(python, plain["workspace"], threads, values["device"],
                                 keep_point_clouds=values["keep_point_clouds"])
    edge.message("message", f"The other tools now run with this environment ({saved}).")


def _accounts(spec, parameters):
    """0.2: show the account states, or save and test, test or remove one; the password goes only to its child."""
    by_name = {p.name: p for p in parameters}
    plain, settings, _run_dir = _prepare(spec, parameters)
    plain.pop("password", None)  # read below from its parameter, for the one call that needs it
    values = {"action": plain["action"] or tools.SHOW_STATE, "provider": plain["provider"], "user": plain["user"],
              "app_folder": str(runner.settings_path().parent)}
    calls = tools.calls(spec.key, values)
    secrets = {number: {tools.SECRET_ENV: by_name["password"].valueAsText or ""}
               for number in tools.secret_calls(spec.key, values)}
    try:
        _run(spec, values, calls, settings.python, settings.threads, secrets=secrets)
    finally:
        secrets.clear()


def _hazard_map(spec, parameters):
    """3.3: export the study area, run map predict, map hazard and the sheet, add the layers of the maps."""
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, "output")
    output = plain["output"]
    aoi = _export_area(by_name["study_area"].value, run_dir)
    forest, forest_layer = _forest_source(by_name["forest"].value, run_dir)
    area_name = edge.layer_name(by_name["study_area"].value)
    values = {
        "aoi": aoi, "year": plain["year"], "model": plain["model"], "forest": forest,
        "forest_layer": forest_layer, "forest_field": plain["forest_field"], "table": plain["table"],
        "output": output, "cover_cut": plain["cover_cut"], "height_cut": plain["height_cut"],
        "grid_epsg": _epsg(plain["grid_crs"]), "force": plain["overwrite"],
        "sheet": bool(plain["sheet"]), "title": tools.hazard_title(area_name, plain["year"]),
        **_context_sources(by_name, plain, run_dir),
    }
    structure = os.path.splitext(output)[0] + "_structure.tif"
    edge.release_outputs(output, structure, os.path.splitext(structure)[0] + "_types.tif")
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    prefix = f"{area_name} {plain['year']}"
    edge.add_structure_layers(structure, prefix)
    edge.add_hazard_layer(output, f"{prefix} structural fire hazard")


def _structure_map(spec, parameters):
    """3.1: export the study area, run map predict, add the cover, height and type layers of the map."""
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, "output")
    output = plain["output"]
    forest, forest_layer = _forest_source(by_name["forest"].value, run_dir)
    values = {"aoi": _export_area(by_name["study_area"].value, run_dir), "year": plain["year"],
              "model": plain["model"], "output": output, "grid_epsg": _epsg(plain["grid_crs"]),
              "forest": forest, "forest_layer": forest_layer, "forest_field": plain["forest_field"],
              "table": plain["table"], "force": plain["overwrite"], **_context_sources(by_name, plain, run_dir)}
    edge.release_outputs(output, os.path.splitext(output)[0] + "_types.tif")
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    prefix = f"{edge.layer_name(by_name['study_area'].value)} {plain['year']}"
    edge.add_structure_layers(output, prefix, visible=True)
    edge.add_type_layer(output, f"{prefix} type")


def _hazard_from_structure(spec, parameters):
    """3.4: run map hazard and the sheet on a structure raster, add the hazard layer named after its area."""
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, "output")
    structure, output = plain["structure"], plain["output"]
    forest, forest_layer = _forest_source(by_name["forest"].value, run_dir)
    area, year = tools.structure_area(structure)
    values = {
        "structure": structure, "forest": forest, "forest_layer": forest_layer,
        "forest_field": plain["forest_field"], "table": plain["table"], "output": output,
        "cover_cut": plain["cover_cut"], "height_cut": plain["height_cut"], "force": plain["overwrite"],
        "sheet": bool(plain["sheet"]), "title": tools.hazard_title(area, year),
    }
    edge.release_outputs(output)
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    edge.add_hazard_layer(output, tools.hazard_layer_name(area, year))


def _update_map(spec, parameters):
    """3.6: run map update on a built landscape of the workspace, add the cover and height layers of the map."""
    plain, settings, _run_dir = _prepare(spec, parameters, "output", workspace=True)
    output = plain["output"]
    values = {"workspace": settings.workspace, "landscape": plain["landscape"], "model": plain["model"],
              "year": plain["year"], "output": output, "extrapolation": plain["extrapolation"],
              "force": plain["overwrite"]}
    edge.release_outputs(output)
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    edge.add_structure_layers(output, f"{plain['landscape']} {plain['year']}", visible=True)


def _plan_study_area(spec, parameters):
    """1.1: export the study area, run data plan, add the parts and tiles layers."""
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, "output")
    output = plain["output"]
    values = {"aoi": _export_area(by_name["study_area"].value, run_dir), "years": plain["years"], "output": output,
              "grid_epsg": _epsg(plain["grid_crs"])}
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    name = edge.layer_name(by_name["study_area"].value)
    edge.add_vector_layers(output, (("parts", f"{name} LiDAR providers"), ("tiles", f"{name} LiDAR tiles")))


def _add_local_point_clouds(spec, parameters):
    """1.3: run data providers add-local and refresh the provider list; add the footprints layer."""
    plain, settings, _run_dir = _prepare(spec, parameters, workspace=True)
    name = _derived(spec, parameters, plain, "name")
    values = {
        "workspace": settings.workspace, "name": name, "folder": plain["folder"],
        "recursive": bool(plain["recursive"]), "crs_epsg": _epsg(plain["crs"]), "year": plain["year"],
        "ground": plain["ground"] or tools.GROUND_CLASSES, "exclude": plain["exclude"] or "",
        "force": plain["overwrite"],
    }
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    index = os.path.join(settings.workspace, tools.PROVIDERS, f"{tools.LOCAL_PREFIX}{name}_index.gpkg")
    edge.add_vector_layers(index, (("tiles", f"{tools.LOCAL_PREFIX}{name} footprints"),))


def _propose_landscapes(spec, parameters):
    """1.2: export the study area (and the forest layer), run data propose, add the proposed landscapes."""
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, "output")
    aoi = _export_area(by_name["study_area"].value, run_dir)
    forest, forest_layer = _forest_source(by_name["forest"].value, run_dir)
    name = edge.layer_name(by_name["study_area"].value)
    values = {
        "aoi": aoi, "n": plain["n"], "size_km": plain["size_km"], "seed": plain["seed"], "prefix": name,
        "forest": forest, "forest_layer": forest_layer, "forest_field": plain["forest_field"], "table": plain["table"],
        "min_forest": plain["min_forest"], "output": plain["output"], "workspace": settings.workspace,
    }
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    edge.add_vector_layers(plain["output"], (("landscapes", f"{name} proposed landscapes"),))


def _build_landscapes(spec, parameters):
    """1.4: export the landscapes, run data add, data build and the landscape list, add the status layer.

    The overwrite setting is not passed as --force: rerunning the tool resumes the landscapes it has not
    finished, and a landscape built already is kept unless it was built under an earlier gridding rule.
    """
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, run=True, workspace=True)
    values = {
        "workspace": settings.workspace, "aoi": _export_area(by_name["landscapes"].value, run_dir),
        "name_field": _derived(spec, parameters, plain, "name_field"),
        "provider": plain["provider"] or tools.AUTO, "survey": plain["survey"] or tools.LATEST,
        "keep_point_clouds": bool(plain["keep_point_clouds"]), "allow_above_budget": bool(plain["allow_above_budget"]),
    }
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    status = os.path.join(settings.workspace, tools.LANDSCAPES_FOLDER, tools.STATUS_FILE)
    edge.add_vector_layers(status, (("landscapes", "LiDAR landscapes"),))


def _model_tool(spec, parameters):
    """2.1 and 2.2: map train or map test on the workspace's landscapes, then the model list."""
    by_name = {p.name: p for p in parameters}
    plain, settings, run_dir = _prepare(spec, parameters, "output" if spec.key == "2.1" else "model", workspace=True)
    forest, forest_layer = _forest_source(by_name["forest"].value, run_dir)
    values = {"workspace": settings.workspace, "forest": forest, "forest_layer": forest_layer,
              "forest_field": plain["forest_field"], "table": plain["table"], "force": plain["overwrite"],
              **_context_sources(by_name, plain, run_dir)}
    if spec.key == "2.1":
        values.update(landscapes=plain["landscapes"], family=plain["family"], settings=plain["settings"],
                      typology=plain["typology"], typology_file=plain["typology_file"],
                      test=plain["test"] is not False, output=tools.model_folder(plain["output"]),
                      inputs=plain["inputs"])
    else:
        values["model"] = plain["model"]
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)


def _forest_table(spec, parameters):
    """3.2: pass or export the forest layer, export the study area if one is given, write the table to fill.

    Its default table needs the workspace, and says so when there is none.
    """
    by_name = {p.name: p for p in parameters}
    plain, settings, _run_dir = _prepare(spec, parameters)
    forest_value = by_name["forest"].value
    output = plain["output"] or tools.default_table(settings.workspace, edge.layer_name(forest_value), plain["forest_field"])
    run_dir = _made(tools.run_folder(output))
    forest, forest_layer = _forest_source(forest_value, run_dir)
    area = by_name["study_area"].value
    aoi = _export_area(area, run_dir) if area is not None else None
    values = {"forest": forest, "forest_layer": forest_layer, "forest_field": plain["forest_field"], "aoi": aoi,
              "output": output}
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)
    edge.message("message", tools.FILL_TABLE)


def _map_sheet(spec, parameters):
    """3.5: the sheet of a product raster, as PDF and PNG; nothing is added to the map."""
    plain, settings, _run_dir = _prepare(spec, parameters)
    raster = plain["raster"]
    values = {"raster": raster, "title": plain["title"] or tools.sheet_title(raster),
              "output": plain["output"] or tools.default_sheet(raster)}
    _run(spec, values, tools.calls(spec.key, values), settings.python, settings.threads)


EXECUTE = {"0.1": _settings_and_check, "0.2": _accounts, "1.1": _plan_study_area, "1.2": _propose_landscapes,
           "1.3": _add_local_point_clouds, "1.4": _build_landscapes, "2.1": _model_tool, "2.2": _model_tool,
           "3.1": _structure_map, "3.2": _forest_table, "3.3": _hazard_map, "3.4": _hazard_from_structure,
           "3.5": _map_sheet, "3.6": _update_map}


def _tool_class(spec, execute):
    """The Pro tool class of a registry entry."""

    class Tool:
        def __init__(self):
            self.label = spec.label
            self.description = spec.description
            self.category = spec.toolset
            self.canRunInBackground = False

        def getParameterInfo(self):
            defaults, lists = tools.dialog_values(spec.key, runner.saved_settings())
            return [_parameter(described, defaults.get(described.name), lists.get(described.name))
                    for described in spec.parameters]

        def isLicensed(self):
            return True

        def updateParameters(self, parameters):
            _update(spec, parameters)

        def updateMessages(self, parameters):
            _validate(spec, parameters)

        def execute(self, parameters, messages):
            # an error message fails the tool; an exception would add a Python traceback to the messages
            try:
                execute(spec, parameters)
            except RunFailed:
                return  # the run's errors are shown
            except (runner.RunnerError, tools.ToolError) as error:
                arcpy.AddError(f"{runner.error_header(2)}: {error}")

    Tool.__name__ = Tool.__qualname__ = spec.name
    return Tool


for _spec in tools.TOOLS.values():
    globals()[_spec.name] = _tool_class(_spec, EXECUTE[_spec.key])


class Toolbox:
    def __init__(self):
        self.label = tools.TOOLBOX_LABEL
        self.alias = tools.TOOLBOX_ALIAS  # scripts call arcpy.<Tool>_sfe (SettingsAndCheck_sfe)
        self.tools = [globals()[spec.name] for spec in tools.TOOLS.values()]
        try:  # the help Pro shows (.pyt.xml beside the toolbox), not in the repository: written from the registry
            tools.write_help(os.path.dirname(os.path.abspath(__file__)))
        except OSError:  # a folder that cannot be written: the tools run, without their help texts
            pass
