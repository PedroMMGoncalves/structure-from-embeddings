"""The arcpy edge of the toolbox: messages, the user's geometry, and layers in the map.

This module and the ``.pyt`` are the only ones that import arcpy. Nothing
here computes a result: it reads what the user chose, exports the features
in use (selection and definition query) for the package, and adds the
rasters the package wrote to the active map, labelled from their sidecar.
Behaviours of Pro that are not verified yet (O10 of the specification) are
guarded, and a failure there only costs the styling, never the outputs.
"""

import os

import arcpy

import sfe_tools as tools

# how a GeoPackage layer is drawn, by its name in the file: 1.1's providers coloured by name; the tiles of 1.1
# and the footprints of 1.3 as outlines
VECTOR_STYLES = {"parts": ("unique", "name", "Provider"), "tiles": ("outline", None, None)}


def messages(items):
    """Show ``(kind, text)`` items: message, warning or error."""
    for kind, text in items:
        if kind == "error":
            arcpy.AddError(text)
        elif kind == "warning":
            arcpy.AddWarning(text)
        else:
            arcpy.AddMessage(text)


def message(kind, text):
    messages([(kind, text)])


class Progressor:
    """Follows the package's ``progress`` events with Pro's step progressor (one per phase)."""

    def __init__(self):
        self.phase = None

    def __call__(self, event):
        if event.get("event") != "progress":
            return
        phase, total = str(event.get("phase") or ""), max(int(event.get("total") or 1), 1)
        done = min(max(int(event.get("done") or 0), 0), total)
        label = f"{phase}: {done} of {total}" + (f", {event['message']}" if event.get("message") else "")
        try:
            if (phase, total) != self.phase:
                arcpy.SetProgressor("step", label, 0, total, 1)
                self.phase = (phase, total)
            arcpy.SetProgressorPosition(done)
            arcpy.SetProgressorLabel(label)
        except Exception:  # noqa: BLE001, S110 - the progressor only shows progress
            pass


def watch_cancel():
    """Let the tool see a cancel itself (``autoCancelling`` off), so that the runner can stop the child.

    Returns the function the runner polls. Both properties are unverified in
    Pro (O10); without them the run cannot be cancelled from the dialog, and
    the process ends when Pro ends it.
    """
    try:
        arcpy.env.autoCancelling = False
    except Exception:  # noqa: BLE001, S110 - an older Pro without the property
        pass

    def cancelled():
        try:
            return bool(arcpy.env.isCancelled)
        except Exception:  # noqa: BLE001 - an older Pro without the property
            return False

    return cancelled


def end_progress():
    """Reset the progressor and give Pro back its own handling of a cancel."""
    try:
        arcpy.ResetProgressor()
        arcpy.env.autoCancelling = True
    except Exception:  # noqa: BLE001, S110 - the progressor only shows progress
        pass


def layer_name(value):
    """The name of a layer parameter's value (a layer or a path), without the ``main.`` of a GeoPackage layer."""
    name = getattr(value, "name", None)
    return tools.without_schema(str(name) if name else os.path.splitext(os.path.basename(str(value)))[0])


def _describe(value):
    return arcpy.Describe(value)


def dataset_path(value, text):
    """The file of a dataset parameter: its text when that is a path that exists, else the layer's catalog path."""
    if not text or os.path.exists(text):
        return text
    try:
        return str(getattr(_describe(value), "catalogPath", "") or text)
    except Exception:  # noqa: BLE001 - Pro reports a value it cannot read
        return text


def _filtered(description):
    """Whether a layer shows only part of its features: a selection or a definition query."""
    return bool(getattr(description, "FIDSet", "") or getattr(description, "whereClause", ""))


def layer_state(value, count=False):
    """What the dialog checks of a layer: ``{"crs": bool, "features": int}``, None for what cannot be read.

    ``crs`` says whether the layer has a spatial reference (an undefined one
    is named "Unknown"); ``features`` is the number in use (selection and
    definition query), counted only with ``count``: a selection from its
    ``FIDSet`` (a GetCount takes about 45 ms in Pro), else by GetCount, as a
    definition query may hide features. A layer that cannot be read gives
    None: Pro's own validation reports it.
    """
    state = {"crs": None, "features": None}
    try:
        description = _describe(value)
        reference = getattr(description, "spatialReference", None)
        if reference is not None:
            state["crs"] = str(getattr(reference, "name", "") or "Unknown") != "Unknown"
        if count:
            selected = [part for part in str(getattr(description, "FIDSet", "") or "").split(";") if part.strip()]
            state["features"] = len(selected) if selected else int(arcpy.management.GetCount(value)[0])
    except Exception:  # noqa: BLE001, S110 - an unreadable layer is reported by Pro itself
        pass
    return state


def export_features(value, path, layer=None):
    """Export the features in use of a layer to a new GeoPackage ``path``; returns ``(path, used, total)``.

    The GeoPackage holds one layer, ``layer`` (a valid table name, ``sfe_tools.area_layer``), or one named
    after the file (``forest.gpkg``: ``forest``).
    """
    description = _describe(value)
    total = int(arcpy.management.GetCount(description.catalogPath)[0])
    used = int(arcpy.management.GetCount(value)[0])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        remove_export(path)
    arcpy.management.CreateSQLiteDatabase(path, "GEOPACKAGE")
    arcpy.conversion.ExportFeatures(value, os.path.join(path, layer or os.path.splitext(os.path.basename(path))[0]))
    message("message", f"{used} of {total} features used.")
    return path, used, total


def remove_export(path):
    """Remove the GeoPackage of an earlier export, before a tool exports to it again.

    ArcGIS Pro keeps a GeoPackage it exported to open for the rest of the
    session, so a second run of a tool in that session could not remove it
    (WinError 32: rerunning 3.3 to resume after a cancel stopped there);
    arcpy then deletes it itself, which closes its hold first.
    """
    try:
        os.remove(path)
    except PermissionError:
        arcpy.management.Delete(path)


def feature_source(value, path):
    """A layer for the package: its own file when it is file-based and unfiltered, else an export to ``path``.

    Returns ``(file, layer or None)``.
    """
    description = _describe(value)
    catalog = str(getattr(description, "catalogPath", "") or "")
    if catalog and not _filtered(description):
        file, layer = tools.split_catalog_path(catalog)
        if os.path.exists(file) and file.lower().endswith((".gpkg", ".gdb", ".shp", ".sqlite")):
            return file, layer
    exported, _used, _total = export_features(value, path)
    return exported, None


def grid_crs(value):
    """A coordinate system parameter as the plain mapping ``sfe_tools.check`` reads, or None."""
    if value is None:
        return None
    reference = value if hasattr(value, "factoryCode") else arcpy.SpatialReference(str(value))
    unit = getattr(reference, "linearUnitName", "") or ""
    return {"code": int(reference.factoryCode or 0), "projected": reference.type == "Projected", "unit": unit}


def _active_map():
    try:
        return arcpy.mp.ArcGISProject("CURRENT").activeMap
    except OSError:
        return None


def _source_path(shown):
    """A layer's data source as a path. Pro gives a GeoPackage layer's as ``Instance=<file>,Dataset=main.%<layer>``
    (read in Pro's Python, visual check), which never equalled ``<file>\\main.<layer>``: a rerun of 1.1 added its
    layers a second time."""
    text = str(shown)
    if text.startswith("Instance=") and ",Dataset=" in text:
        instance, dataset = text[len("Instance="):].rsplit(",Dataset=", 1)
        return os.path.join(instance, dataset.replace("%", ""))
    return text


def _same_file(shown, sources):
    """Whether a layer's data source is one of ``sources``, or a part of one (a band of a raster)."""
    shown = os.path.normcase(os.path.normpath(_source_path(shown)))
    for source in sources:
        source = os.path.normcase(os.path.normpath(str(source)))
        if shown == source or shown.startswith(source + os.sep):
            return True
    return False


def _remove_earlier(active, *sources):
    """Remove the layers of the map that draw one of ``sources``: a rerun, the resume of a tool, replaces its
    layers rather than adding them again. A layer that cannot be read is left; the outputs never depend on it."""
    try:
        for layer in active.listLayers():
            if layer.supports("DATASOURCE") and _same_file(layer.dataSource, sources):
                active.removeLayer(layer)
    except Exception as error:  # noqa: BLE001 - only the map can gain a second copy of a layer
        message("warning", f"The layers of an earlier run were not looked for ({error}).")


def release_outputs(*paths):
    """Before a run: remove the map's layers that draw one of ``paths`` or a band of one.

    Pro holds open a raster it draws, even a hidden layer, and Windows then refuses to replace it: a rerun of
    3.3 over its output failed on the hidden cover and height layers of ``<name>_structure.tif`` (toolbox
    trial). The run adds its layers again when it ends.
    """
    active = _active_map()
    if active is not None:
        _remove_earlier(active, *[path for path in paths if path])


def _top_level(active):
    """The layers of the map that are in no group, top first."""
    return [layer for layer in active.listLayers() if "\\" not in str(getattr(layer, "longName", ""))]


def _to_top(active, layer):
    """Move an added layer to the top of the map: Pro puts a raster under every feature layer, where a filled
    forest layer hid the maps (toolbox trial). Left where Pro put it when the map cannot move it."""
    try:
        top = _top_level(active)
        if top and top[0] is not layer:
            active.moveLayer(top[0], layer, "BEFORE")
    except Exception:  # noqa: BLE001, S110 - only the drawing order is lost
        pass


def _free_name(active, name, added):
    """``name``, or ``name (2)``, ``name (3)``... when a layer of the map but ``added`` has it already: two runs
    of 1.2 with different outputs gave two layers of one name, which no dialog could tell apart (toolbox
    trial)."""
    try:
        taken = {str(layer.name) for layer in active.listLayers() if layer is not added}
    except Exception:  # noqa: BLE001 - a map that cannot be read keeps the name given
        return name
    number, free = 2, name
    while free in taken:
        free, number = f"{name} ({number})", number + 1
    return free


def _legend(raster):
    """The classes of a product's sidecar by value: value, label and colour."""
    try:
        return {int(entry["value"]): entry for entry in (tools.sidecar(raster) or {}).get("legend", [])}
    except (ValueError, KeyError, TypeError):
        return {}


def _type_legend(raster):
    """The structure types of a structure map's sidecar as a legend: value and label (the typology's names)."""
    try:
        names = (tools.sidecar(raster) or {}).get("structure_type_names", {})
        return {int(code): {"value": int(code), "label": str(name)} for code, name in names.items()}
    except (ValueError, AttributeError, TypeError):
        return {}


def _label(entry, numbered):
    return f"{entry['value']} {entry['label']}" if numbered else str(entry["label"])


def _label_classes(layer, legend, numbered=True):
    """Unique values with the class names and colours of the sidecar, for a layer not drawn by its colour table."""
    symbology = layer.symbology
    if not hasattr(symbology, "updateColorizer"):
        return
    symbology.updateColorizer("RasterUniqueValueColorizer")
    symbology.colorizer.field = "Value"
    for group in symbology.colorizer.groups:
        for item in group.items:
            entry = legend.get(int(float(item.values[0])))
            if entry is None:
                continue
            item.label = _label(entry, numbered)
            colour = entry.get("colour")
            if colour:
                rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
                item.color = {"RGB": [*rgb, 100]}
    layer.symbology = symbology


def _label_colormap(layer, legend, numbered=True):
    """Name the classes of a raster drawn by its colour table; False when the layer is not drawn so.

    Pro draws the hazard GeoTIFF by its colour table (a CIMRasterColorMapColorizer of 255 values labelled '0'
    to '254'), which has no ``updateColorizer``: the colour map keeps the legend's values, with their colours
    and names (``numbered``: the value before the name).
    """
    definition = layer.getDefinition("V3")
    colorizer = getattr(definition, "colorizer", None)
    if type(colorizer).__name__ != "CIMRasterColorMapColorizer" or not legend:
        return False
    colours = dict(zip(colorizer.values, colorizer.colors))
    kept = [value for value in sorted(legend) if value in colours]
    colorizer.values = kept
    colorizer.colors = [colours[value] for value in kept]
    colorizer.labels = [_label(legend[value], numbered) for value in kept]
    layer.setDefinition(definition)
    return True


def _stretch(layer, low, high, heading=""):
    """Stretch a band layer from ``low`` to ``high`` on Pro's stretch colorizer; False when it is not drawn so.

    Pro draws one band of a float raster with a CIMRasterStretchColorizer: its minimum-maximum stretch is set
    on global statistics of ``low`` and ``high``, and on the custom minimum and maximum of newer versions
    (O10: unverified in Pro), so that cover reads 0-1 and height 0-30 m in every map. The legend's ends read
    ``low`` and ``high`` under ``heading`` (the band and its unit): Pro labels them with the band's own minimum
    and maximum when it adds the layer, under "Value", so a height layer drawn from 0 to 30 m read "2,76304"
    to "30,1119" (visual check).
    """
    definition = layer.getDefinition("V3")
    colorizer = getattr(definition, "colorizer", None)
    if type(colorizer).__name__ != "CIMRasterStretchColorizer":
        return False
    colorizer.stretchType = "MinimumMaximum"
    colorizer.statsType = "GlobalStats"
    statistics = getattr(colorizer, "stretchStats", None)
    if statistics is not None:
        statistics.min, statistics.max = float(low), float(high)
    colorizer.useCustomStretchMinMax = True
    colorizer.customStretchMin, colorizer.customStretchMax = float(low), float(high)
    classes = list(getattr(colorizer, "stretchClasses", None) or [])
    for index, item in enumerate(classes if len(classes) > 1 else ()):  # the ends named, the middle unnamed
        item.value = float(low) + (float(high) - float(low)) * index / (len(classes) - 1)
        item.label = f"{item.value:g}" if index in (0, len(classes) - 1) else ""
    if heading:
        colorizer.heading = heading
    layer.setDefinition(definition)
    return True


def _band_headings(raster):
    """Each band's description in a product's sidecar as a legend heading ("Canopy height, m"), by band."""
    try:
        bands = (tools.sidecar(raster) or {}).get("bands") or {}
        return {str(band): str(text)[:1].upper() + str(text)[1:] for band, text in bands.items()}
    except (AttributeError, TypeError):
        return {}


def add_hazard_layer(raster, name):
    """Add the hazard raster to the active map with its five classes named on its colour table."""
    active = _active_map()
    if active is None:
        message("message", "No active map: the rasters were written but not added.")
        return None
    _remove_earlier(active, raster)
    layer = active.addDataFromPath(raster)
    layer.name = name = _free_name(active, name, layer)
    _to_top(active, layer)
    try:
        arcpy.management.BuildRasterAttributeTable(raster, "Overwrite")
        legend = _legend(raster)
        if not _label_colormap(layer, legend):
            _label_classes(layer, legend)
    except Exception as error:  # noqa: BLE001 - the styling is optional, the map is written
        message("warning", f"The class names were not applied ({error}); the raster keeps its colour table.")
    message("message", f"Added layer: {name}.")
    return layer


def _style_vector(layer, style):
    """Draw a polygon layer by ``style``: ``("unique", field, heading)`` one colour per value of the field, named
    in the legend under ``heading``; ``("outline", None, None)`` outlines only, so that the layers beneath stay
    visible."""
    kind, field, heading = style
    symbology = layer.symbology
    if not hasattr(symbology, "updateRenderer"):
        return
    if kind == "unique":
        symbology.updateRenderer("UniqueValueRenderer")
        symbology.renderer.fields = [field]
        for group in getattr(symbology.renderer, "groups", None) or []:  # the field's name, by default
            group.heading = heading
    else:
        symbol = symbology.renderer.symbol
        symbol.color = {"RGB": [0, 0, 0, 0]}
        symbol.outlineColor = {"RGB": [64, 64, 64, 100]}
        symbol.outlineWidth = 1
    layer.symbology = symbology


def add_vector_layers(gpkg, layers):
    """Add layers of a GeoPackage to the active map: ``layers`` holds ``(layer in the file, name in the map)``.

    Pro adds a GeoPackage layer from its feature class path, ``<file>/main.<layer>``; ``<file>/<layer>`` fails.
    A layer named in ``VECTOR_STYLES`` is drawn so (1.1's providers by name, tiles and footprints as outlines):
    with Pro's single fill, 1.1's tiles hid its providers, whose legend named none (visual check).
    """
    active = _active_map()
    if active is None:
        message("message", "No active map: the layers were written but not added.")
        return []
    added = []
    for layer_name_in_file, name in layers:
        path = os.path.join(gpkg, "main." + layer_name_in_file)
        _remove_earlier(active, path, os.path.join(gpkg, layer_name_in_file))
        try:
            layer = active.addDataFromPath(path)
            layer.name = name = _free_name(active, name, layer)
        except Exception as error:  # noqa: BLE001 - the file is written; only the map misses the layer
            message("warning", f"The layer {name} was not added ({error}); it is in {gpkg}.")
            continue
        if layer_name_in_file in VECTOR_STYLES:
            try:
                _style_vector(layer, VECTOR_STYLES[layer_name_in_file])
            except Exception as error:  # noqa: BLE001 - the styling is optional, the layer is added
                message("warning", f"The symbology of {name} was not set ({error}); it keeps Pro's own.")
        added.append(layer)
        message("message", f"Added layer: {name}.")
    return added


def add_structure_layers(raster, prefix, bands=("cover", "height"), visible=False):
    """Add bands of a structure raster as layers named ``{prefix} {band}``, hidden unless ``visible``.

    Each band is added from its own path, ``<raster>\\<band>`` (the package names the bands of its rasters).
    A layer made by MakeRasterLayer with a band index draws a function raster whose file Pro stores relative
    to the project's folder ('.'), and a project reopened from another folder could not find it again (every
    cover and height layer broken in the visual check). Cover is stretched from 0 to 1 and height from 0 to
    30 m (``sfe_tools.STRETCHES``); a stretch that cannot be set leaves Pro's own, with a warning.
    """
    active = _active_map()
    if active is None:
        return []
    _remove_earlier(active, raster)
    headings = _band_headings(raster)
    added = []
    for band in bands:
        added_layer = active.addDataFromPath(os.path.join(raster, band))
        added_layer.name = name = shown = _free_name(active, f"{prefix} {band}", added_layer)
        added_layer.visible = visible
        _to_top(active, added_layer)
        added.append(added_layer)
        if band in tools.STRETCHES:
            try:
                stretched = _stretch(added_layer, *tools.STRETCHES[band], headings.get(band, ""))
            except Exception as error:  # noqa: BLE001 - the styling is optional, the map is written
                stretched, name = False, f"{name} ({error})"
            if not stretched:
                message("warning", f"The stretch of {name} was not set; the layer keeps Pro's own stretch.")
        message("message", f"Added layer: {shown}{'' if visible else ' (hidden)'}.")
    return added


def add_type_layer(raster, name):
    """Add the types raster of a structure map (``<stem>_types.tif``) with its classes named by the typology."""
    active = _active_map()
    if active is None:
        message("message", "No active map: the rasters were written but not added.")
        return None
    types = os.path.splitext(raster)[0] + "_types.tif"
    _remove_earlier(active, types)
    layer = active.addDataFromPath(types)
    layer.name = name = _free_name(active, name, layer)
    _to_top(active, layer)
    try:
        legend = _type_legend(raster)
        if not _label_colormap(layer, legend, numbered=False):
            _label_classes(layer, legend, numbered=False)
    except Exception as error:  # noqa: BLE001 - the styling is optional, the map is written
        message("warning", f"The type names were not applied ({error}); the raster keeps its colour table.")
    message("message", f"Added layer: {name}.")
    return layer
