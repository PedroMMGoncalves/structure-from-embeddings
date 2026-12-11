"""The tools as data: each tool's number, label, toolset, description and parameters, and the values they share.

``TOOLS`` holds the fourteen tools in the user's order, each with its help
text beside it. The constants above them are the values that the dialogs,
their checks and the command lines all use: defaults, value lists and the
rules of a value.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

CONTRACT = 1  # the toolbox contract this file speaks; `sfe config check --toolbox-contract` compares it
TOOLBOX_NAME = "structure-from-embeddings"  # the .pyt file, and the start of its .pyt.xml files
TOOLBOX_LABEL = "Structure from Embeddings"  # the Catalog pane's entry
TOOLBOX_ALIAS = "sfe"  # scripts call arcpy.<Tool>_sfe (SettingsAndCheck_sfe); no version in the name
TOOLSETS = ("0 Setup", "1 Study area and LiDAR", "2 Models", "3 Maps")
YEARS = tuple(range(2017, 2026))  # the embedding years until tool 0.1 has written the year list
COVER_CUT = 0.5  # copies of the defaults of `sfe map hazard`, tested equal to the package's
HEIGHT_CUT = 8.0
ADVANCED = "Advanced"  # the categories of the dialogs, after the parameters every run needs
FOREST_INPUTS = "Forest layer: hazard test and forest-type inputs (optional)"
CONTEXT = "Context inputs (optional)"
# the context inputs of 2.1 in the words of its dialog (the package's blocks: ctx, type, fire, terrain, years)
INPUT_CHOICES = ("study (all five)", "neighbourhood", "forest type", "fire history", "terrain", "yearly embeddings")
BURNED_TYPES = ("GPFeatureLayer", "DEFolder")  # a burned-area layer with a year field, or the folder of ICNF layers
DEM_FILES = ("tif", "tiff", "vrt", "img")
FOREST_FILTER = "Forest filter (optional)"
INCOMPLETE_HEADERS = "When the file headers are incomplete"
VALUE_LIST_TYPES = ("GPString", "GPLong", "GPDouble")  # the Pro types whose filter can be a value list
CORES = os.cpu_count() or 1
DEVICES = ("auto", "cpu", "cuda")
DISK_RESERVE_GB = 20.0
# a copy of catalog.local.NAME_PATTERN, tested equal: a letter or digit at both ends, so that local-<name> is a
# provider id and the command line never reads the name as an option
NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,38}[a-z0-9])$")
NAME_RULE = "The name must be 3 to 40 lower-case letters, digits or '-', and start and end with a letter or digit."
GROUND_CLASSES = "2"  # the defaults of `sfe data providers add-local`
EXCLUDED_CLASSES = "7,18"
LANDSCAPE_COUNT = (3, 100)
MAX_DOWNLOAD_GB = 20.0  # the download budget of 1.4 unless Allow is ticked (`data build --max-download-gb`)
SIDE_KM = (0.4, 5.0)
AUTO, LATEST = "auto", "latest"
SHOW_STATE, SAVE_AND_TEST, TEST, REMOVE = "Show state", "Save and test", "Test", "Remove"
ACCOUNT_ACTIONS = (SHOW_STATE, SAVE_AND_TEST, TEST, REMOVE)
FAMILY_AUTO = "auto"
# the families that reproduce a kind of earlier versions (``trees`` is an alias of hgb, ``mlp-sk`` the former mlp):
# the command line keeps them for old scripts, the dialog of 2.1 offers only distinct choices
EARLIER_FAMILIES = ("trees", "mlp-sk")
TYPOLOGIES = ("own", "project", "file")
MODEL_TYPES = ("DEFolder", "DEFile")  # a model of 3.3: a model folder (2.1), or a .joblib file of earlier versions
# a raster a tool writes is a file parameter: Pro adds every raster dataset output to the map itself, beside the
# layers the tool adds and styles (3.3, 3.4 and 3.6 left a raw copy of each map, toolbox trial)
RASTER_FILE = ("tif",)
FOREST_TOGETHER = "Give the forest layer, its field and the mapping table together, or none of them."
# a copy of sfe_runner.NO_PYTHON, tested equal: the helpers and the runner are loaded apart from each other
NO_PYTHON = "No Python at {python}: run install.ps1 or pick the environment's python.exe"
EXTRAPOLATION_REQUIRED = ("Tick this box to run: the updated map extends the LiDAR map with a model trained on other "
                          "landscapes; it is an extrapolation, not validated in the field.")


class ToolError(Exception):
    """A value a tool cannot turn into a command line; shown as an input problem."""


@dataclass(frozen=True)
class Param:
    """One tool parameter: its name, label and Pro type, and how Pro fills and filters it."""

    name: str
    label: str
    datatype: str | tuple[str, ...]  # a Pro type, or several (Pro's composite parameter)
    required: bool = True
    direction: str = "Input"
    default: object = None
    values: tuple[object, ...] = ()  # a value list
    file_types: tuple[str, ...] = ()  # file extensions of a DEFile
    geometry: str | None = None  # the shape type of a feature layer
    field_types: tuple[str, ...] = ()  # the field types of a Field
    depends_on: str | None = None
    category: str | None = None
    min_features: int = 0  # the features a layer must have in use (selection and definition query)
    limits: tuple[float, float] | None = None  # a range filter
    multivalue: bool = False  # a list of values (Pro's multiValue)
    enabled_when: tuple[str, object] | None = None  # (parameter, value): enabled only when it has that value


@dataclass(frozen=True)
class Tool:
    """One tool: its number, class name, label, toolset, help and parameters in their order."""

    key: str
    name: str
    label: str
    toolset: str
    description: str
    parameters: tuple[Param, ...]

    def parameter(self, name: str) -> Param:
        (found,) = [p for p in self.parameters if p.name == name]
        return found


TOOLS: dict[str, Tool] = {}


def _forest_params(category: str | None = None, *, required: bool = False) -> tuple[Param, Param, Param]:
    """The forest layer, its field and the mapping table, as every tool that takes them asks for them."""
    return (
        Param("forest", "Forest layer", "GPFeatureLayer", required=required, geometry="Polygon", category=category),
        Param("forest_field", "Forest field", "Field", required=False, depends_on="forest",
              field_types=("Text", "Short", "Long"), category=category),
        Param("table", "Mapping table", "DEFile", required=False, file_types=("csv",), category=category),
    )


def _context_params(*, inputs: bool) -> tuple[Param, ...]:
    """The context inputs of 2.1 (which blocks, burned areas, terrain model), or the sources a map may replace."""
    found = (Param("inputs", "Context inputs", "GPString", required=False, multivalue=True, values=INPUT_CHOICES,
                   category=CONTEXT),) if inputs else ()
    return (*found,
            Param("burned", "Burned areas", BURNED_TYPES, required=False, category=CONTEXT),
            Param("burned_field", "Burned year field", "Field", required=False, depends_on="burned",
                  field_types=("Short", "Long", "Double", "Text"), category=CONTEXT),
            Param("dem", "Terrain model", "DEFile", required=False, file_types=DEM_FILES, category=CONTEXT))


def _described(does: str, needs: str, writes: str, limits: str = "") -> str:
    """A tool's description in one template: what it does, what it needs (with the tools that make it), what it
    writes and adds to the map, then its limits."""
    return " ".join(part for part in (does, f"Needs: {needs}", f"Writes: {writes}", limits) if part)


def _add(tool: Tool) -> None:
    """Register a tool; the order of the calls is the order of the tools in Pro."""
    if tool.key in TOOLS:
        raise ValueError(f"tool {tool.key} is registered twice")
    TOOLS[tool.key] = tool


SETTINGS_HELP = _described(
    "Saves the Python environment, the workspace, the threads per process, the device, the disk reserve and "
    "whether downloaded point clouds are kept, then checks the machine: every row OK, or the fix of each row that "
    "is not. Run it first, and again after an install or an update.",
    "the Python environment that install.ps1 made, and a folder for the workspace.",
    "the settings (toolbox.json in your Windows profile) and the lists the other dialogs read "
    "(<workspace>\\cache\\lists); nothing is added to the map.",
)
_add(Tool(
    key="0.1",
    name="SettingsAndCheck",
    label="0.1 Check Settings",
    toolset=TOOLSETS[0],
    description=SETTINGS_HELP,
    parameters=(
        Param("python", "Python environment", "DEFile", file_types=("exe",)),
        Param("workspace", "Workspace", "DEFolder"),
        Param("threads", "Threads per process", "GPLong", default=1, limits=(1, CORES)),
        Param("device", "Device", "GPString", default="auto", values=DEVICES),
        Param("disk_reserve", "Disk reserve (GB)", "GPDouble", default=DISK_RESERVE_GB),
        Param("keep_point_clouds", "Keep downloaded point clouds", "GPBoolean", required=False, default=False),
        Param("test_connections", "Test connections", "GPBoolean", required=False, default=False),
    ),
))

ACCOUNTS_HELP = _described(
    "Saves, tests or removes the account of a LiDAR provider that needs one, or shows the state of every "
    "provider's account.",
    "0.1 Check Settings first; to save an account, the user name and password the provider gave you.",
    "the account in your Windows profile, its password encrypted for your Windows user and never shown, logged "
    "or written to the project or the workspace; nothing is added to the map.",
)
_add(Tool(
    key="0.2",
    name="Accounts",
    label="0.2 Manage Accounts",
    toolset=TOOLSETS[0],
    description=ACCOUNTS_HELP,
    parameters=(
        Param("action", "Action", "GPString", default=SHOW_STATE, values=ACCOUNT_ACTIONS),
        Param("provider", "Provider", "GPString", required=False),
        Param("user", "User name", "GPString", required=False),
        Param("password", "Password", "GPEncryptedString", required=False),
    ),
))

PLAN_HELP = _described(
    "Plans a study area: which LiDAR providers serve it, with what share, survey and years; the tiles and GB a "
    "download would take; the share no provider covers; the embedding years and the disk a structure map takes. "
    "Nothing is downloaded.",
    "a polygon layer of the study area.",
    "a plan GeoPackage, and adds its providers and tiles layers to the map.",
    "Maps need no LiDAR inside the area: the LiDAR is for the landscapes a model is trained on.",
)
_add(Tool(
    key="1.1",
    name="PlanStudyArea",
    label="1.1 Plan a Study Area",
    toolset=TOOLSETS[1],
    description=PLAN_HELP,
    parameters=(
        Param("study_area", "Study area", "GPFeatureLayer", geometry="Polygon", min_features=1),
        Param("years", "Years", "GPLong", default=YEARS[-1], values=YEARS, multivalue=True),
        Param("output", "Output plan", "DEFile", required=False, direction="Output", file_types=("gpkg",)),
        Param("grid_crs", "Grid coordinate system", "GPCoordinateSystem", required=False, category=ADVANCED),
    ),
))

PROPOSE_HELP = _described(
    "Proposes LiDAR landscapes inside a study area: squares on the 40 m grid, each wholly inside the area and "
    "inside one provider's survey, at least 1 km apart, drawn at random with the seed; with a forest layer, only "
    "squares with enough forest. Nothing is downloaded.",
    "a polygon layer of the study area; for the forest filter, a forest layer, its field and a mapping table from "
    "3.2 Make Forest-Type Mapping Table.",
    "a GeoPackage of the squares, and adds it to the map. Edit it if you wish, then build it with 1.4 Build "
    "LiDAR Landscapes.",
)
_add(Tool(
    key="1.2",
    name="ProposeLidarLandscapes",
    label="1.2 Propose LiDAR Landscapes",
    toolset=TOOLSETS[1],
    description=PROPOSE_HELP,
    parameters=(
        Param("study_area", "Study area", "GPFeatureLayer", geometry="Polygon", min_features=1),
        Param("n", "Number of landscapes", "GPLong", default=12, limits=LANDSCAPE_COUNT),
        Param("size_km", "Landscape side (km)", "GPDouble", default=2.0, limits=SIDE_KM),
        Param("output", "Output landscapes", "DEFile", required=False, direction="Output", file_types=("gpkg",)),
        *_forest_params(FOREST_FILTER),
        Param("min_forest", "Minimum forest share (0-1)", "GPDouble", required=False, default=0.5, limits=(0.0, 1.0),
              category=FOREST_FILTER),
        Param("seed", "Seed", "GPLong", default=2027, category=ADVANCED),
    ),
))

LOCAL_HELP = _described(
    "Registers a folder of your own LAS, LAZ or COPC files as a LiDAR provider of the workspace, with one footprint "
    "per file read from its header. Local point clouds serve their footprints before any other provider.",
    "0.1 Check Settings first, and the folder.",
    "the provider's entry and its footprints in <workspace>\\providers, and adds the footprints to the map.",
    "The files are read in place and never changed or deleted.",
)
_add(Tool(
    key="1.3",
    name="AddLocalPointClouds",
    label="1.3 Add Local Point Clouds",
    toolset=TOOLSETS[1],
    description=LOCAL_HELP,
    parameters=(
        Param("folder", "Folder", "DEFolder"),
        Param("name", "Provider name", "GPString", required=False),
        Param("recursive", "Include subfolders", "GPBoolean", required=False, default=True),
        Param("crs", "Coordinate system", "GPCoordinateSystem", required=False, category=INCOMPLETE_HEADERS),
        Param("year", "Year", "GPLong", required=False, category=INCOMPLETE_HEADERS),
        Param("ground", "Ground classes", "GPString", default=GROUND_CLASSES, category=ADVANCED),
        Param("exclude", "Excluded classes", "GPString", required=False, default=EXCLUDED_CLASSES,
              category=ADVANCED),
    ),
))

BUILD_HELP = _described(
    "Builds LiDAR landscapes from a polygon layer: each polygon is registered with its provider and survey (split "
    "where it crosses providers), its point clouds are downloaded or read in place, and its targets (canopy "
    "cover, canopy height, the shrub layer) are gridded from the points by one rule with the embeddings of its "
    "year. Rerun to resume.",
    "0.1 Check Settings first, a polygon layer (from 1.2 Propose LiDAR Landscapes or your own) and, for a "
    "provider that needs one, its account from 0.2 Manage Accounts.",
    "the landscapes in <workspace>\\landscapes, and adds their status layer to the map.",
    f"A download above {MAX_DOWNLOAD_GB:g} GB stops unless it is allowed.",
)
_add(Tool(
    key="1.4",
    name="BuildLidarLandscapes",
    label="1.4 Build LiDAR Landscapes",
    toolset=TOOLSETS[1],
    description=BUILD_HELP,
    parameters=(
        Param("landscapes", "Landscape polygons", "GPFeatureLayer", geometry="Polygon", min_features=1),
        Param("name_field", "Name field", "Field", required=False, depends_on="landscapes",
              field_types=("Text", "Short", "Long")),
        Param("provider", "Provider", "GPString", required=False, default=AUTO),
        Param("survey", "Survey", "GPString", required=False, default=LATEST),
        Param("keep_point_clouds", "Keep downloaded point clouds", "GPBoolean", required=False, default=False),
        Param("allow_above_budget", f"Allow downloads above {MAX_DOWNLOAD_GB:g} GB", "GPBoolean", required=False,
              default=False),
    ),
))

TRAIN_HELP = _described(
    "Trains a model of one family on your LiDAR landscapes, and by default runs the unseen-landscape test: each "
    "landscape predicted by a model trained on the others.",
    "landscapes built by 1.4 Build LiDAR Landscapes, 3 or more for the test.",
    "a model folder with its card in <workspace>\\models; nothing is added to the map.",
    "The test informs and never blocks; with fewer than 3 landscapes the model is trained but untested.",
)
_add(Tool(
    key="2.1",
    name="TrainModel",
    label="2.1 Train a Model",
    toolset=TOOLSETS[2],
    description=TRAIN_HELP,
    parameters=(
        Param("landscapes", "Training landscapes", "GPString", multivalue=True),
        Param("family", "Model family", "GPString", default=FAMILY_AUTO),
        Param("typology", "Typology", "GPString", default="own", values=TYPOLOGIES),
        Param("typology_file", "Typology file", "DEFile", required=False, file_types=("json",),
              enabled_when=("typology", "file")),
        Param("test", "Test on unseen landscapes", "GPBoolean", required=False, default=True),
        Param("output", "Output model", "DEFolder", direction="Output"),
        *_forest_params(FOREST_INPUTS),
        *_context_params(inputs=True),
        Param("settings", "Model settings", "GPString", required=False, category=ADVANCED),
    ),
))

TEST_HELP = _described(
    "Runs the unseen-landscape test of a model folder again on the landscapes it was trained on; with a forest "
    "layer, it also scores the hazard groups.",
    "a model folder from 2.1 Train a Model and its landscapes; for the hazard test, a forest layer, its field "
    "and a mapping table from 3.2 Make Forest-Type Mapping Table.",
    "test.json and the card into the model folder; nothing is added to the map.",
)
_add(Tool(
    key="2.2",
    name="TestModel",
    label="2.2 Test a Model on Unseen Landscapes",
    toolset=TOOLSETS[2],
    description=TEST_HELP,
    parameters=(
        Param("model", "Model", "DEFolder"),
        *_forest_params(FOREST_INPUTS),
        *_context_params(inputs=False),
    ),
))

STRUCTURE_HELP = _described(
    "Maps canopy cover, canopy height, the shrub layer and the structure type of a study area for a year on "
    "40 m cells. An area of any size is mapped in tiles of 10 km; a rerun resumes a map that stopped, and the "
    "embeddings of each tile are kept in the workspace for later maps.",
    "a polygon layer of the study area and a model from 2.1 Train a Model.",
    "the structure raster, its types raster and their records, and adds the cover, height and type layers to "
    "the map.",
    "A prediction from satellite embeddings, not validated in the field.",
)
_add(Tool(
    key="3.1",
    name="StructureMap",
    label="3.1 Make Structure Map",
    toolset=TOOLSETS[3],
    description=STRUCTURE_HELP,
    parameters=(
        Param("study_area", "Study area", "GPFeatureLayer", geometry="Polygon", min_features=1),
        Param("year", "Year", "GPLong", default=YEARS[-1], values=YEARS),
        Param("model", "Model", MODEL_TYPES),
        Param("output", "Output structure raster", "DEFile", required=False, direction="Output",
              file_types=RASTER_FILE),
        *_forest_params(CONTEXT),
        *_context_params(inputs=False),
        Param("grid_crs", "Grid coordinate system", "GPCoordinateSystem", required=False, category=ADVANCED),
    ),
))

TABLE_HELP = _described(
    "Writes the table from the values of a field of a forest layer to the hazard types, one row per value with "
    "its area, largest first, for you to fill. Hazard types are pre-filled where a ready-made table declares the "
    "field, and those already filled in an existing table are kept.",
    "a forest layer and the field that names its forest types; optionally the study area, to count only the "
    "forest inside it.",
    "a CSV table; nothing is added to the map. Fill it, then give it to 3.3 Make Structural Fire Hazard Map or "
    "3.4 Classify Hazard from Structure Raster.",
)
FILL_TABLE = ("Fill hazard_type in the table with one of the hazard types listed at its top, or none, in a text "
              "editor or a spreadsheet; save it as CSV UTF-8 and give it to 3.3 as the Mapping table.")
_add(Tool(
    key="3.2",
    name="ForestTypeMappingTable",
    label="3.2 Make Forest-Type Mapping Table",
    toolset=TOOLSETS[3],
    description=TABLE_HELP,
    parameters=(
        Param("forest", "Forest layer", "GPFeatureLayer", geometry="Polygon"),
        Param("forest_field", "Forest field", "Field", depends_on="forest", field_types=("Text", "Short", "Long")),
        Param("study_area", "Study area", "GPFeatureLayer", required=False, geometry="Polygon", min_features=1),
        Param("output", "Output table", "DEFile", required=False, direction="Output", file_types=("csv",)),
    ),
))

HAZARD_HELP = (
    "Structural fire hazard is the intrinsic potential of the vegetation structure under one fire scenario "
    "(Fernandes 2009): not the probability of fire, not fire danger, not an official map. Not validated in "
    "the field."
)
HAZARD_MAP_HELP = _described(
    "Makes the structural fire hazard map of a study area for a year: predicts its structure map, gives each cell "
    "a hazard group from its canopy cover, canopy height and forest type, and draws the map sheet.",
    "a polygon layer of the study area, a model from 2.1 Train a Model, and a forest layer with its field and a "
    "mapping table from 3.2 Make Forest-Type Mapping Table (or none, for a forest layer that has a ready-made "
    "table).",
    "the hazard raster, the structure raster beside it, their records and the sheet (PDF and PNG), and adds the "
    "hazard layer and the hidden cover and height layers to the map.",
    HAZARD_HELP,
)
_add(Tool(
    key="3.3",
    name="StructuralFireHazardMap",
    label="3.3 Make Structural Fire Hazard Map",
    toolset=TOOLSETS[3],
    description=HAZARD_MAP_HELP,
    parameters=(
        Param("study_area", "Study area", "GPFeatureLayer", geometry="Polygon", min_features=1),
        Param("year", "Year", "GPLong", default=YEARS[-1], values=YEARS),
        Param("model", "Model", MODEL_TYPES),
        *_forest_params(required=True),
        Param("output", "Output hazard raster", "DEFile", required=False, direction="Output",
              file_types=RASTER_FILE),
        Param("sheet", "Map sheet", "GPBoolean", required=False, default=True),
        *_context_params(inputs=False),
        Param("cover_cut", "Cover threshold (0-1)", "GPDouble", default=COVER_CUT, category=ADVANCED),
        Param("height_cut", "Height threshold (m)", "GPDouble", default=HEIGHT_CUT, category=ADVANCED),
        Param("grid_crs", "Grid coordinate system", "GPCoordinateSystem", required=False, category=ADVANCED),
    ),
))

HAZARD_RASTER_HELP = _described(
    "Gives each cell of a structure raster a structural fire hazard group, as 3.3 Make Structural Fire Hazard "
    "Map does after its structure map, and draws the map sheet.",
    "a structure raster from 3.1 Make Structure Map or 3.6 Update an Old LiDAR Map, and a forest layer with its "
    "field and a mapping table from 3.2 Make Forest-Type Mapping Table (or none, for a forest layer that has a "
    "ready-made table).",
    "the hazard raster, its record and the sheet (PDF and PNG), and adds the hazard layer to the map.",
    HAZARD_HELP,
)
_add(Tool(
    key="3.4",
    name="HazardFromStructure",
    label="3.4 Classify Hazard from Structure Raster",
    toolset=TOOLSETS[3],
    description=HAZARD_RASTER_HELP,
    parameters=(
        Param("structure", "Structure raster", "DERasterDataset"),
        *_forest_params(required=True),
        Param("output", "Output hazard raster", "DEFile", required=False, direction="Output",
              file_types=RASTER_FILE),
        Param("sheet", "Map sheet", "GPBoolean", required=False, default=True),
        Param("cover_cut", "Cover threshold (0-1)", "GPDouble", default=COVER_CUT, category=ADVANCED),
        Param("height_cut", "Height threshold (m)", "GPDouble", default=HEIGHT_CUT, category=ADVANCED),
    ),
))

SHEET_HELP = _described(
    "Draws the one-page A4 sheet of a hazard or structure map, as PDF and PNG: the map with the study area, the "
    "legend with the area of each class, the inputs, the model's unseen-landscape test, the limits of the map and "
    "the sources with their licences, all from the map's records.",
    "a hazard or structure raster with its record, made by 3.1 Make Structure Map, 3.3 Make Structural Fire "
    "Hazard Map or 3.4 Classify Hazard from Structure Raster.",
    "the sheet beside the raster; nothing is added to the map.",
)
_add(Tool(
    key="3.5",
    name="MapSheet",
    label="3.5 Draw Map Sheet",
    toolset=TOOLSETS[3],
    description=SHEET_HELP,
    parameters=(
        Param("raster", "Map raster (hazard or structure)", "DERasterDataset"),
        Param("title", "Title", "GPString", required=False),
        Param("output", "Output sheet", "DEFile", required=False, direction="Output", file_types=("pdf",)),
    ),
))

UPDATE_HELP = _described(
    "Brings the LiDAR map of a built landscape forward to a later year: an update model trained on landscapes "
    "flown twice takes the landscape's LiDAR structure and its embeddings of the LiDAR year and of the map year, "
    "and writes cover, height and the shrub layer on the landscape's grid.",
    "a landscape built by 1.4 Build LiDAR Landscapes and an update model, which only the command line makes "
    "(sfe map train-update).",
    "the structure raster and its record, and adds the cover and height layers to the map.",
    "An extrapolation, not validated in the field: the record names the model's pairs, whether this interval "
    "lies outside theirs, and the model's unseen-pair test, or that it has none.",
)
_add(Tool(
    key="3.6",
    name="UpdateLidarMap",
    label="3.6 Update an Old LiDAR Map (Advanced)",
    toolset=TOOLSETS[3],
    description=UPDATE_HELP,
    parameters=(
        Param("landscape", "Landscape", "GPString"),
        Param("model", "Update model", "DEFile", file_types=("joblib",)),
        Param("year", "Year", "GPLong", default=YEARS[-1], values=YEARS),
        Param("output", "Output structure raster", "DEFile", required=False, direction="Output",
              file_types=RASTER_FILE),
        Param("extrapolation", "I understand this is an extrapolation", "GPBoolean", required=False,
              default=False),
    ),
))
