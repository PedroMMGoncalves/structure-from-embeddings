"""The help of every parameter of the fourteen tools, as ArcGIS Pro shows it beside the parameter.

One or two plain sentences each: what the value is, what an empty value
means, its unit, and the words a first-time user would not know. ``metadata``
writes these texts into the ``.pyt.xml`` files Pro reads; a test holds that
every parameter of every tool has one.
"""

from __future__ import annotations

from .registry import COVER_CUT, HEIGHT_CUT, MAX_DOWNLOAD_GB

_FIRST = "Only the features in use count: a selection or a definition query limits them."
_YEAR = "The year of the satellite embeddings the map is made from; the list comes from 0.1 Check Settings."
_GRID = ("The projected coordinate system, in metres, of the 40 m grid of the map. Empty: the grid coordinate "
         "system of the LiDAR provider with the largest share of the area, else the UTM zone (WGS 84) of its centre.")
_MODEL = ("A model folder (.sfemodel) from 2.1 Train a Model, the newest of the workspace by default, or a .joblib "
          "model file of an earlier version.")
_KEEP = ("Keep the point-cloud files (LAZ) that a build downloads, once their cells are gridded. Off: they are "
         "deleted, which saves tens of GB; on: a rebuild needs no new download.")
_SHEET = ("Also draw the map sheet: a one-page PDF, and a PNG of it, with the map, its legend with the area of each "
          "class, the inputs, the model's test, the limits and the sources.")
_COVER = (f"The canopy cover, from 0 to 1, from which a stand counts as closed; {COVER_CUT:g} by default. The hazard "
          "rules were tested from 0.4 to 0.6.")
_HEIGHT = (f"The canopy height, in metres, from which a stand counts as tall; {HEIGHT_CUT:g} m by default. The "
           "hazard rules were tested from 6 to 10 m.")


def _forest(purpose: str, empty: str) -> dict[str, str]:
    """The forest layer, its field and the mapping table, with what they are for and what empty means."""
    return {
        "forest": f"A polygon layer of forest types, such as a land-cover or forest map: {purpose}",
        "forest_field": f"The field of the forest layer that names each polygon's forest type. {empty}",
        "table": ("The mapping table from the forest types of that field to the hazard types of the rules: a CSV "
                  f"written by 3.2 Make Forest-Type Mapping Table and filled by you. {empty}"),
    }


_TOGETHER = "Give the forest layer, its field and the table together, or none of them."
_BURNED = ("Burned areas for the fire-history inputs: a polygon layer with the year of each fire in a field, or the "
           "folder of zipped burned-area layers, one per period (ardida_<period>.zip).")
_BURNED_FIELD = "The field of the burned-area layer that holds the year of each fire; not needed for a folder of period layers."
_DEM = ("The terrain model (a raster in any coordinate system) for the terrain inputs. Empty: the Copernicus DEM "
        "GLO-30, read online for the cells it needs.")
_MAP_SOURCE = " Give the one the model was trained with; only for a model with context inputs (2.1)."
_MAP_CONTEXT = {"burned": _BURNED + _MAP_SOURCE, "burned_field": _BURNED_FIELD,
                "dem": _DEM.split(" Empty")[0] + " Empty: the Copernicus DEM GLO-30, when the model was trained "
                "with it; only for a model with context inputs (2.1)."}
_SHIPPED = ("Empty, with the field and the table both empty: those of the ready-made table that the package ships "
            "for a forest layer it knows.")
_STUDY_AREA = f"The polygon layer of the study area. {_FIRST}"
_HAZARD_FOREST = _forest("each cell takes the forest type that covers most of its 10 m pixels; a cell with no "
                         "pixel in a polygon is no data.", _SHIPPED)
_MAP_FOREST = _forest("for a model with forest-type inputs, the layer it was trained with (a model names its "
                      "sources without the folders of the computer that trained it).", _SHIPPED)

PARAMETER_HELP: dict[str, dict[str, str]] = {
    "0.1": {
        "python": ("The python.exe of the environment that install.ps1 made for the package (by default "
                   "%LOCALAPPDATA%\\structure-from-embeddings\\venv\\Scripts\\python.exe). The tools run the "
                   "package there, never in ArcGIS Pro's own Python."),
        "workspace": ("The folder for what the tools keep between runs: LiDAR landscapes, models, plans, tables, "
                      "maps and caches. Choose one with room (tens of GB), outside a synced folder such as OneDrive."),
        "threads": ("How many processor cores one run may use. 1, the default, is the safe choice on a shared "
                    "machine; more makes large maps and trainings faster."),
        "device": ("Where models train and predict: auto uses a graphics card (CUDA, NVIDIA only) when the machine "
                   "has one, cpu never does, cuda requires one."),
        "disk_reserve": ("The free space, in GB, to keep on the workspace's drive: a run that would use it is "
                         "refused before it starts."),
        "keep_point_clouds": f"{_KEEP} This is the default of 1.4 Build LiDAR Landscapes.",
        "test_connections": ("Also check that each source of satellite embeddings and the tile index of each LiDAR "
                             "provider that is not local answer, with one small request each; nothing is "
                             "downloaded. Off: the check makes no network request."),
    },
    "0.2": {
        "action": ("Show state lists every provider and whether its account is saved and tested; Save and test "
                   "stores the account given below and logs in once; Test logs in with the saved account; Remove "
                   "deletes it."),
        "provider": ("The LiDAR provider (the organisation that publishes the point clouds) the account is for, "
                     "from the provider list of 0.1 Check Settings."),
        "user": "The user name of your account with the provider, often an e-mail address.",
        "password": ("The password of that account. It is encrypted for your Windows user, kept in your profile, "
                     "and never shown, logged or written to the project or the workspace."),
    },
    "1.1": {
        "study_area": f"{_STUDY_AREA} The plan needs no LiDAR inside it.",
        "years": "The years to plan maps for, one or more; the latest by default. The list comes from 0.1 Check "
                 "Settings.",
        "output": ("The plan GeoPackage to write. Empty: <workspace>\\plans\\<layer>_plan.gpkg, or the next free "
                   "name (_2, _3)."),
        "grid_crs": _GRID,
    },
    "1.2": {
        "study_area": f"The polygon layer of the area the landscapes are drawn in. {_FIRST}",
        "n": ("How many landscapes to propose, from 3 to 100. A landscape is a square where LiDAR is gridded for "
              "training; 8 or more give a model test with useful ranges."),
        "size_km": "The side of each square, in km, a multiple of 0.04 (one 40 m cell); 2 km holds 2,500 cells.",
        "output": ("The GeoPackage of the proposed squares. Empty: <workspace>\\proposals\\<layer>_proposed.gpkg, "
                   "or the next free name."),
        **_forest("with it, only squares with enough forest are proposed. " + _TOGETHER, _TOGETHER),
        "min_forest": "The least share of a square, from 0 to 1, that must be forest; 0.5 by default.",
        "seed": ("The number that fixes the random draw: the same seed and inputs give the same squares; another "
                 "seed gives another draw."),
    },
    "1.3": {
        "folder": "The folder of your LAS, LAZ or COPC point-cloud files. They are read in place and never changed.",
        "name": ("A short name for this set of point clouds, 3 to 40 lower-case letters, digits or '-'; the "
                 "provider is named local-<name>. Empty: made from the folder's name."),
        "recursive": "Also read the files in the subfolders of the folder.",
        "crs": ("The coordinate system of the files, for files whose headers do not give one. Empty: each file's "
                "own."),
        "year": "The year the LiDAR was flown, for files whose headers do not give it. Empty: from the headers.",
        "ground": ("The LAS classification codes of ground points, separated by commas; 2, the standard ground "
                   "class, by default."),
        "exclude": ("The classification codes of points to leave out, separated by commas; 7 and 18 (low and high "
                    "noise) by default. Empty: none."),
    },
    "1.4": {
        "landscapes": ("The polygons of the landscapes to build: the squares of 1.2 Propose LiDAR Landscapes or "
                       f"your own, at most 200 at once. {_FIRST}"),
        "name_field": "The field that names each landscape: name, the field 1.2 writes, by default.",
        "provider": ("The LiDAR provider to take the point clouds from. auto: for each landscape, the provider that "
                     "covers it, local point clouds of 1.3 first."),
        "survey": ("The survey (one flight campaign) of the provider; latest: the newest survey that covers each "
                   "landscape. The list follows the provider chosen."),
        "keep_point_clouds": f"{_KEEP} The default is the setting of 0.1 Check Settings.",
        "allow_above_budget": (f"Allow the run to download more than {MAX_DOWNLOAD_GB:g} GB of point clouds. "
                               "Off: a run that would download more stops before it starts and says how much."),
    },
    "2.1": {
        "landscapes": ("The built landscapes the model learns from; every built landscape by default. The list "
                       "comes from 0.1 Check Settings and 1.4 Build LiDAR Landscapes."),
        "family": ("The kind of machine-learning model. auto: the default of this machine; rf is a random forest, "
                   "hgb, lgbm and xgb are gradient boosting, ridge a linear model, knn nearest neighbours, mlp, net, "
                   "tabm and temporal (the study's model, with the inputs study) neural networks. Some need an "
                   "optional package or a graphics card."),
        "typology": ("The structure types the model predicts: own fits six types to the training landscapes; "
                     "project takes the six types shipped with the package; file reuses the types of an earlier "
                     "model, so that their maps compare."),
        "typology_file": "The typology.json of an earlier model folder, used when the typology is file.",
        "test": ("Run the unseen-landscape test: each landscape is predicted by a model trained on the others and "
                 "compared with its LiDAR. It takes longer, informs and never blocks."),
        "output": ("The model folder (.sfemodel) to write. By default <workspace>\\models\\<auto family>_<date>"
                   ".sfemodel, filled when the dialog opens with the family auto picks on this machine, or the next "
                   "free name; a folder whose training stopped is resumed."),
        **_forest("with it, the test also compares the hazard groups of the predicted and the LiDAR structure, "
                  "and the forest-type inputs read it. " + _TOGETHER, _TOGETHER),
        "inputs": ("What the model reads beside each cell's embeddings, as its maps will: study, the five inputs "
                   "of the study's model (temporal family); neighbourhood (8 cells around), forest type, fire "
                   "history, terrain, yearly embeddings (the year and 8 before; temporal only). Empty: none."),
        "burned": _BURNED,
        "burned_field": _BURNED_FIELD,
        "dem": _DEM,
        "settings": ("Settings of the family, as name=value; name=value (such as max_iter=200). Empty: the "
                     "family's defaults. Needs a family other than auto."),
    },
    "2.2": {
        "model": "The model folder (.sfemodel) to test again; the newest of the workspace by default.",
        **_forest("with it, the test also compares the hazard groups of the predicted and the LiDAR structure; "
                  "a model with forest-type inputs reads it again. " + _TOGETHER, _TOGETHER),
        **_MAP_CONTEXT,
    },
    "3.1": {
        "study_area": f"{_STUDY_AREA} It needs no LiDAR: an area of any size is mapped in tiles of 10 km.",
        "year": _YEAR,
        "model": _MODEL,
        "output": ("The structure raster (GeoTIFF) to write; its types raster (<name>_types.tif) and records go "
                   "beside it. Empty: <workspace>\\maps\\<layer>_<year>_structure.tif, or the next free name."),
        **_MAP_FOREST,
        **_MAP_CONTEXT,
        "grid_crs": _GRID,
    },
    "3.2": {
        "forest": "The polygon layer of forest types, such as a land-cover or forest map, whose types the table lists.",
        "forest_field": "The field that names each polygon's forest type: the table has one row per value.",
        "study_area": ("Optional: only the forest inside this area is counted, so that the table lists the types "
                       f"that matter there. {_FIRST}"),
        "output": ("The CSV table to write. Empty: <workspace>\\mappings\\<layer>_<field>.csv. A table written "
                   "again keeps the hazard types already filled."),
    },
    "3.3": {
        "study_area": f"{_STUDY_AREA} It needs no LiDAR: an area of any size is mapped in tiles of 10 km.",
        "year": _YEAR,
        "model": _MODEL,
        **_HAZARD_FOREST,
        "output": ("The hazard raster (GeoTIFF) to write; the structure raster (<name>_structure.tif), the records "
                   "and the sheet go beside it. Empty: <workspace>\\maps\\<layer>_<year>_hazard.tif, or the next "
                   "free name."),
        "sheet": _SHEET,
        **_MAP_CONTEXT,
        "cover_cut": _COVER,
        "height_cut": _HEIGHT,
        "grid_crs": _GRID,
    },
    "3.4": {
        "structure": ("A structure raster from 3.1 Make Structure Map or 3.6 Update an Old LiDAR Map, with its "
                      "record (<name>.json) beside it."),
        **_HAZARD_FOREST,
        "output": ("The hazard raster (GeoTIFF) to write; its record and sheet go beside it. Empty: "
                   "<workspace>\\maps\\<structure>_hazard.tif, or the next free name."),
        "sheet": _SHEET,
        "cover_cut": _COVER,
        "height_cut": _HEIGHT,
    },
    "3.5": {
        "raster": ("A hazard or structure raster with its record (<name>.json) beside it, made by 3.1, 3.3 or "
                   "3.4."),
        "title": "The title at the top of the sheet, at most 80 characters. Empty: the map's kind, area and year.",
        "output": ("The sheet as a PDF; a PNG of the same page is written beside it. Empty: <raster>_sheet.pdf "
                   "beside the raster, or the next free name (_2, _3) when 3.3 or 3.4 drew that sheet."),
    },
    "3.6": {
        "landscape": "A landscape built by 1.4 Build LiDAR Landscapes, whose LiDAR map is brought forward.",
        "model": ("An update model (.joblib), which only the command line makes: sfe map train-update, on "
                  "landscapes flown twice."),
        "year": "The year to bring the map to; not before the landscape's LiDAR year.",
        "output": ("The structure raster to write. Empty: <workspace>\\maps\\<landscape>_<year>.tif, or the next "
                   "free name."),
        "extrapolation": ("Tick to confirm that you understand: the update model was trained on other landscapes, "
                          "so the map is an extrapolation, not validated in the field. The tool does not run "
                          "without it."),
    },
}
