# Structure from Embeddings: the toolbox for ArcGIS Pro

This folder holds the toolbox, `structure-from-embeddings.pyt`, with the
files it imports from beside it (`sfe_tools\`, `sfe_runner.py`,
`sfe_edge.py`): keep the
folder together and add the `.pyt` in ArcGIS Pro (Catalog pane, Toolboxes,
Add Toolbox). It reads "Structure from Embeddings" in the Catalog pane; its
alias is `sfe`, so a script calls a tool as `arcpy.SettingsAndCheck_sfe(...)`
(call the tools by keyword). The experiments of the research run on the
command line (`sfe evaluate ...`), not in the toolbox.

ArcGIS Pro asks "Allow this toolbox code to run?" the first time: answer Yes.

For a first map, follow [docs/TOOLBOX_QUICKSTART.md](../../docs/TOOLBOX_QUICKSTART.md).
Every parameter has a help text in its dialog (the information icon beside
it); this page describes each tool: what it needs, what it writes, and what
appears in the map.

| Toolset | Tools |
| --- | --- |
| 0 Setup | **0.1 Check Settings**, **0.2 Manage Accounts** |
| 1 Study area and LiDAR | **1.1 Plan a Study Area**, **1.2 Propose LiDAR Landscapes**, **1.3 Add Local Point Clouds**, **1.4 Build LiDAR Landscapes** |
| 2 Models | **2.1 Train a Model**, **2.2 Test a Model on Unseen Landscapes** |
| 3 Maps | **3.1 Make Structure Map**, **3.2 Make Forest-Type Mapping Table**, **3.3 Make Structural Fire Hazard Map**, **3.4 Classify Hazard from Structure Raster**, **3.5 Draw Map Sheet**, **3.6 Update an Old LiDAR Map (Advanced)** |

The path of a first map is 0.1, (0.2), 1.1, 1.2, 1.4, 2.1, 3.2 and 3.3: the
tools of 1 build the LiDAR landscapes a model learns from, 2.1 trains it,
and 3.3 maps a study area with it. The study area needs no LiDAR of its own.

## How every tool runs

- **In the package's environment.** Each tool runs package commands in the
  Python environment chosen in 0.1, never in ArcGIS Pro's, and shows their
  messages as they come; the closing messages give a summary of at most six
  lines, the warnings, the limits of the product ("Limits of this map:",
  "Limits of this model:" after 2.1 and 2.2) and the log.
- **Dialogs.** A dialog checks its values before anything runs (a layer
  without a coordinate system, an output that exists, a table the package
  would refuse) and starts no process: its lists (years, providers,
  landscapes, models) come from the caches 0.1 writes, and it says when they
  are more than 7 days old. Until 0.1 has run, every tool says "Run 0.1
  Check Settings first."
- **Study areas and layers.** The features in use of a layer (its selection
  and definition query) are what a tool uses; it says "1 of n features
  used". A GeoPackage layer's `main.` (`main.lousa`) is left out of the
  names a tool derives from it. Outputs are files in folders (`.gpkg`,
  `.tif`, `.csv`, `.pdf`), not geodatabases; a default output takes the next
  free name (`_2`, `_3`) and follows the study area while it is left as the
  dialog filled it.
- **Cancel and resume.** Cancel stops a command at its next safe point
  (within about 15 seconds); running the tool again with the same values
  resumes it. Allowing geoprocessing to overwrite outputs starts it again.
  A rerun replaces the layers of its outputs in the map: the tools of 3
  remove them before the run, as ArcGIS Pro holds a raster it draws open
  and Windows then refuses to replace it. An output held by another program
  is an input problem that names the file. A layer a tool adds goes on top
  of the map; one whose name the map holds already is numbered ("(2)").
  ArcGIS Pro adds no raw copy of a raster output: the tools add their own
  layers, styled.
- **The run folder.** Beside each output, `<output>_run` holds the request,
  `run.log` (every line), the progress, the JSON result of each command and
  `summary.json`; the echoed command lines reproduce the run in a terminal.

## 0.1 Check Settings

- **Needs:** the Python environment that `scripts\install.ps1` made (found by
  itself in `%LOCALAPPDATA%\structure-from-embeddings\venv`), a workspace
  folder (outside a synced folder, with room), the threads per process (1 on
  a shared machine), the device (auto, cpu or cuda), the disk reserve, whether
  downloaded point clouds are kept, and whether to test the connections.
- **Writes:** the settings (`toolbox.json` in
  `%LOCALAPPDATA%\structure-from-embeddings`) and the lists the dialogs read
  (`<workspace>\cache\lists`).
- **Shows:** every row of the machine check (Python, package and toolbox
  contract, extras, torch and the GPU, the family auto picks, workspace, free
  disk, synced folder, threads), each OK or with its fix. Nothing is added
  to the map. Run it first, and again after an install or an update.

Install the environment once, outside ArcGIS Pro, with
[uv](https://docs.astral.sh/uv/):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1            # -Device cuda for a GPU
```

It creates `%LOCALAPPDATA%\structure-from-embeddings\venv` (or the folder
of `-Target`): torch in one pinned version, the packages of
`requirements-lock.txt` and the package. It checks that the package starts
and prints the `python.exe`. `-DryRun` prints the commands without running
them.

## 0.2 Manage Accounts

Only a provider that needs an account uses it (the Portuguese DGT survey; the
Spanish regional surveys need none).

- **Needs:** an action (Show state, Save and test, Test or Remove), the
  provider, and for Save and test the user name and password the provider
  gave you.
- **Writes:** `accounts.ini` in `%LOCALAPPDATA%\structure-from-embeddings`,
  one section per provider, the password encrypted for your Windows user;
  nothing in the workspace, the project or the map. The password is never
  shown, logged or put on a command line.
- **Shows:** the state of each account: no account needed, missing, saved but
  not tested, accepted, refused (with the HTTP code) or unreachable. A test
  makes one request (the login and a search for one item) and downloads
  nothing. A DGT account kept in the old `credentials.toml` is imported at
  its first use.

## 1.1 Plan a Study Area

- **Needs:** a polygon study area, one or more years (the latest embedding
  year by default); in Advanced, a grid coordinate system.
- **Writes:** a plan GeoPackage (`<workspace>\plans\<layer>_plan.gpkg` by
  default) with the layers `parts` (provider, survey, years, share, km²),
  `tiles` (name, provider, survey, year, MB) and `uncovered`.
- **In the map:** "<layer> LiDAR providers" and "<layer> LiDAR tiles".
- **Shows:** the area and its cells, the grid coordinate system (that of the
  provider with the largest share, else the UTM zone), the providers with
  their shares and years, the LiDAR a download would take, the embedding
  years and the disk of a structure map. Nothing is downloaded. A share no
  provider covers is a warning only: maps need no LiDAR inside the area.

## 1.2 Propose LiDAR Landscapes

- **Needs:** a polygon study area, the number of landscapes (3-100, 12 by
  default) and their side (0.4-5 km, a multiple of 0.04 km, 2 by default);
  under Forest filter (optional), a forest layer with its field and mapping
  table and the least forest share (0.5); in Advanced, the seed.
- **Writes:** a GeoPackage of squares (`<workspace>\proposals\<layer>_proposed.gpkg`
  by default): squares on the 40 m grid, each wholly inside the area and
  inside one provider's survey, at least 1 km apart and 1 km from the
  landscapes of the workspace (which 1.4 would refuse or flag), drawn at
  random with the seed; with a forest layer, only squares with enough
  forest. The download estimate counts every tile a square meets. They are
  named after your layer (`Serra da Lousã` gives `serra_da_lous_01`, ...),
  so the landscapes of two study areas never share a name.
- **In the map:** "<layer> proposed landscapes", to edit before 1.4.
- Nothing is downloaded. "No survey covers a full square of 2 km" when none
  fits; a warning when fewer fit than asked.

## 1.3 Add Local Point Clouds

- **Needs:** a folder of `.las`, `.laz` or `.copc.laz` files, a provider name
  (filled from the folder's name), whether to include subfolders; when the
  file headers lack them, the coordinate system and the year; in Advanced,
  the ground and excluded classes (2; 7,18).
- **Writes:** `<workspace>\providers\local-<name>.yaml` and its footprints,
  one per file from its header. The files are read in place and never
  changed or deleted; a local provider serves its footprints before any
  other.
- **In the map:** "local-<name> footprints".
- Files without a coordinate system, geographic files and GPS week time
  without a year are refused with what to give; footprints that overlap by
  more than 10 % are a warning.

## 1.4 Build LiDAR Landscapes

- **Needs:** a polygon layer of landscapes (1-200 features of 0.25-25 km²,
  the squares of 1.2 or your own), the name field (`name`, as 1.2 writes
  it), the provider (auto, or one of the list) and its survey (latest, or one
  of the chosen provider's surveys), whether to keep the downloaded point
  clouds (the setting of 0.1 by default), and whether to allow downloads
  above 20 GB; the account of 0.2 for a provider that needs one.
- **Writes:** for each landscape, `<workspace>\landscapes\<name>\table_40m.csv`
  (the LiDAR targets and the embeddings of the landscape's year on 40 m
  cells), `build.json` (provider, survey, tiles and their sha256, year and
  months, points, cells, the rule) and the kept products, whether or not the
  point clouds are kept: the 2 m terrain and surface (`mdt_2m.tif`,
  `mds_2m.tif`), the rasters of returns, intensity and 1 m height, the
  extraction of the 10 m cells (`targets\points_10m.npz`, height histograms
  and the other attributes of the points) and the embeddings at 10 m
  (`embeddings_10m.npz`), about 7 MB per km² (docs\DATA.md, kept
  products); the tool builds the 40 m tables alone (`--cell-sizes 40`);
  `<workspace>\landscapes.yaml`, the workspace's landscapes.
- **In the map:** "LiDAR landscapes", the status of every landscape.
- A polygon that crosses providers or surveys becomes one landscape per
  piece; the download and the disk are checked before the first byte; the
  targets are gridded from the points by one rule (the mean of the ground
  returns and the highest first return per 2 m pixel); the downloads are
  released unless kept. **Rerun to resume:** built landscapes are kept,
  gridded blocks are reused and a stopped download resumes; overwriting does
  not rebuild a landscape (delete its folder for that). A landscape built
  under an earlier gridding rule of the package is gridded again, its point
  clouds downloaded again if they were released; the messages say so and
  why, and where its earlier table is kept (`table_40m_legacy.csv` in its
  folder, never overwritten).
- **Errors:** "No tile of {provider} covers {name}", "31.0 GB to download is
  above the 20 GB budget" (tick Allow), "Disk: 14.2 GB needed on E:", "No
  account for pt-dgt: run 0.2 Manage Accounts"; a LiDAR year without
  embeddings skips its landscape with a warning. A provider that gives no
  tile sizes is a warning: the budget and the disk check count only the
  tiles of known size.

## 2.1 Train a Model

- **Needs:** the training landscapes (every built landscape, by default),
  the model family (auto: mlp with a GPU and torch, else hgb; also ridge,
  rf, knn, net and the optional lgbm, xgb, tabm and temporal, which say
  what to install when it is missing), the typology (own: six types fitted on the
  landscapes; project: the shipped six; file: those of an earlier model, so
  that the types of two models compare), whether to run the unseen-landscape
  test (on); under Forest layer (optional), a forest layer with its field
  and table, for the hazard part of the test and the forest-type inputs;
  under Context inputs (optional), what the model reads beside the
  embeddings (study: the five inputs of the model the study retained, with
  the temporal family), the burned areas with their year field and the
  terrain model (empty: the Copernicus DEM GLO-30); in Advanced, the model
  settings (`name=value; ...`).
- **Writes:** a model folder (`<workspace>\models\<family>_<date>.sfemodel`
  by default): `model.json`, the estimator, `typology.json`, `test.json`
  (when tested), the card (`card.md`, `card.json`) and a manifest.
- **Shows:** the card summary: the family and how it was chosen, the
  landscapes and cells, the typology, and the test ranges or "untested".
  Nothing is added to the map.
- The test predicts each landscape with a model trained on the others
  (without their cells within 500 m of it: a neighbouring landscape still
  trains with its far cells); it informs and never blocks. With fewer than 3
  landscapes the model is trained and untested; below 8 the dialog warns
  that the ranges will be wide. A training that stopped is resumed under the
  same name; a folder that holds a model needs overwriting.

## 2.2 Test a Model on Unseen Landscapes

- **Needs:** a model folder (the newest by default; Browse for another);
  under Forest layer (optional), a forest layer with its field and table,
  for the hazard part of the test and the forest-type inputs; under Context
  inputs (optional), the burned areas and the terrain model a model with
  context inputs was trained with (a model folder names its sources without
  the folders of the computer that trained it; the Copernicus DEM needs
  nothing).
- **Writes:** `test.json`, the card and a manifest into the model folder.
  Nothing is added to the map.

## 3.1 Make Structure Map

- **Needs:** a polygon study area, a year (from the year list), a model (a
  model folder of 2.1, the newest by default, or a `.joblib` file of an
  earlier version); for a model with context inputs, under Context inputs,
  the forest layer, the burned areas and the terrain model it was trained
  with; in Advanced, the grid coordinate system.
- **Writes:** the structure raster (`<workspace>\maps\<layer>_<year>_structure.tif`
  by default), a GeoTIFF with the bands `cover`, `height`, `shrub` and
  `stype`; the types raster `<name>_types.tif` with the types' colours and
  names; the record `<name>.json` and a manifest.
- **In the map:** "<layer> <year> cover" (stretched 0-1), "... height" (0-30
  m) and "... type" (the types named by the model's typology).
- The area is mapped one 10 km tile at a time, so an area of any size needs
  the memory of one tile (about 2.3 GB), checked with the disk before
  anything is read. A cancel stops at the next tile; a rerun resumes. The
  embeddings read are kept in `<workspace>\cache\embeddings`, and a later map
  of the same cells and year reads none of them again. A source of
  embeddings missing on part of the area is named, and its cells are no data.

## 3.2 Make Forest-Type Mapping Table

- **Needs:** a forest layer, the field that names its forest types (text or
  integer), and optionally a study area that limits the values listed.
- **Writes:** a CSV (`<workspace>\mappings\<layer>_<field>.csv` by default),
  one row per value with its area in hectares, largest first:
  `value,area_ha,hazard_type,label`. `hazard_type` is pre-filled where a
  ready-made table declares the field (COS 2025: `cos25v1_n4_c`); the
  comments at its top list the hazard types allowed. Nothing is added to the
  map.
- Fill `hazard_type` with one of those types or `none`, and save the file as
  "CSV UTF-8". Written again over an existing table, it keeps the hazard
  types already filled for the values still listed.

## 3.3 Make Structural Fire Hazard Map

- **Needs:** a polygon study area, a year, a model (as 3.1), a forest layer
  with its field and the filled table of 3.2 (with COS 2025, leave the field
  and table empty: the package takes the field and its ready-made table), and
  whether to draw the map sheet (on); in Advanced, the cover threshold (0.5)
  and the height threshold (8 m), tested from 0.4 to 0.6 and from 6 to 10 m,
  and the grid coordinate system.
- **Writes:** the hazard raster (`<workspace>\maps\<layer>_<year>_hazard.tif`
  by default: 0 not assessed, 1-4 the hazard groups, 255 no data), the
  structure raster beside it (`<name>_structure.tif`), their records, and the
  sheet (`<name>_sheet.pdf` and `.png`).
- **In the map:** "<layer> <year> structural fire hazard" with its five
  classes named in their colours, and the cover and height of the structure
  map, hidden.
- The structure map is made as 3.1 makes it; each cell then takes the
  forest type that covers most of its 10 m pixels, and a cell with no pixel
  in a forest polygon is no data. A sheet that fails or is
  cancelled leaves the maps finished: the tool ends with a warning to run
  3.5 on the hazard raster.

## 3.4 Classify Hazard from Structure Raster

- **Needs:** a structure raster with its record (from 3.1 or 3.6), and the
  forest layer, table, sheet and thresholds as in 3.3.
- **Writes:** the hazard raster (`<workspace>\maps\<structure>_hazard.tif` by
  default), its record and the sheet.
- **In the map:** "<area> <year> structural fire hazard", the area and year
  taken from the structure raster's record (the study area as you wrote it,
  or the landscape of a map of 3.6). The hazard map of an updated map carries
  the update line in its limits.

## 3.5 Draw Map Sheet

- **Needs:** a hazard or structure raster with its record (from 3.1, 3.3 or
  3.4), a title (filled from the record: "Structural fire hazard, <area>,
  <year>", at most 80 characters) and the output PDF (`<name>_sheet.pdf`
  beside the raster by default, or the next free name, `<name>_sheet_2.pdf`,
  when 3.3 or 3.4 drew that sheet).
- **Writes:** the sheet as PDF and PNG, one A4 landscape page: the map (the
  hazard classes, or the structure types) with the study area, a scale bar
  and a north arrow; the legend with the area of each class in ha and %; the
  inputs; the limits of the map, the model's test among them; and the
  sources with their licences as the records state them. Nothing is added to
  the map.

## 3.6 Update an Old LiDAR Map (Advanced)

- **Needs:** a built landscape (from the list), an update model (a `.joblib`
  that only the command line makes: `sfe map train-update`, on landscapes
  flown twice), a year not before the landscape's LiDAR year, and the tick
  **I understand this is an extrapolation**.
- **Writes:** the structure raster (`<workspace>\maps\<landscape>_<year>.tif`
  by default) with the bands `cover`, `height` and `shrub`, on the
  landscape's grid, and its record: the survey and map years, the update
  model's pairs and their intervals, whether this interval lies outside
  theirs (`extrapolation`), the model's unseen-pair test or that it has
  none (and why, when its training could not test it: `untested_reason`),
  and the limits.
- **In the map:** "<landscape> <year> cover" and "... height". An updated
  map has no structure types, so 3.5 draws no sheet of it; 3.4 makes its
  hazard map, whose sheet 3.5 draws.

## For developers

**Files.** The `.pyt` makes one tool class per entry of the registry and is,
with `sfe_edge.py` (messages, the progressor, cancel, the export of the
user's features, layers in the map), the only file that imports ArcPy.
`sfe_tools\` (standard library only) holds the tools as data
(`registry.py`: labels, toolsets, descriptions, parameters), the help of
every parameter (`parameter_help.py`) and the writer of the help files
(`metadata.py`), the records, titles and layer names of the products
(`products.py`), the command lines and run folders (`command_lines.py`), the
dialog defaults and list caches (`dialogs.py`), the reading of a mapping
table (`tables.py`) and the validation (`checks.py`). `sfe_runner.py`
(standard library only) reads the settings, builds the child's environment,
starts the commands, streams their lines and events, cancels and kills the
process tree, and writes `run.log` and `summary.json`. The toolbox never
imports the package: the command line is the only contract
(`sfe config check --toolbox-contract 1`).

**Help files.** The help ArcGIS Pro shows comes from the `.pyt.xml` files
beside the toolbox. They are not in the repository: the toolbox writes them
from the registry when Pro opens it (`sfe_tools.write_help`), and
`python scripts/toolbox_help.py` writes them without Pro. They are written
as Pro writes them (tabs, CRLF), so a file Pro has rewritten (with its date
stamp and the values of your lists) is not written again.

**The command lines each tool runs**, as `<python> -m
structure_from_embeddings.cli --run-dir=<run> --progress=events
--threads=<n> <command>`, each with `--json-out` in the run folder:

| Tool | Commands |
| --- | --- |
| 0.1 | `config set`, `config check --toolbox-contract 1 [--online]`, `data years`, `data providers list`, `map models` and, once 1.4 has made the workspace registry, `data landscapes` |
| 0.2 | `config accounts list`, `set P --user U` then `test P`, `test P` or `remove P`; the password reaches `set` in its environment only (`SFE_SECRET`) |
| 1.1 | `data plan --aoi <run>\aoi.gpkg --years Y,... [--crs EPSG:n] --output P` |
| 1.2 | `data propose --aoi <run>\aoi.gpkg --n N --size-km S --seed K --prefix <layer> [--forest F --forest-field C --forest-table T --min-forest M] --registry W\landscapes.yaml --data-root W\landscapes --output O` |
| 1.3 | `data providers add-local NAME --folder D [--recursive] [--crs EPSG:n] [--year Y] --ground G --exclude X`, then `data providers list` |
| 1.4 | `data add --aoi <run>\aoi.gpkg --name-field F --provider P --survey S --registry W\landscapes.yaml`, `data build --registry ... --data-root W\landscapes --names-from <run>\add.json --max-download-gb 20 [--allow-above-budget] --keep-point-clouds\|--no-keep-point-clouds`, `data landscapes` |
| 2.1 | `map train --registry ... --data-root ... --train-on A,B --model F [--params ...] --typology T --test unseen\|none [--forest ...] --output M`, then `map models` |
| 2.2 | `map test --model-file M --registry ... --data-root ... [--forest ...]`, then `map models` |
| 3.1 | `map predict --aoi <run>\aoi.gpkg --year Y --model-file M --output O [--crs EPSG:n]` |
| 3.2 | `map forest-table --forest F [--forest-layer L] --forest-field C [--aoi <run>\aoi.gpkg] --output T` |
| 3.3 | `map predict ... --output <name>_structure.tif`, `map hazard --structure <name>_structure.tif --forest F [--forest-field C] [--forest-table T] --cover-cut c --height-cut h --output O`, `figures map-sheet --map O --title "..." --output <name>_sheet.pdf` |
| 3.4 | `map hazard --structure S ...` and `figures map-sheet` as in 3.3 |
| 3.5 | `figures map-sheet --map R --title "..." --output S` |
| 3.6 | `map update NAME --year Y --model-file U --output O --registry ... --data-root ...` |

Overwriting adds `--force` (but in 1.4, where a rerun resumes); a study area
is exported to `<run>\aoi.gpkg` into a layer named after the user's, which
records the user's spelling as its identifier; a forest layer that is a file
without a selection or a definition query is passed by path, else its
features in use are exported to `<run>\forest.gpkg`.

**Tests.** `tests/test_arcgis_toolbox.py` checks every flag a tool sends (and
the root options) against the command's `--help`, the labels, the order and
categories of the parameters, the descriptions and where ArcPy is used;
`tests/test_arcgis_help.py` the help; `tests/test_arcgis_runner.py` runs the
runner on fake children (events, heartbeat, "Still running", a cancel
obeyed, a child and its grandchild killed); `tests/test_arcgis_lidar_tools.py`,
`tests/test_arcgis_landscape_tools.py`, `tests/test_arcgis_products.py`,
`tests/test_arcgis_maps.py`, `tests/test_arcgis_update.py`,
`tests/cli/test_map_predict_area.py`, `tests/cli/test_config_commands.py` and
`tests/cli/test_model_commands.py` run the command lines of the tools end to
end. Every tool has run from a script in ArcGIS Pro 3.8.1's Python (the
toolbox imported with `arcpy.ImportToolbox`, its layers added to a project
opened from the script) and from its dialog inside the ArcGIS Pro 3.8.1
application: the dialogs, their help and validation, Pro's cancel button
(`arcpy.env.isCancelled`) and the resume after it, and the layers of a
rerun.
