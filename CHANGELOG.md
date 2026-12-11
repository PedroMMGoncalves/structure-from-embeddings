# Changelog

## 0.4.0 (2026-12-11)

### Added

- The model the study retained in the program: `sfe map train --model
  temporal --inputs study` trains the temporal network over the yearly
  embeddings, with the neighbourhood, the forest type, the fire history and
  the terrain beside the embeddings, as a model folder; `sfe map test` tests
  it and `sfe map predict --aoi` maps it, reading the same inputs for each
  tile. The terrain of training and maps comes from one DEM, the Copernicus
  DEM GLO-30 unless `--dem` gives another; the burned areas from `--burned`
  (a layer with a year field, or the ICNF folder); the forest types from
  the forest layer of `--forest`. The other families take the same context
  inputs without the yearly block. [METHOD.md](docs/METHOD.md) lists where
  the program differs from the study.
- Toolbox: 2.1 Train a Model asks for the context inputs, the burned areas
  and the terrain model; 2.2, 3.1 and 3.3 take the forest layer, the burned
  areas and the terrain model that a model with context inputs reads.

### Changed

- A model folder records no absolute path of the computer that trained it:
  `model.json`, `test.json`, the card and the manifests in it name a file of
  the package by its place in the package and any other file by its name,
  beside the sha256 they already kept. The run folder keeps the full paths.
  A model with context inputs is therefore given its sources again
  (`--forest`, `--burned`, a `--dem` file) by `sfe map test` and `sfe map
  predict`; the Copernicus DEM and the tables of the package need nothing.
  A forest-type table other than the one the model was trained with (by
  its sha256) gives a warning.

## 0.3.0 (2026-12-10)

The licence changes from Apache-2.0 to the GNU General Public License,
version 3 or later (GPL-3.0-or-later); earlier releases keep the licence
they were published under.

The project narrows to one question: can frozen Earth-observation embeddings
predict LiDAR-measured canopy structure in a landscape not used in training,
and do they beat the official land-cover map?

Commands are named as in this release, grouped under `sfe data`,
`sfe evaluate`, `sfe map`, `sfe figures` and `sfe config` (#57). The
development snapshots of 0.3.0 used flat names; "Command names in
development snapshots" at the end of this section gives the new path of
each, and [docs/CLI.md](docs/CLI.md) every command, option and default.

### Highlights

- **A user guide** in pages ([docs/wiki](docs/wiki/Home.md)), from the installation to a first map and to
  reading its test; the licences and attributions of every data source, with references, in
  [docs/CREDITS.md](docs/CREDITS.md).
- **A toolbox for ArcGIS Pro** (`shells/arcgis/structure-from-embeddings.pyt`,
  "Structure from Embeddings", alias `sfe`): fourteen numbered tools from
  0.1 Check Settings to 3.6 Update an Old LiDAR Map, each with a help text on
  every parameter, running the package in its own environment with
  progress, cancel and resume; a quick start in
  [docs/TOOLBOX_QUICKSTART.md](docs/TOOLBOX_QUICKSTART.md).
- **Maps of any study area and year**: structure (cover, height, shrub
  layer, six types) and structural fire hazard from a polygon, mapped in
  tiles of 10 km, with the forest types of any polygon layer and a mapping
  table (`sfe map predict --aoi`, `sfe map forest-table`, `sfe map hazard`).
- **A one-page map sheet** for each map (`sfe figures map-sheet`): legend
  with areas, inputs, the model's test, the limits and the sources.
- **LiDAR providers and accounts**: a registry of the providers that publish
  LiDAR (the Portuguese national survey, Spanish regional surveys, your own
  folders of point clouds), planning, proposing and building landscapes of a
  study area (`sfe data plan`, `propose`, `add --aoi`, `build`), and one
  encrypted account per provider (`sfe config accounts`).
- **Model folders and a model registry**: eleven model families,
  `auto` choosing for the machine, a typology and an unseen-landscape test
  recorded with each model (`sfe map train`, `test`, `models`).
- **The renamed package** `structure_from_embeddings` and its command `sfe`,
  grouped commands, the licence GPL-3.0-or-later.

### Added

- A release workflow (`.github/workflows/release.yml`, on a tag `v*`):
  builds the wheel and the sdist, checks them with
  `scripts/check_release.py` (one version in package, wheel, sdist,
  `CITATION.cff` and tag; `LICENSE` and `NOTICE` in the wheel; nothing but
  the package in it and at most 5 MB; no file of `outputs` in the sdist),
  installs the wheel in a clean environment, runs `sfe --help`,
  `sfe config init` and the unit tests against the installed package, and
  attaches both files to a GitHub release; the checklist is in
  [docs/RELEASING.md](docs/RELEASING.md) (#12).
- Tests of the drivers of `sfe evaluate spatial` and
  `sfe evaluate trajectory` (`run_spatial`, `run_trajectory`), the two
  public functions of the scientific core that no test ran (#61).
- `catalog.alphaearth.tile_counts`: the AlphaEarth COGs of each year and UTM
  zone of an area, from the bucket listings, without opening a COG (#5).
  Live tests (`SFE_RUN_LIVE=1`) read a 200 m box of AlphaEarth (64 bands in
  [-1, 1], no NoData inland) and count the COGs of 2017-2025: 437 a year in
  zone 29N on 9 December 2026 ([docs/DATA.md](docs/DATA.md)).
- `sfe evaluate hazard-heads prepare | fit | report | confirm | intervals`
  with `structure_from_embeddings.experiments.hazard_heads` (#97): the
  battery of hazard heads for groups 3 and 4 (reference trees, tree
  variants, the network on the frozen embeddings with context, trajectory
  and the full reserve, the confirmation on 100 held-out reserve landscapes
  and landscape-block intervals), moved from scratch scripts into the
  package with the same seeds and settings. The variants are a YAML file;
  the data roots (several allowed), the reference root and the yearly root
  come from the new `[hazard_heads]` table of `settings.toml` or from the
  options, never from the code (`base.settings.load_section`). Before each
  fit a worker waits for the memory the variant needs
  (`base.machine.free_memory_gib`), and claims a variant by folder so that
  several workers share one work folder; torch stays optional and the tree
  variants run without it. How to rerun the tables:
  [docs/HAZARD.md](docs/HAZARD.md#hazard-heads-rerunning-the-tables).
  Also: the predictor blocks `ae`, `te`, `s2`, `chm`, `s2ctx` and
  `trajpast`; the Sentinel-2 and ETH height join and its table builder
  (`build-baselines`); the transfer test (`transfer`, base `t_`), which
  refuses a training that holds a landscape of the transfer regions unless
  the run is diagnostic, with the diagnostic Navarra base `bn_` of #106;
  extra folders of base files (`base_folders`).
  Then: the trajectory up to the survey year (`trajpast`, the trajectory
  of the retained head; `traj` let the year after the survey in and is
  superseded), the temporal head of #103 (`seq` step, kind `temporal`),
  the targeted landscapes of #104 (`configs/landscapes_pool_targeted.yaml`,
  its rule in docs/DATA.md, the bases `tg_` and `bt_`), the comparison of
  seed means with paired intervals (`compare`), several yearly roots, and
  `yearly-embeddings` (the yearly 10 m embeddings of the landscapes,
  `data.yearly_grids`). `data.landcover.build_reference` takes a
  destination folder.
  Then the retained model: the temporal head on the base `ct_` (`c_`
  followed by the targeted landscapes; steps `seq-full`, `targeted-seq`
  and `ct`, variants `temporal_final_full`, `c_temporal*` and
  `ct_temporal*`); a confirmation of the temporal head (`holdout`); the
  nested reserve subsets and the held-out landscapes drawn from the random
  reserve only (the targeted landscapes never held out); further pairs of
  rows in the interval tables (`intervals_<table>_pairs.csv`);
  `base_folders` read in order, the fastest disk first; several reference
  roots; and the late reserve landscapes (`reserve_late`: built after the
  fixed order was drawn, trained on in the full bases, never in the order).
- `sfe data burned` (`structure_from_embeddings.data.burned`): the share of
  each 40 m cell burned in each ICNF year or period (`burned_40m.csv`),
  restored from the code removed earlier in 0.3.0, with the same computation
  (a kept table of the reserve and one of the targeted landscapes are
  reproduced byte for byte). It was removed in 0.3.0 because its only
  reader, the fire-susceptibility test, was removed; it returns because the
  fire history of the hazard heads reads it, as a predictor of years before
  the survey, not as a target of where fires occur. The layers are read from
  `--layers` (default `<data-root>/raw/icnf_areas_ardidas`); their download
  is not restored. `build_burned` takes a destination folder as
  `build_reference` does; the table is a side table of `data.tables`, set
  aside when the main table is built on another grid. `sfe build-burned`
  now names `sfe data burned`.
- The map sheet of a test landscape, the default map layout (#107):
  `sfe figures map-sheet --predictions FILE --landscape NAME` draws, from a
  file of per-cell predictions of any head (by `cell_id`, or by row of
  `--cells-meta`, the base meta of the hazard heads) and the landscape's
  tables from the configured data roots, the predicted hazard groups half
  transparent over a multidirectional hillshade of the 2 m terrain model
  (A), the LiDAR groups (B), the under- and over-predicted cells (C), a
  graticule in degrees and minutes, the legend of the four groups of
  Fernandes (2009) and "not forest", a scale bar, a north arrow, a locator
  of the land part that holds the landscape with the landscapes of the
  predictions, two tables per LiDAR group (the landscape and every
  landscape of the predictions: share of forest, predicted right, under-,
  over-predicted; `experiments.hazard_heads.measures.group_table`, equal on
  the same cells to the hazard-head measures) and a note built from the
  run record (`hat_<name>.json` or `manifest.json`), in plain words (the
  variant name in the manifest only). A landscape without
  forest types gets the four structure classes; forest cells without a
  prediction are drawn as such and counted in the note; without a terrain
  model the map is drawn without relief and the manifest warns. Styling in
  one place (`figures.map_frame`); the outlines of the locator from
  `--basemap` or the new `[figures] basemap` setting.
- `sfe data baselines --height-map-cache`; an ETH height-map tile that the
  server answers with an empty or unreadable file is no longer kept in the
  cache, and its cells get no height-map value instead of failing the
  landscape.
- Landscape registry (`configs/landscapes.yaml`) with twenty-five landscapes
  in mainland Portugal, several of them recently burned.
- `sfe data build`: one resumable command from a WGS84 box to an analysis
  table (terrain mosaics, canopy-height cells, return counts by height layer,
  AlphaEarth and TESSERA averaged per cell). Point-cloud tiles are deleted
  after counting unless `--keep-point-clouds` is given.
- Structure targets that keep ground returns: canopy cover from first
  returns, occlusion-corrected layer densities, shrub-layer density and
  structure types.
- `sfe evaluate structure` with seven experiments: `within`, `unseen`,
  `curve`, `sources`, `landcover`, `baselines` and `layers`. Unseen-landscape
  scores carry block-bootstrap intervals and are also reported by height
  class.
- `sfe data baselines`: a Sentinel-2 yearly summary and the ETH 2020 global
  canopy-height map on the analysis grid.
- `sfe map predict`: a four-band GeoTIFF of cover, height, shrub layer and
  structure type for any WGS84 box and year, with a JSON sidecar.
- Landscapes from LAS/LAZ files already on disk (`source: local`), in any
  projected CRS, with terrain and surface models gridded from the points.
  This is the route for surveys that cannot be downloaded by script.
- Landscapes from a published list of direct tile links (`source: index`),
  with four landscapes in Castilla y León, Spain, registered in
  `configs/landscapes_spain.yaml`.
- A `transfer` experiment with test-only landscapes: train on the others,
  predict those, without changing the structure types or any other score.
  Several registries can be merged with repeated `--registry`.
- `sfe data add` registers a new landscape, refusing duplicate names and
  boxes that overlap an existing one. With `--laz-dir` it registers point
  clouds on disk and reads the box and CRS from the files.
- `sfe map train` saves a trained model and `sfe map predict --model-file`
  reuses it. `sfe map predict` also writes the structure types as an 8-bit
  raster with its own colours and class names.
- `test_only: true` in the registry keeps a landscape out of every training
  set; the transfer experiment scores it.
- `requirements-lock.txt`; type checking and Python 3.13 in CI; a weekly CI run
  with the latest release of every dependency.
- `--jobs` runs the model fits of `sfe evaluate structure` in parallel
  worker processes; the scores do not depend on it. The learning curve fits
  the linear probe from per-landscape sums, which makes thousands of fits
  take seconds.
- Eight test-only landscapes on La Palma and La Gomera
  (`configs/landscapes_canarias.yaml`), from hand-downloaded PNOA tiles.
- `sfe data features` and the `features` experiment: within-cell spread,
  neighbourhood means and the multi-year mean of the embeddings.
- The `reliability` experiment (disagreement of bootstrap models against
  error) and the `classes` experiment (six types against three cover groups,
  overall and on the cells the classifier is most confident about).
- `sfe data sample` draws random landscapes under fixed rules into a
  registry of `pool` landscapes, which only train; the `scaling` experiment
  scores growing random subsets of the pool on a fixed panel. Pools are
  drawn in Portugal (200), Castilla y León (100), Navarra (50), Catalunya
  (50) and País Vasco (40), with tile lists in `configs/indexes/`, and on La
  Palma (23) and La Gomera (5) from the local tile folders, all with seed
  2027; later draws with seeds 2028 to 2030 add 532 boxes, with no
  documented result yet. `--box-size` draws smaller boxes, for small
  islands.
- `sfe data yearly` reads AlphaEarth and TESSERA for every year of a range
  into `yearly_40m.parquet`; `sfe evaluate trajectory` scores an old LiDAR
  map kept current with yearly embeddings on landscapes flown twice, against
  the age of the embeddings; `--neural` adds a temporal transformer and a
  network on the stacked years (extra `nn`, torch). Run on the Navarra
  2017/2024 pairs with `--pair-suffix _2017 --years 2017-2024 --neural`.
- `sfe evaluate spatial`: a CNN on the embedding grid (15 × 15 cells)
  against a one-cell network and trees, each landscape held out in turn.
- `sfe data covariates` (CHELSA climate, SoilGrids topsoil, LiDAR terrain
  per cell) and `sfe evaluate attribution`, which relates the common model's
  block errors to vegetation, climate, soil, terrain and distance to the
  training data.
- `sfe map train-update` and `sfe map update`: train the update strategy on
  landscapes flown twice, then bring a landscape flown once forward to a
  later year with that year's embeddings (GeoTIFF of cover, height and shrub
  layer, JSON sidecar with survey year, embedding year, training pairs and
  whether the interval is an extrapolation). An update model without a model
  for each of cover, height and shrub layer is refused before any table is
  read (exit 3).
- `sfe map hazard`: the structural fire hazard map of a structure map
  written by `sfe map predict` or `sfe map update`. Each cell takes the
  dominant COS 2025 level-4 class (the rule of `sfe data reference`, by
  `data.landcover.dominant_classes`), its forest type and the group of
  Fernandes (2009) of its predicted cover and height, at `--cover-cut` and
  `--height-cut` (0.5 and 8 m); cells outside the COS forest classes are
  class 0. The output is a one-band GeoTIFF with a colour table and the class
  names, a JSON sidecar (warning, inputs, thresholds, rule, cells per class
  and forest type) and a manifest. A structure map in another CRS than the
  COS map (EPSG:3763), without a CRS, without bands named `cover` and
  `height`, rotated, or with cells that are not a multiple of 10 m is refused
  (exit 2), and thresholds out of range before any file is read
  ([docs/HAZARD.md](docs/HAZARD.md#hazard-maps)). The package description's
  "structural fire hazard maps" are these.
- `sfe figures` draws one PNG from saved runs and maps, each input named on
  the command line: `curve`, `layers` and `prediction` (the figures of
  `sfe evaluate structure` and `sfe map predict`); `scaling` (cover error,
  height error and structure type against random training landscapes, one
  line per region, with reference runs as diamonds); `scaling-regions` (at
  most three pools), `map-age`, `attribution` and `model-heads`, the EGU
  poster figures, with the counts in their titles taken from the tables;
  `landscape-maps` (LiDAR beside a model's held-out prediction in one
  landscape, from the cells of an `sfe evaluate structure --save-cells` run,
  by default for the run's own map model); `study-area` (each group of
  landscapes, from a registry or a run's cells, as squares on an equal-area
  map, with an optional basemap and labels); `hazard-maps` and
  `hazard-landscapes` (the hazard groups of one landscape from LiDAR,
  embeddings and the land-cover map, and the forest cells in the LiDAR group
  per landscape, from an `sfe evaluate hazard --test space` run); and
  `update-plane` and `update-maps` (the updated map against the old one per
  landscape, and the hazard classes of one landscape from the old and new
  LiDAR and the updated map, from `sfe evaluate hazard --test time` and
  `sfe evaluate update --save-cells` runs). Agreements in the titles are
  taken over the cells the tests score; the cell maps lie over a hillshade of
  the landscape's terrain model when it is built. Every subcommand takes
  `--output` (default `<paths.outputs>/figures/<name>.png`), the figures with
  a title `--title`; a missing input names the command that writes it
  (exit 3), and thresholds out of range are refused before any read (exit 2).
- `sfe evaluate structure --save-cells` writes the held-out predictions of
  every model for the unseen and transfer experiments (`cells.parquet`: one
  block per landscape and model, with the LiDAR values) and the structure
  types (`types.csv`); it needs one of those two experiments.
- A run manifest for every command that writes results: the seven
  `sfe evaluate` commands write `manifest.json` in their output folder, the
  five `sfe map` commands `<output stem>.manifest.json` beside their product,
  and `sfe data download-dgt` its own; each records the command, its
  arguments and command line, the hashes of inputs and outputs, the seeds,
  the models fitted, the fixed parameters, the package version, the git
  commit and whether the checkout had changes. A run that fails after its
  arguments are checked leaves an error manifest. Figures carry the package
  and the command in their PNG metadata ([docs/PROVENANCE.md](docs/PROVENANCE.md)).
- The trajectory test adds an MLP on the two flight years only, and the
  attribution reports errors relative to the block's height and cover.
- The `net` model kind (`structure_from_embeddings.methods.netmodel`, extra
  `nn`): the one-cell network of the spatial test, one network for cover,
  height, shrub layer and type, accepted wherever `ridge`, `trees` and `mlp`
  are. `sfe evaluate structure --max-train-cells 0` trains on every cell.
- The `calibration` experiment: is the type probability calibrated, and do
  90% bands for cover and height, fitted on other landscapes, hold 90% of
  the LiDAR values in an unseen landscape? `classes`, `calibration` and
  `scaling` use the single model given with `--models`, `net` included.
- `sfe map train --confidence N` stores 90% bands for cover and height with
  the model; `sfe map predict` then writes `cover_band`, `height_band` and
  `type_probability`.
- `sfe data fuels` and `sfe evaluate fuels`
  (`structure_from_embeddings.experiments.fuels`,
  `structure_from_embeddings.lidar.fuelstrata`): Prometheus fuel types 1–7
  per 40 m cell from the point clouds, by the LiDAR rules of
  García-Cimarras et al. (2023), in three readings of the strata
  (`vegetation`, the default; `all`; `first`), and a leave-one-landscape-out
  test of predicting them from the embeddings, also scored in four and
  three grouped classes, with a confusion table.
- `load_landscapes(float32=True)` halves the memory of large loads; the
  attribution run uses it.
- Tile lists with 1 km and 500 m tiles (`tile_km`), ICGC and geoEuskadi tile
  names, flight years read from folder names or from point GPS time, and
  tiles served over anonymous FTP.
- `paths.data` and `paths.temp` in the settings set the default data folder
  and the folder where parallel fits spill their tables.
- `sfe data reference`: the dominant COS 2025 level-4 class and the terrain
  of each cell, for Portuguese landscapes.
- `sfe evaluate structure --float32`.
- `sfe evaluate update --save-cells` writes the per-cell predictions of
  every strategy to `cells.parquet` (landscape, cell, old and new LiDAR
  values, one column per strategy and target), so that classes derived from
  cover and height can be scored cell by cell; `--targets` limits the
  targets scored (default cover, height and shrub layer).
- `sfe evaluate hazard` with `structure_from_embeddings.methods.hazard` and
  `structure_from_embeddings.experiments.hazard` (#56): the structural fire
  hazard groups of Fernandes (2009) from canopy cover, stand height and the
  COS 2025 forest type, and two tests. In space, each landscape is held out
  and the groups from the predicted structure are scored against the LiDAR
  groups, next to a land-cover baseline that gives each forest type its most
  common LiDAR structure; in time, the per-cell predictions of
  `sfe evaluate update --save-cells` are scored as mapped classes (one
  forest type plus a class outside forest), with an offset-corrected old map
  added as a strategy. Scores include kappa and its linearly weighted form,
  macro F1, per-group precision and recall, change precision, change F1 and
  the Matthews correlation, for nine threshold pairs, with intervals from
  bootstrap resamples of whole landscapes.
- The update test gains the strategy `lidar only`, a model given the old
  LiDAR structure alone (#59). It captures differences between the surveys
  that depend on the structure, which a mean offset does not, and is the
  control for the embeddings in `update`; `sfe evaluate hazard --test time`
  reports the paired differences between the two on the same cells.
- `sfe evaluate hazard --predictors` runs the space test with AlphaEarth
  alone, TESSERA alone or the Sentinel-2 yearly summary instead of both
  embeddings, on the same training cells (#60).
- `docs/RESULTS.md` documents the two controls from
  `outputs/update_navarra_lidar_only`, `outputs/hazard_time` and
  `outputs/hazard_space_*`. In time, the update is 1.3 points (0.7–1.9) of
  agreement above a model given the 2017 LiDAR alone and 16.8 points
  (12.0–21.5) on changed cells. In space, both embeddings are 2.0 points
  (0.8–3.8) above TESSERA alone and 5.6 points (3.8–7.4) above the
  Sentinel-2 summary; against AlphaEarth alone the 1.3 points (−0.1 to 2.4)
  include zero. Every set is at least 24.8 points above the land-cover
  baseline, so most of the 30.4-point gain of both embeddings over it comes
  from predicting structure with any of the four sets.
- `docs/CLI.md`, every command with its arguments, options, types and
  defaults, the exit codes and the old command names, generated from the
  command line by `scripts/cli_reference.py`; a test fails when it is not
  current. `docs/DATA.md`: the layout of the data root, the tables and the
  commands that write them, and the registries behind the documented
  results with their seeds.
- `sfe map predict --aoi` maps a study area: every feature of a polygon
  layer (GeoPackage, shapefile or file geodatabase, any CRS), repaired and
  united, laid on the 40 m lattice; the cells whose centre lies inside are
  predicted and the others are NoData. The grid CRS defaults to the grid CRS
  of the LiDAR provider with the largest share of the area (EPSG:3763 in
  mainland Portugal), else the UTM zone of the area (`--crs auto`, also
  accepted with `--bbox`). An area of any size is mapped in tiles of 10 km
  on the lattice of the grid CRS (see below); a year without embeddings is
  refused with the years available. The product
  carries its limits (fit to LiDAR, not validated in the field; no
  unseen-landscape test for a `.joblib` model) in the sidecar and the
  GeoTIFF tags.
- `sfe map hazard --forest LAYER --forest-field FIELD --forest-table CSV`
  takes the forest types from any polygon layer in any CRS through a table
  from its values to the hazard types (`value,hazard_type[,label]`), in
  UTF-8 text (from a spreadsheet: "CSV UTF-8"); a table in another encoding
  is refused with exit 2 and the way to save it. The
  COS 2025 table ships with the package and is used when the layer has its
  field, so `--forest cos2025v1.gpkg` alone gives the classes of `--cos`.
  Cells outside the study area or without a forest polygon are no data,
  values that are not forest types are class 0 and are reported with their
  hectares, and the sidecar and tags carry the five limits of the product.
- `--json-out` on `sfe map predict` and `sfe map hazard` writes the outputs,
  a short summary, the warnings and the limits as JSON.
- The version 1 ArcGIS Pro toolbox (`shells/arcgis/structure-from-embeddings.pyt`)
  with its first tool, 3.3 Make Structural Fire Hazard Map: a polygon study area,
  a year, a model file, a forest layer and a mapping table to a hazard map
  and its layers, through the two commands above in the package's own
  Python with one thread per library. Its dialog refuses, before anything
  runs, a study area or forest layer without a coordinate system, a study
  area with no feature in use, and a mapping table that is not UTF-8 or
  lacks the columns `value` and `hazard_type`. Not run in ArcGIS Pro yet.
  Its alias is `sfe`, so a script calls its tools as
  `arcpy.SettingsAndCheck_sfe(...)` and so on (it was `sfev1`).
- Run folders: `sfe --run-dir R` gives a command a lock (a second process
  is refused while the first runs; the lock of a process that is gone is
  taken over, also when its PID now belongs to a process that started
  later), `progress.jsonl` with every event, and resume: `sfe map predict
  --aoi` and `sfe map hazard --forest` run again with the same values keep
  their finished result instead of making it again, refuse other values
  (exit 2, naming them) while it exists, and start again with `--force`.
  The inputs are compared by sha256, a shapefile by every file that holds
  its data (`.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`), so an edit of its
  attributes alone is another request.
  `--progress events` also prints each event as an `@@sfe {json}` line, with
  a heartbeat; `--threads N` caps every numeric library. A `cancel.request`
  in the run folder stops the command at its next safe point, or within
  5 s, with exit 5 and a manifest with status `partial`; exit 4 is new for
  "not enough disk or memory".
- Every map, sidecar, model file, registry and manifest is written as
  `<name>.part` and renamed into place, so a run killed while writing never
  leaves half a file that looks complete. So are the return counts that
  `sfe data build` keeps per point-cloud tile (a half cache stopped the next
  run until it was deleted by hand), quicklooks and figures, the DGT
  download report and the templates of `sfe config init`.
- `sfe config set` saves the workspace, the threads per process, the device,
  the disk reserve and whether point clouds are kept in the user
  `settings.toml`, keeping its other lines. `sfe config check` reports every
  row of a machine (Python, package and toolbox contract, extras, torch and
  the GPU, the family `auto` will pick, workspace, free disk, synced folder,
  threads) as OK, a warning or an error with its fix, and with `--online`
  makes one request per embedding source. `sfe data years` lists the
  embedding years; it and `sfe data landscapes` take `--json-out`.
- Toolbox tool 0.1 Check Settings: it saves the settings, runs the check
  and writes the lists the dialogs read (`<workspace>\cache\lists`), then
  `toolbox.json`, which every other tool needs first. Every tool now shows a
  progressor, writes `summary.json` in its run folder, says "Still running"
  after two minutes without news, and can be cancelled: the command stops at
  a safe point, or its process tree is ended after 10 s; rerunning the tool
  with the same output resumes, also in the same ArcGIS Pro session (Pro
  keeps a GeoPackage it exported open, so the rerun stopped on its earlier
  export of the study area with WinError 32). A tool that fails ends with its header and
  messages as errors, without a Python traceback. A dialog shows the error
  of a parameter even when a warning also applies to it (Pro keeps the last
  message of a parameter: a `.png` output in a synced folder showed only
  the synced-folder warning and was not refused). Tools 1.1 to 1.4 add their
  GeoPackage layers to the map by their feature class path
  (`<file>\main.<layer>`), the one Pro accepts. The hazard layer names its
  five classes on the raster's colour map.
- `scripts/install.ps1` installs the package's environment with uv and the
  lock file (`-Device cpu` or `cuda`, `-DryRun` to see the commands) and
  prints the `python.exe` to give to tool 0.1.
- A registry of LiDAR providers, one YAML entry each
  ([docs/PROVIDERS.md](docs/PROVIDERS.md)): the Portuguese national survey
  (`pt-dgt`) and the Spanish regional surveys of Castilla y León, Catalunya,
  País Vasco and Navarra ship with the package, with their coverage and
  tile lists, all marked not yet verified online; your own entries go in
  `<workspace>\providers`. An entry with a tile list says how its tiles are
  named (`tile.naming`: a file-name pattern with `{x}` and `{y}`, their
  unit, the corner and any offset, and `{year}` for a flight year the
  names give, also in a list that leaves out the extension), so a list in
  any naming is read; an
  entry whose naming cannot be read, or a list of which no line matches it,
  is refused. France and the Netherlands are worked
  examples that are not loaded. `sfe data providers list` and `show` print
  them, and `sfe config check` lists them (and names an entry that cannot
  be read).
- `sfe data providers add-local NAME --folder D` registers a folder of your
  own LAS, LAZ or COPC files as a provider, with one footprint per file
  from its header; the files are never changed. NAME has 3 to 40 lower-case
  letters, digits or hyphens, with a letter or digit at both ends, and is
  checked before any file is read. It refuses files without a
  coordinate system, geographic ones and GPS week time without `--year`,
  and warns about footprints that overlap. A local entry serves its
  footprints before any other provider.
- `sfe data plan --aoi A --years Y --output P` tells who covers a study
  area: a GeoPackage with the parts of each provider (survey, years, share,
  km2), the tiles a download would take (with their flight year where the
  index or a one-year survey gives it) and the uncovered rest, and a
  summary with the grid CRS, the LiDAR to download, the embedding years and
  the disk of a structure map. Nothing is downloaded. Where two regional
  providers overlap at a border, a place goes to the one that has a tile
  there, the newest survey first; where the latest survey of a provider has
  no tile, its older survey with a tile there serves the place (the north of
  Navarra, flown in 2017 and not in 2024).
- Toolbox tools 1.1 Plan a Study Area and 1.3 Add Local Point Clouds, on
  the two commands above; they add the plan's providers and tiles, or the
  footprints, to the map. Tool 0.1 also writes the provider list.
- `sfe config accounts list | set PROVIDER --user U | test PROVIDER |
  remove PROVIDER` keeps one account per provider in
  `%LOCALAPPDATA%\structure-from-embeddings\accounts.ini` (`SFE_ACCOUNTS`
  moves it), the password encrypted for your Windows user (DPAPI) and taken
  from `SFE_SECRET` or a hidden prompt; it is never printed or logged.
  `SFE_<ID>_USER` and `SFE_<ID>_PASSWORD` win over the file. The DGT
  account of the old `credentials.toml` (and `DGT_CDD_USERNAME` /
  `DGT_CDD_PASSWORD`) keeps working: it is imported once, encrypted, at its
  first use, and the old file stays. `test` makes one request (the login
  and a search for one item, one index request, or one HEAD on a tile; on
  an FTP server such as `es-euskadi`'s, the login and one SIZE of the tile,
  with no transfer) and keeps the result; `list` shows the state of each provider's account with
  no request. On other systems than Windows the account is given in those
  environment variables.
- `sfe data providers fetch ID --bbox W,S,E,N` fetches a provider's tiles
  into `<workspace>\lidar\<provider>\<survey>`, shared by every landscape:
  the Portuguese survey through its STAC search after one login, the list
  of Castilla y León read online, and the shipped lists. Each file is
  checked (size, checksum when the index gives one, a readable header with
  points, a whole file, bounds that meet the tile); a stopped transfer
  resumes with a byte range (an address that is refused, as a DGT download
  address used once already, is asked of the index again first, past its
  cache); failed tiles are named and retried at the next
  run, which skips what is already there. The disk above the reserve and
  `--max-download-gb` (20 GB unless `--allow-above-budget`) are checked
  before the first byte. `--dry-run` lists the tiles. The indexes read
  online are kept for 30 days in `<workspace>\cache\index`. A cancel stops
  the command within 5 s, also while it waits out a server's `Retry-After`,
  and keeps the partial file for the rerun.
- `sfe config check` adds one row per provider that needs an account, with
  its state, and with `--online` one HEAD per provider index (an FTP index:
  its login and one SIZE).
- Toolbox tool 0.2 Manage Accounts shows the state of every provider's account, or
  saves and tests, tests or removes one, on `sfe config accounts`. The
  password goes only to the environment of the command that saves it; it is
  in no command line, log, request or run folder, and the run folder is in
  your profile, not the workspace.
- `sfe data add --aoi LAYER` registers the polygons of a layer as
  landscapes (one per feature with `--name-field`, or the whole layer as
  NAME), each with its provider and survey (`--provider`, `--survey`, auto
  and latest by default) and its polygon; a polygon that crosses providers
  or surveys becomes one landscape per piece (`<name>_<provider>`), and one
  that overlaps a registered landscape is refused. A name, NAME included,
  has 1 to 64 letters, digits, '_' or '-', and differs from every other one
  in more than case (each names a folder, and Windows ignores case).
  `--year` is optional: the build takes the year from the points.
- `sfe data build` grids these landscapes from their provider's point
  clouds: their tiles are listed and fetched into the workspace (the next
  landscape's while the current one is gridded), checked against
  `--max-download-gb` and the disk before the first byte, gridded in 1 km
  blocks that a rerun reuses, and released unless `--keep-point-clouds`.
  One rule everywhere: the mean of the ground returns and the highest first
  return per 2 m pixel, withheld points and excluded classes dropped,
  published terrain and surface models never used. The classes gridded are
  the entry's ground classes and its vegetation classes (the new key
  `classification.vegetation`, ASPRS 3, 4 and 5 when left out), and a
  landscape that kept no vegetation return is built with a warning naming
  the classes it dropped. The year is the majority
  year of the points' GPS time, and a year without embeddings skips the
  landscape with a warning; a rerun keeps that skip without fetching its
  tiles again. Each landscape gets `build.json` (provider,
  survey, tiles and their sha256, year and months, points, cells, rule), and
  `<data-root>\landscapes.gpkg` gives the status of every one.
  `--names-from` builds the landscapes a `data add` result names, and
  `--from-providers` takes box landscapes the same way (the existing
  landscapes otherwise build as before). A table that no such build wrote
  (no `build.json` that says built, as the tables of the published terrain
  models) is never replaced without `--force`: the build is refused before
  any download, naming `--force` and `--data-root`. Tiles whose size
  neither the index nor the entry's `bytes_per_km2` gives are named in the
  summary and a warning (the budget and the disk check cannot count them),
  instead of a download of 0.00 GB.
- `sfe data add --aoi` keeps a landscape registered already when its
  polygon is the same shape written another way (a one-part multipolygon,
  rings turned the other way, as ArcGIS Pro exports a square): rerunning
  1.4 from Pro on what a terminal registered no longer stops.
- `sfe data propose --aoi A --n 12 --size-km 2 --output P` proposes
  landscapes inside a study area: squares on the 40 m lattice, each inside
  the area and one survey, at least 1 km apart, drawn with `--seed`; with a
  forest layer, field and mapping table, only squares with at least
  `--min-forest` of forest cells. The squares are named `<prefix>_01`, ...
  after `--prefix`, by default the layer name of the study area.
- Toolbox tools 1.2 Propose LiDAR Landscapes and 1.4 Build LiDAR
  Landscapes, on the commands above; 1.2 names the landscapes after the
  study area layer of the dialog, so that two study areas propose different
  names; 1.4 adds the status layer to the map
  and refreshes the landscape list of the model tools. Tool 0.1 saves
  whether point clouds are kept, the default of 1.4.
- Model folders: `sfe map train --output NAME.sfemodel` trains any family of
  the new registry (`ridge`, `rf`, `hgb`, `knn`, `mlp` in torch, `net`, and
  `trees` and `mlp-sk`, the trees and mlp kinds of earlier versions;
  `--model auto` takes `mlp` with a GPU, else `hgb`), with `--params
  "name=value; ..."` checked against the family's settings. The folder holds
  the estimator, `model.json` (family and how it was chosen, every setting,
  inputs, training landscapes and the sha256 of their tables, versions,
  seed), the typology, a card (`card.md`, `card.json`) and the
  unseen-landscape test (`test.json`): each landscape predicted by a model
  trained on the others, minus those within 500 m, with R², RMSE and bias
  per target and their ranges over landscapes, and with `--forest ...` the
  agreement of the hazard groups. The test informs and never blocks: with
  fewer than three landscapes the model is trained, untested, and says so.
  `--typology own` (the default), `project` (shipped, `project-2e1c13ba`) or
  the `typology.json` of an earlier model, so that two models give
  comparable types. A `.joblib` output is written as before. A retraining
  or `sfe map test` that is cancelled or fails leaves the model already in
  the folder whole, its `train.manifest.json` and `test.manifest.json`
  included: the stopped run's manifest is kept in the run folder (without
  one, as `train.attempt.manifest.json` or `test.attempt.manifest.json`).
  A `net` training reports its progress during the fit and stops within a
  few optimiser steps of a cancel.
- `sfe map predict --model-file` reads model folders: the sha256 of the
  estimator is checked before it is loaded, inputs the package cannot read
  are refused (exit 2), and the map's sidecar, tags and messages carry the
  model's test ranges (or that it has none) and its typology, whose id the
  types raster also carries in its tag `TYPOLOGY`. `sfe map test`
  runs the test of a model folder again; with `--run-dir` a finished test
  is kept only while the model, its typology and every training table are
  those it tested (another table: exit 2 naming it; `--force` tests
  again). Its forest layer, and those of `sfe map train` and `sfe map
  hazard --forest`, counts by its features (geometries, values of the
  field, order, CRS), not by the bytes
  of its file, so tool 2.2 run again with the same values keeps the
  finished test although it exports a filtered layer again at each run; an
  edited forest type exits 2 naming `forest features`. `sfe map models`
  lists the families, what each needs and which one `auto` picks, and the
  model folders, newest first.
- Toolbox tools 2.1 Train a Model and 2.2 Test a Model on Unseen Landscapes:
  the workspace's built landscapes, a family (`auto` by default) and its
  settings, the typology and the test, with an optional forest layer for
  the hazard part of the test; the dialog warns below 8 landscapes and says
  below 3 that the model cannot be tested. A first training that was
  cancelled or failed is resumed by running 2.1 again with the same
  output, without overwrite: the output counts as existing only when it
  holds `model.json`. Tool 0.1 also writes the model list and, once 1.4 has
  made the workspace registry, the landscape list (a registry that cannot
  be read leaves the settings saved, with a warning), and the Model
  of tool 3.3 browses to a `.sfemodel` folder or a `.joblib` file, opens on
  the newest model folder of that list, and refuses a folder without
  `model.json`. Tool 2.2 opens on the newest model folder too (it gave its
  folder parameter a drop-down list, which Pro refuses: the tool did not
  open once a model existed). Tool 2.1 adds `.sfemodel` to its output
  folder, which Pro gives without it. Tool 2.1 opens with each built
  landscape as a value of its own (it opened with one value naming them
  all, so a model trained on the default stopped with "unknown
  landscape(s)").
- Two gradient boosting families for model folders, each an optional
  extra: `xgb` (XGBoost, `pip install "structure-from-embeddings[xgboost]"`:
  600 trees, rate 0.05, depth 6, `hist`; it trains on the GPU when one is
  chosen) and `lgbm` (LightGBM, `[lightgbm]`: 600 trees, rate 0.05, 31
  leaves). Each fits one booster per target and one for the types, saved in
  the library's own JSON or text format (no pickle), whose sha256 the model
  record keeps; `model.json` names the version of the library. Without its
  package a family is listed by `sfe map models` and tool 2.1 with the
  install line, and `sfe map train` refuses it with that line (exit 2);
  `auto` never picks them.
- The `tabm` family for model folders: TabM, an ensemble of 32
  multilayer perceptrons in one network (the optional extra `tabm`, with
  torch), with the library's defaults (3 blocks of 512, dropout 0.1, AdamW
  at 2e-3 and weight decay 3e-4), 30 epochs of batches of 256 and a type
  head; each member is trained on its own and a prediction is their mean.
  It trains on the GPU when one is chosen and is slow on a CPU. Saved as a
  state dict read with `weights_only=True` and `estimator.json`.
- `sfe config check` and tool 0.1 give the install line of the extras
  `xgboost`, `lightgbm` and `tabm` when one is missing (they said "not
  offered by this version of the package"); install.ps1 does not install
  them.
- `sfe map forest-table --forest LAYER --forest-field FIELD [--aoi AREA] --output
  CSV` writes the mapping table of any polygon layer for a user to fill: one
  row per value with its hectares (on an equal-area projection, inside the
  study area when one is given), largest first, the allowed hazard types
  listed at the top, the types pre-filled where a shipped table declares the
  field (COS 2025), and the types already filled in an existing table kept.
  UTF-8 with a byte-order mark, so that a spreadsheet opens it as UTF-8.
- `sfe figures map-sheet --map PRODUCT` draws a one-page A4 sheet of a
  hazard or structure map, as PDF and PNG: the map with the study area, the
  area of each class in ha and %, the inputs, the model's unseen-landscape
  test (or that it has none), the limits of the product and the sources with
  their licences as the records state them. A product without its sidecar is
  refused (exit 2). The sidecar of `sfe map predict --aoi` now names the
  embedding sources of the model's inputs. The lines `# attribution: ...`
  and `# licence: ...` at the top of a mapping table credit the forest layer
  on the sheet. The sheet of a map made with a model folder names the
  folder, its family and the sha256 of its record, and credits the LiDAR of
  its training landscapes as their builds recorded it: the attribution and
  licence of each provider (from `build.json`, kept in `model.json`), and
  the landscapes whose provider is not recorded as such. The limits box
  takes a smaller type when the limits need it, so that every line is drawn
  (the sixth limit of the hazard map of an updated map lost its end). The
  right column (inputs, evidence, sources and licences) is fitted the same
  way, and a line that still does not fit at the smallest size is reported
  as a warning of the command, in its JSON result, instead of being left
  out without a word. A licence that a provider entry still marks `[tbv]`
  (to be verified) reads "to be confirmed with the provider" on the sheet
  and in `sfe data providers show`, never as the mark.
- Toolbox tools 3.2 Make Forest-Type Mapping Table and 3.5 Draw Map Sheet, and the Map
  sheet tick of tool 3.3 (on by default). The dialog of 3.3 refuses a table
  written by 3.2 that holds an unknown hazard type, before anything runs. A
  sheet of 3.3 that fails or is cancelled leaves the tool done, with its maps
  added and a warning to draw the sheet with 3.5.
- `sfe map predict --aoi` maps a study area one 10 km tile at a time, so a
  district needs the memory of one tile (about 2.3 GB) rather than of its
  whole box: the 500 km2 limit is gone. With `--run-dir` each tile is a unit
  of work, and a map that was cancelled or failed resumes at the tiles it
  had not done. The embeddings of each tile are kept in
  `<workspace>/cache/embeddings/<source>/<version>/<crs>/<year>/<tile>.parquet`
  when a workspace is set, and a later map of those cells and that year reads
  nothing. Before anything is read, the memory of the largest tile to read
  (any tile the cache lacks a cell of, so a wider area in tiles mapped
  before is checked too) and the disk of the map, the tile state and the
  cells the cache lacks are checked against what is free (exit 4 with the
  numbers). The map is a tiled GeoTIFF (blocks of 512,
  deflate with a predictor, BigTIFF when needed) with the statistics of each
  band and internal overviews, as is its types raster; the cells are those of
  one pass. A source missing on 1% or more of the area is named in a warning
  ("TESSERA has no 2017 data here: ...").
- Toolbox tools 3.1 Make Structure Map and 3.4 Classify Hazard from
  Structure Raster. 3.1 maps a study area for a year with a model and adds
  the cover
  (stretched 0-1), height (0-30 m) and type layers, the types named by the
  model's typology; rerunning it resumes a map that stopped. 3.4 runs the
  hazard map and its sheet (the Map sheet tick, on by default) on a structure
  raster with its sidecar, and its dialog refuses a raster without the cover
  and height bands before anything runs. The tools export a study area into
  `<run>\aoi.gpkg` under the name of the user's layer (as a table name:
  `Serra da Lousã` becomes `Serra_da_Lousã`) rather than `aoi`, so that the
  sidecars, summaries, the header of a 3.2 table and the sheet titles name
  the user's area; a structure raster whose record names no area is named
  after the file, without the map's year at its end (`lousa 2024.tif` gives
  "lousa 2024 structural fire hazard", not "lousa 2024 2024 ..."). Tool 3.3 now maps areas of any
  size through the same tiles. Both tools, 3.3 on 504 km2 with a cancel and
  a resume, have run from a script in ArcGIS Pro 3.8.1's Python, not yet in
  the ArcGIS Pro application.
- Toolbox tool 3.6 Update an Old LiDAR Map (Advanced): a built landscape of
  the workspace, an update model of `sfe map train-update`, a year and the
  tick "I understand this is an extrapolation" give the cover, height and
  shrub layer of that year on the landscape's grid, with the cover and
  height layers added. The dialog refuses a year before the landscape's
  LiDAR year and runs only with the tick set. It has run from a script in
  ArcGIS Pro 3.8.1's Python, not yet in the ArcGIS Pro application. Tool 3.5
  titles the sheet of the hazard map of an updated map with its landscape,
  as 3.4 does.
- `sfe map update` updates any built landscape, in any CRS: one built from a
  provider's points without its 2 m mosaics takes the grid of its
  `build.json`. It takes `--json-out` and `--force`, reports its progress,
  and with `--run-dir` an update that finished with the same values is kept.
  The map is a tiled GeoTIFF with band statistics and the limits in its
  tags; its sidecar adds the map year, the model file, the embedding
  sources, the update model's test and the limits (L1, the test line, and
  the update line: the years bridged, the pairs, their intervals and whether
  this interval lies outside them); its manifest records the sha256 of the
  model file and of the landscape's table. A year without embeddings is
  refused before anything is read (exit 2). A hazard map made from an
  updated map carries its update line too.
- `sfe map train-update --test unseen` tests the update model as `map
  train` tests a model folder: each landscape flown twice is predicted by a
  model trained on the other pairs (minus those within 500 m) and scored
  against its new flight (RMSE, R2 and bias of cover, height and shrub layer,
  with block-bootstrap intervals), beside the old map left unchanged. The
  test is kept in the model file, and every map made with it carries it;
  without `--test` (the default) the file is as before and its maps say
  that the model is untested.
- Every build, of every source and on both paths, keeps what can be
  extracted from its point clouds, whether they are kept or released, so
  that later work needs no point cloud (issue #93; DATA.md, kept products):
  the 2 m terrain and surface; per 2 m pixel the first, all and ground
  returns and the mean intensity of the first returns; per 1 m pixel the
  highest first return above the terrain; per 10 m cell (nested in the 40 m
  cells) height histograms in bins that hold every edge in use (all, first,
  last and single returns, by ground, class 3, 4, 5 and other; a single
  return is first and last, so every return of a malformed pulse falls in
  one of the parts the histograms are stored as), the intensity by
  stratum, the returns by return number and by returns of the pulse, the
  scan angle, the flight lines, the first and last GPS time (week seconds
  apart from adjusted time), the sums of the other attributes (colour, near
  infrared, extra dimensions) with the returns from files without each, and
  the returns dropped by class, withheld or flagged as overlap; and the
  embeddings of the
  flight year at their native 10 m, as the int8 codes and scales the sources
  deliver. The record of the products names the bin edges, the units, the
  attributes the survey provided, their ranges and those it lacked, and
  the counts of the returns that lost their first. The products (version 3)
  are read back before they replace those on disk, and a file whose header
  box misses some of its returns is counted on the whole grid. The tables
  are made from the kept products, and the 40 m table is that of before,
  byte for byte. This reverses the behaviour of the provider builds that
  released their point clouds, which kept no raster; a provider landscape
  skipped for its year keeps them too. The kept products are looked at
  before the point clouds on every path: a table missing, or built again
  without `--force`, is made from them and the kept embeddings when they
  follow the rules, with no file listed, downloaded or read and no login;
  `--force` reads the point clouds again. The caches of the files and the
  gridded blocks, which duplicate the products, are removed once the table
  is written. The 2 m rasters are written with a
  floating-point predictor in tiles: the same values in about a third fewer
  bytes. The histograms are stored as the parts of the returns (single,
  first and last of several, intermediate), each return counted once, and
  the embedding codes by bzip2. On arga (36 km²) the kept products take
  242 MB, 6.7 MB per km², on palma_tilos 7.0 MB per km², beside the 1.4 MB
  per km² of the 40 m table; a build takes 1.7 (palma_tilos, 8.5 instead of
  5 minutes) to 2.1 (arga, 20 instead of 9 to 10) times as long as before,
  the extraction of each file.
- `sfe data build` makes, in the same run, the tables of 20 and 10 m cells
  from the kept products, without the point clouds (`--cell-sizes
  40,20,10`, the default; `40` for the 40 m table alone). They live in a
  data root of their own (`<data root>/cells_10m/<name>/table_10m.parquet`,
  marked by `cell_size.json`), so every command reads that cell size with
  `--data-root <data root>/cells_10m`; they are Parquet (360,000 rows and
  8 MB for a landscape of 36 km² at 10 m), and their embedding columns are
  taken from the kept 10 m grids when they are read, as float64. Their
  cell ids name the size (`arga:10m:r5:c7`; 40 m ids do not change), their
  record names the products and embeddings they were made from (one made
  from others is made again, and reading it before that is a data error),
  and a run records the kept embeddings among its inputs. A landscape whose
  40 m build fails does not stop the smaller tables of the others. The
  toolbox builds the 40 m tables alone. The rule record of a table names its cell
  size (`targets/rules.json` gains `cell_size_m`; a record without it is of
  40 m cells), a table is read only in a data root of its size, and a load
  of tables of mixed sizes is a configuration error naming the landscapes.
  The minimum of returns of a cell is scaled by its area (125 on 10 m cells
  for 2,000 on 40 m cells). The side tables, the maps, their figures and the
  tests that need side tables or pairs of flights stay on 40 m cells and
  refuse a data root of another cell size. A landscape built before the
  products were kept is skipped there, with a message.

### Changed

- The README is rewritten for a first reader: what the package makes, how it
  works, the install, a first map, the results of the study as one example
  and a map of the documentation; the code layout moves to CONTRIBUTING.md
  and the table columns stay in docs/DATA.md.
- The README badges show the CI, the release, the Python versions and
  platforms tested, the ArcGIS Pro toolbox, the licence, the linters and the
  status; the install starts from a clone or the wheel of a release, and a
  section points to the issues and CONTRIBUTING.md. The messages of the
  commands removed in 0.3.0 and `docs/CLI.md` no longer name a tag of the
  development history, which is not public.
- The CI and release workflows use `actions/checkout@v7` and
  `actions/setup-python@v7`, which run on Node.js 24; GitHub deprecates the
  Node.js 20 of the versions before.
- TESSERA is read from a pinned store, variant `v1.1-dclimate`
  (`data.embeddings.TESSERA_STORE`), not from the default of the installed
  geotessera, and a model folder records the store and the variant (#4).
  Pixels that no TESSERA tile covers stay NaN and are logged as a warning;
  without geotessera the reader names the `tessera` extra and Python 3.12. A
  live test reads the 128 bands of a 200 m box.
- CI installs `.[dev,all]` (every optional reader; geotessera from Python
  3.12), lints `scripts` too, caches pip and reports the coverage of the
  package with a minimum of 85 % (#11). No job sets `SFE_RUN_LIVE` or reads a
  secret, so the live tests never run in CI (`tests/integration/README.md`).
- `sfe figures hazard-maps` draws the map sheet of the landscape by default
  (`--layout sheet`, with its manifest and `--json-out`); the four equal
  panels of LiDAR, embeddings, land-cover map and differences stay
  available with `--layout panels` (#107). `sfe figures map-sheet --map` is
  unchanged; `--map` is now one of `--map` and `--predictions`.
- `sfe map forest-table` names the field it maps `--forest-field`, as `map
  hazard`, `map train`, `map test` and `data propose` do, and these commands
  describe `--forest-field` and `--forest-table` alike; `--field` still runs,
  with a deprecation note, and no help shows it. Tool 3.2 passes
  `--forest-field`.
- `sfe data build --keep-point-clouds` also keeps the point-cloud tiles of
  the landscapes of the DGT, local and index sources, which `--keep-laz`
  kept; `--keep-laz` still runs as `--keep-point-clouds`, with a
  deprecation note, and no help shows it. `--project-root` of `data build`,
  `config init` and `config show` has a help; `data propose --n` says why
  tool 1.2 asks for 3 landscapes or more where the command takes 1.
- `sfe data --help` and `sfe figures --help` list the product commands
  first (`figures map-sheet` among them) and the research commands after
  them, each with a help that starts with "Research:".
- The ArcGIS Pro section of the README and the head of
  `shells/arcgis/README.md` describe the version 1 toolbox (its fourteen
  tools, where the `.pyt` is, tool 0.1 first), and the tool sections there
  follow the tools' numbers.
- Version 1 toolbox: one input has one label in every dialog. "Keep
  downloaded point clouds" (0.1 and 1.4), "Forest field" in 3.2 (its
  parameter is now named `forest_field`, as in the other tools), the forest
  inputs of 2.1 without "(hazard test)", "Output structure raster" in 3.6 as
  in 3.1, "Landscape polygons" (1.4) and "Training landscapes" (2.1), units
  and ranges in brackets ("Height threshold (m)", "Cover threshold (0-1)",
  "Minimum forest share (0-1)"), "Provider name" (1.3), "Map raster (hazard
  or structure)" (3.5) and "Allow downloads above 20 GB" (1.4).
- Version 1 toolbox: each dialog asks in the order it is filled, with its
  optional groups last. 1.3 asks for the folder before the provider name it
  fills from it, its header values under "When the file headers are
  incomplete" and its class codes under Advanced; the forest inputs are
  "Forest filter (optional)" in 1.2 and "Hazard test (optional)" in 2.1 and
  2.2; 2.1's model settings come last, under Advanced. The order is part of
  how a script calls a tool by position: call them by keyword.
- Version 1 toolbox: the toolbox reads "Structure from Embeddings" in the
  Catalog pane, and its tools are verb phrases in Title Case, as ArcGIS
  tools are: 0.1 Check Settings, 0.2 Manage Accounts, 1.1 Plan a Study
  Area, 1.2 Propose LiDAR Landscapes, 1.3 Add Local Point Clouds, 1.4 Build
  LiDAR Landscapes, 2.1 Train a Model, 2.2 Test a Model on Unseen
  Landscapes, 3.1 Make Structure Map, 3.2 Make Forest-Type Mapping Table,
  3.3 Make Structural Fire Hazard Map, 3.4 Classify Hazard from Structure
  Raster, 3.5 Draw Map Sheet and 3.6 Update an Old LiDAR Map (Advanced).
  Every message of the toolbox and the package that names a tool uses
  these labels; the names scripts call (`arcpy.SettingsAndCheck_sfe`, ...)
  are unchanged.
- Version 1 toolbox: every tool's description follows one template: what
  it does, what it needs (naming the tools that make it), what it writes
  and adds to the map, then its limits. 3.3 says that it predicts the
  structure map, classifies it and draws the sheet with a model of 2.1 and
  a table of 3.2; 3.4 and 3.6 no longer point to commands where a tool
  exists, and 3.6 says that its update model comes from the command line.
- Version 1 toolbox: every value a list offers is a valid, distinct choice.
  2.1 no longer lists the model families `trees` (the same estimator as
  `hgb`) and `mlp-sk` (the former `mlp`), which the command line keeps;
  1.4 lists the surveys of the chosen provider only, and a survey of
  another provider goes back to `latest`.
- Version 1 toolbox: a default output never names an output a run has
  written, so no dialog opens on an error: 1.1, 1.2 and 2.1 take the next
  free name (`_2`, `_3`; a model folder whose training stopped is resumed
  under its own name), and the maps have defaults in `<workspace>\maps`:
  `<layer>_<year>_structure.tif` (3.1), `<layer>_<year>_hazard.tif` (3.3),
  `<structure>_hazard.tif` (3.4) and `<landscape>_<year>.tif` (3.6), which
  a script may leave out. Default file names write a character other than
  a letter, a digit, `-`, `_` or `.` as `_`.
- Version 1 toolbox: every parameter of the fourteen tools has a help text
  that ArcGIS Pro shows beside it (the information icon): what the value
  is, what an empty value gives, its unit, and the words a first-time user
  may not know (Device `cuda`, the typologies, the LAS classes, the
  ready-made forest table of 3.3, the 20 GB budget of 1.4). The texts sit
  beside the parameters (`shells/arcgis/sfe_tools/parameter_help.py`) and
  reach Pro through the `.pyt.xml` files beside the toolbox, which the
  toolbox writes from the registry when ArcGIS Pro opens it (they are not in
  the repository; `python scripts/toolbox_help.py` writes them without Pro).
- Version 1 toolbox: a refusal of the package that names a command-line
  word ends with what to do in ArcGIS Pro instead ("In ArcGIS Pro: allow
  geoprocessing to overwrite outputs to start again (--force on the
  command line)."; in 1.4 Build LiDAR Landscapes, whose overwrite setting
  does not rebuild a landscape, it says to delete the landscape's folder
  instead; also for `sfe config set`, `sfe config accounts` and
  `--allow-above-budget`), and the dialogs name the tool that makes an
  input (2.1, 3.1, 3.6) instead of a command, but for the update model of
  3.6, which only the command line makes.
- Version 1 toolbox: the run messages read as one voice: "Added layer:
  ..." in sentence case with a full stop, the limits under one heading,
  "Limits of this map:", with numbered lines as on the sheet, and an
  error's first line in one form before a run and after one ("Input or
  configuration problem (exit 2): ...").
- Version 1 toolbox: a rerun, which is how a tool resumes, replaces the
  layers of its outputs in the active map instead of adding them again; a
  layer that draws the same file (or a band of it) is removed first, so a
  layer restyled by hand is replaced too. Other layers are left.
- The study area is named as the user wrote it in every title: the toolbox
  records the layer's own name ("Serra da Lousã") as the identifier of
  the GeoPackage it exports the area to, whose table name
  (`Serra_da_Lousã`) holds no space, and `sfe map predict` records a
  GeoPackage identifier that differs from the layer name as `area.name`.
  The titles and layer names of 3.4 and 3.5, the sheet's title and its
  study-area line, and the summary and warnings of `map predict` show it,
  as 3.3's title already did; a record without it names the layer.
- The map sheet is laid out by its content: the limits box takes the
  height its lines need (a structure sheet's two lines no longer sit in a
  box for nine) and the map the rest, from the left margin of the title
  and the box; each fact is shown once (the test line and "Not an official
  hazard map" in the limits box only, the test's landscapes only when they
  are not the training landscapes the inputs list); a class below 0.05 %
  reads "<0.1", a no-data line of 0 ha is left out, and the test's notes
  are sentences.
- The six structure types have colours of their own, light to dark with
  their height in one green-teal family, apart from the yellow to red of
  the hazard groups: a structure map and a hazard map of one area can no
  longer be read for each other. The colour tables of new types rasters,
  the sheet and the figures use them; a typology fitted from now on
  records them, and so has another id than the same fit had before (its
  types are the same). The shipped project typology keeps its id.
- Version 1 toolbox: 1.2 writes its proposed landscapes into
  `<workspace>\proposals` by default, not among the built landscapes of
  `<workspace>\landscapes`: the workspace holds inputs to edit (plans,
  proposals, mappings) apart from its stores (landscapes, models, cache).
- `docs/PROVENANCE.md` describes the record beside a map: `area.path`,
  `area.layer` and `area.name`, and the difference between `warning` (the
  standing caveat of the product's kind) and `warnings` (what the run
  found).
- The specification and design documents of version 1 (formerly `docs/design/`) are not part of the
  published repository; the code and `docs/` describe what was built.
- Review before publication: scikit-learn 1.7 or later is required (the validation set of the tree fits);
  `sfe evaluate hazard-heads prepare` takes `--disk-floor` (default 50 GiB, formerly a fixed 500 GiB); a base is
  marked complete only after its row count is checked; the reference tree fit leaves out cells without a
  target; a run without `base` is read on the base it was fitted on; `sfe data burned` names the missing
  optional package.
- The README opens on what the tools make (structure and structural fire
  hazard maps of your polygon and year, each with a sheet) and the two ways
  in, the toolbox and the command line, with a first map's commands; the
  research and its results follow. Its command table is a short split of
  the groups into products and research that points to `docs/CLI.md`, and
  its module table gives way to the layer rule and the module docstrings,
  so that neither goes stale with the next command. The README and
  `docs/CONFIGURATION.md` say which credentials serve what: the provider
  accounts for the toolbox and the product commands, `credentials.toml` for
  the research builds, imported once into the accounts.
- `docs/TOOLBOX_QUICKSTART.md`: a first hazard map in ArcGIS Pro, from
  the install to 3.3, with what to give and expect at each tool, the time
  and the disk it takes, and the sheet of a map of 504 km².
- `shells/arcgis/README.md` describes the version 1 toolbox only, tool by
  tool in the order of their numbers, each with what it needs, what it
  writes and what appears in the map, after what every tool shares (the
  environment, the dialogs, cancel and resume, the run folder); the command
  lines, the files and the tests are in one section for developers at the
  end.
- `docs/PROVIDERS.md` and the comments of the shipped provider entries
  state facts in the present tense, without the references to the build's
  steps and open points they carried.
- The download estimate of the Portuguese survey is 220 MB per km2 (it was
  240), measured on 795 of its tiles; local point clouds whose footprints
  leave narrow seams between tiles (a few metres, as file headers give
  them) now serve their whole extent in `data plan` and the lookups.
- `data plan`, `data propose` and the coverage lookups no longer count the
  tiles that a study area only touches along a tile line: a 3 x 3 km area
  on the 1 km tiles of Navarra lists its 9 tiles, not 15.
- A tile of a STAC search that gives only a box in degrees (the Portuguese
  survey) takes the square of the entry's tile grid it lies within 5 m of:
  a landscape drawn on the 1 km lines downloads its own tile, not the eight
  around it as well.
- Reading AlphaEarth dequantises one band at a time: the peak memory of a
  map or a landscape build falls by about a quarter (3.0 to 2.2 GB for a
  100 km2 map), with the same values.
- `sfe map predict --bbox` is no longer required, since `--aoi` can take its
  place; one of the two must be given.
- `sfe map update` says "Year 2018 is before the LiDAR year 2019 of solo"
  and "The update model has no model for shrub: ..." (the messages of tool
  3.6), and reads the map year of `yearly_40m.parquet` or of the readers for
  the bands its model takes, whichever they are; the values of a map are
  unchanged.
- `geo.grid.box_grid`, `geo.rasters.mosaic`, `maps.geotiff.write_geotiff`
  and `maps.geotiff.write_type_raster` take the CRS as a required argument
  instead of defaulting to EPSG:3763, so a grid or a map outside Portugal is
  never written in the Portuguese CRS by omission. The commands pass it as
  before and write the same files.
- The commands are grouped (#57): `sfe data` (`landscapes`, `add`,
  `build`, `baselines`, `sample`, `features`, `yearly`, `covariates`,
  `fuels`, `reference`, `download-dgt`), `sfe evaluate` (`structure`,
  `update`, `hazard`, `trajectory`, `attribution`, `spatial`, `fuels`),
  `sfe map` (`train`, `predict`, `train-update`, `update`, `hazard`),
  `sfe figures` (fourteen figures) and `sfe config` (`init`, `show`);
  `sfe version` stays. Options and their defaults are unchanged, except that
  `data reference` and `data download-dgt` spell their rebuild flag
  `--force` (`--overwrite` before), like every other command. A flat name
  exits 2 naming its new path (table below); `sfe evaluate` followed by
  landscape names or options points to `sfe evaluate structure`; the removed
  commands exit 2 naming the release that removed them and the tag that
  keeps them. Messages, help texts, the table registry, the header of a
  drawn pool registry and the `command` of the run manifests name the new
  paths, and the ArcGIS toolbox runs them. The documentation is rewritten
  for them; `docs/RESULTS.md` gives the command of every documented result,
  or says that none was kept.
- Exit codes: 0 success, 1 an unexpected error (with its traceback), 2 a
  configuration or usage error, a missing optional package included, 3 a
  data error, a batch in which a landscape failed included. Each error class
  carries its code (`base.errors`, `exit_code`), which replaces the
  constants `EXIT_CONFIG` and `EXIT_DATA`, and a package error that a
  command does not handle itself exits with the code of its class. A
  missing optional package (torch, matplotlib, rasterio, geopandas or
  requests) names the extra installing it, for example
  `pip install "structure-from-embeddings[nn]"`, and exits 2:
  `sfe data build` from the DGT without requests exited 3 after trying every
  landscape, and `sfe data add --laz-dir` without rasterio stopped with an
  ImportError. `sfe config show` with an unreadable settings file exits 2
  with the file's message (a traceback before), and a data error of
  `sfe data download-dgt` (a failed login or search, an unreadable area)
  exits 3 instead of 2.
- Settings are read when a command runs, and `paths.outputs` is the root of
  the default outputs: `--data-root` and the `--output` of the seven
  `sfe evaluate` commands resolve to `paths.data` and to `paths.outputs`
  followed by the experiment's folder (`outputs/evaluation` and so on),
  both against the project root (`SFE_PROJECT`, else the working
  directory); `sfe figures` writes to `<paths.outputs>/figures`. Before, the
  data root was frozen when the CLI was imported, an unreadable settings
  file silently fell back to `data`, and the outputs went under the working
  directory whatever `paths.outputs` said. An unreadable settings file now
  stops such a command with exit 2. `sfe config init` no longer writes the
  unused `[grid]` and `[dgt]` tables, and `config/settings.example.toml` is
  gone (`sfe config init` writes the template); existing settings files with
  those tables still load. Settings live in
  `structure_from_embeddings.base.settings`, and `settings.project_root()`
  is `base.settings.resolve_project_root()`.
- Map and update model files are format 2: a file written before (format 1)
  is refused with a message to train it again with `sfe map train` or
  `sfe map train-update`. `sfe map predict` draws its picture after the map,
  titled from the sidecar it has just written, so the title names the kind
  of the model actually used.
- `docs/HAZARD_DESIGN.md`, a design for simulating fire behaviour that was
  never implemented, is replaced by `docs/HAZARD.md`, which documents the
  implemented classification, its tests and the hazard maps.
- The figures of the EGU poster in `docs/figures` are renamed from
  `poster_scaling.png`, `poster_map_age.png`, `poster_attribution.png` and
  `poster_model_head.png` to `scaling_regions.png`, `map_age.png`,
  `attribution.png` and `model_heads.png`, the names of their
  `sfe figures` subcommands.
- The project is renamed from FuelGeoFM to structure-from-embeddings
  (#55): distribution `structure-from-embeddings`, import package
  `structure_from_embeddings`, console command `sfe`. The old name stated
  neither the input (satellite embeddings) nor the output (vegetation
  structure), and the
  package is neither a fuel model nor a trained foundation model. The user
  configuration directory becomes `structure-from-embeddings` and the
  environment variables `SFE_PROJECT`, `SFE_CONFIG_DIR`, `SFE_PYTHON` and
  `SFE_RUN_LIVE`; the old directory (`fuelgeofm`) and the `FUELGEOFM_*`
  variables are still read when the new ones are absent, with a
  deprecation warning. Data folders keep their names. Model files saved
  before the rename cannot be loaded and must be trained again.
- Embeddings are read once per landscape and averaged over the 16 pixels of
  each 40 m cell, instead of being sampled point by point.
- Confidence intervals resample 1 km spatial blocks. The earlier bootstrap
  treated overlapping seed-by-fold groups as independent and was 1.5 to 2
  times too narrow.
- The default spatial buffer is 500 m (it was 100 m in the example config).
- Terrain gridded from point clouds is the mean ground return per 2 m pixel,
  with gaps filled by linear interpolation; it was the lowest return with
  nearest-pixel filling, which inflated canopy height on steep slopes.
- Only the point-cloud files that overlap a landscape are read, so a folder
  may hold a whole island.
- `pyarrow`, `joblib` and `shapely` are declared dependencies; the Parquet
  tables, the model files and the box geometries need them, and they were
  installed only through other packages. The `tessera` extra installs
  `geotessera` only on Python 3.12 or later, so `.[all]` installs on 3.11.
- Every command picks its landscapes through `data.landscapes.choose` (the
  named ones in their order, then the filters on built tables, pool and
  test-only flags and side tables) and runs its batch through one runner:
  every builder (`sfe data build`, `baselines`, `features`, `fuels`,
  `reference`) carries on past a failed landscape, whatever the error (before
  `data baselines` stopped at the first, and the others carried on only past
  data and disk errors), and every failure is reported as
  `<name>: <error type>: <message>` before the final
  "<command> failed for: ..." (exit 3); a missing optional package still
  stops the batch at once (exit 2). Remote embedding reads are retried. A
  malformed `--years` of `sfe data yearly` or `sfe evaluate trajectory` is a
  configuration error (exit 2; it stopped with a traceback), reported before
  the pairs are read, and a malformed `--bbox` of `sfe data download-dgt`
  writes an error manifest like the other failures of that command.
  `sfe evaluate hazard` checks `--test`, and `--cells` for `--test time`,
  before it creates the output folder, so those errors leave no empty
  folder.
- `sfe evaluate structure` runs as plan, load, run and write:
  `experiments.structure.run.plan_structure` checks the request before any
  table is read, and `run_structure` runs the experiments in a fixed branch
  order (`BRANCH_ORDER`, the order of `results.csv` as before) and returns
  the scores, the summary, the inputs of the figures and the records of the
  run; the command writes the files. Without matplotlib it now writes
  `results.csv`, `summary.txt` and the manifest and skips the figures with a
  message (it failed after its fits), a scaling run without pool landscapes
  no longer leaves an empty output folder, and an error found after the
  tables are read (an unknown test-only name, transfer without test-only)
  leaves an error manifest. Its manifest now records the seeds of each
  experiment (it was `{}`).
- The figures share one style: every figure is saved at 300 dpi
  (`FIGURE_DPI`; 140 to 160 before), cropped to its content, and its PNG
  metadata name the package version (`Software`) and the command that drew
  it (`Source`). The EGU poster figures take the tables and region lists as
  arguments instead of fixed folders under `outputs/` and registries under
  `configs/`, and the scaling figures read only the `scaling` rows (the
  poster also took `scaling-origin` rows).
- The package is arranged in layers, each importing only from its own and
  the ones below (`tests/test_architecture.py`): `base`; `geo`, `lidar` and
  `catalog`; `data`; `methods`; `experiments`; `maps`; `figures`; `cli`.
  Code that imported a module by its 0.2 path, or by a path of a
  development snapshot, must import it from its new home (the module table
  of `README.md`):
  - `base`: errors, optional imports and manifests; `errors` and
    `provenance` are `base.errors` and `base.manifest`, and
    `base.optional.require` imports the optional packages. Manifests record
    the git commit of the checkout that holds the package instead of that of
    their output folder, and their environment also lists the versions of
    the package, joblib, pyarrow, rasterio, geopandas, torch, geotessera and
    matplotlib (null when not installed). `base.runs.open_run` records every
    run (`write_manifest(optional=...)`). The colours of figures and class
    rasters come from one palette, `base.palette`.
  - `geo`: `geo.grid` (`CELL_SIZE_M`, `PIXEL_M`, `EMBEDDING_PIXEL_M`,
    `grid_shape`, `box_grid`, `embedding_grid`, `cell_ids`, `cell_means`,
    `cell_stats`, `cell_maximum`; before in `lidar.layers`, `predict`,
    `embeddings`, `features`, `build` and `baselines`) and `geo.rasters`
    (`write_raster`, `mosaic`, `read_surfaces`, `surfaces_exist`,
    `grid_crs`, and `read_grid`, which reads the cell grid of a built
    landscape from the raster headers alone; before in `build`).
    `embeddings.CRS` is `base.constants.PT_TM06`.
  - `catalog`: `catalog.sentinel2` (the Earth Search scene search and the
    yearly Sentinel-2 summary) and `catalog.height_map` (the ETH 2020
    canopy-height tiles), both before in `baselines`;
    `catalog.tile_index.served_folders`; `catalog.dgt.TERRAIN_COLLECTIONS`;
    and `catalog.alphaearth.to_vsigs` (public). Every download outside the
    DGT client goes through `catalog.http.download_to`, which streams into a
    `.part` file and removes it on any failure (an ETH tile that failed half
    way left its partial file behind). One User-Agent,
    `structure-from-embeddings/<version> (research; ...)`, is sent to every
    server, the DGT included.
  - `data`: the registry (`data.landscapes`, with `boxes_overlap`, before
    private, `choose` and `point_cloud_box`), the targets and the
    multi-landscape table (`data.targets`, `data.loading`; before
    `structure`), the embedding readers (`data.embeddings`, with `read_year`,
    before `features._read_year`, and `retried`), the table build, the
    baselines and the land cover (`data.build`, `data.baselines`,
    `data.landcover`, with `cos_class_grid`, `dominant_classes` and
    `default_cos_path`), the side tables (`data.features`, `data.yearly`,
    `data.covariates` with `sample_remote`, before in `attribution`,
    `data.fuels`), the flight pairs (`data.pairs`; `update.STRUCTURE` is
    `data.pairs.STRUCTURE_COLUMNS`), the regions of the pool draws
    (`data.regions`, `INDEX_REGIONS` and `REGION_OF_CRS`, before in the
    command line), the draws (`data.sampling`, with `YEAR_PATTERN` renamed
    `DGT_ITEM_YEAR`, and `draw_pool`, the body of `sfe data sample`), every
    training cap (`data.subsample`: `cap_rows`, `cap_per_landscape`,
    `TRAINING_SAMPLE_SEED`) and `data.tables`: `TABLES` names each
    per-landscape table and the command that writes it, `require_table`
    gives its path or says which command to run, and `write_table` writes it
    through a `.part` file, so a stopped build no longer leaves a truncated
    table that the next run takes as built. The target labels of the
    structure experiments (`TYPE_TARGET`, `HEIGHT_CLASSES`, `LAYER_LABELS`,
    `COVER_GROUPS`, `GROUP_NAMES`, `type_groups`) and the cover group of the
    update test (`cover_group`) are in `data.targets`; the embedding years
    have one home, `base.constants.EMBEDDING_YEARS` (before
    `catalog.alphaearth.VALID_YEARS` and two copies), and the minimum returns
    one, `data.landscapes.DEFAULT_MIN_RETURNS`; the Prometheus rules,
    readings and groups are in `lidar.fuelstrata` beside the strata counts;
    `trajectory.BANDS` is `data.yearly.YEARLY_BANDS`.
  - `methods`: `methods.models` (the probes, `fit_predict`,
    `fit_type_probabilities`, the fit runner `run_fits` and its generic
    `run_calls`, and the fit and prediction of a map, `fit_outputs` and
    `predict_outputs`, before `predict.train` and `predict.apply`),
    `methods.netmodel`, `methods.validation` (with the landscape folds,
    held-out landscapes and draws, `landscape_order`, `landscape_folds`,
    `held_out`, `draw_landscapes`, `FOLD_SEED`, each with the seed, order and
    rule it had), `methods.stats` (the scores, both bootstraps and the
    hazard group and change scores, before in `models`, `evaluate` and
    `hazard_eval`, and `subset_rows`), `methods.results` (`RESULT_COLUMNS`,
    `rows`, `frame`, `summarise`; the hazard table's columns are
    `HAZARD_COLUMNS`), `methods.confidence` (`Bands`, `fit_bands`,
    `ensemble` and the band statistics, before in `calibration`),
    `methods.predictors` (`feature_sets`, before in `features`;
    `survey_key`, `origin_features` and `CELL_AREA_M2`, before in
    `pipeline`; `PREDICTOR_SETS` and `predictor_columns`, before in
    `hazard_eval`; `paired_embedding_bands` and `update_inputs`, before
    `mapupdate.update_features`) and `methods.hazard` (before `hazard`). The
    bootstrap constants are `BLOCK_BOOTSTRAP_REPS` and `BLOCK_BOOTSTRAP_SEED`
    (500, 1977) and `LANDSCAPE_BOOTSTRAP_REPS` and `LANDSCAPE_BOOTSTRAP_SEED`
    (2000, 2027; before `hazard_eval.BOOTSTRAP_*`), and the least number of
    cells of a scored subset is `MIN_SUBSET_CELLS` (30). The drawn cells and
    folds are unchanged. Model files of the `net` kind and model files with
    confidence bands written before these moves no longer load.
  - `experiments`: the models each structure experiment fits
    (`experiments.routing`, with `EXPERIMENTS`, before in `pipeline`); the
    structure experiments in `experiments.structure` (`heldout`:
    `within_landscape`, `unseen_landscape`, `transfer`,
    `compare_predictors`, `direct_height_map`; `curve`; `layers`, whose
    seeds default to `LAYER_SEEDS`, 1977, 2024 and 2025 as before;
    `reliability`; `classes`; `scaling`; `calibration`; the run and its
    headline tables in `run` and `headline`), before `evaluate`,
    `calibration` and `pipeline`; and the other tests with the run of their
    command: `experiments.update` (before `update`),
    `experiments.trajectory` (before `trajectory` and the temporal networks
    of `neural`), `experiments.spatial` (before `neural`),
    `experiments.hazard` (before `hazard_eval`), `experiments.attribution`
    (the least number of cells of a scored 1 km block is `MIN_BLOCK_CELLS`,
    200) and `experiments.fuels` (before `fuels`). `neural.TARGETS` is
    `data.targets.CONTINUOUS_TARGETS`. `pipeline.run_evaluation` and
    `DEFAULT_COS` are gone (`run_structure`,
    `data.landcover.default_cos_path`).
  - `maps`: `maps.model_file` (`TrainedModel`, `train_model`, `save_model`,
    `load_model`), `maps.geotiff` (`write_geotiff`, `write_type_raster` and
    the generic `write_class_raster`, which writes any class grid with its
    colour table and class names), `maps.predict` (`predict_box`),
    `maps.update` (before `mapupdate`) and `maps.hazard`.
  - `figures`: `figures.style` (`pyplot`, `clean`, `save`, the compact
    style of the map figures), `figures.structure` (the landscape maps, the
    learning curve, skill per height layer and the picture of a predicted
    map, before in `figures`), `figures.results` (the scaling figure and the
    EGU poster figures, before in `poster`), `figures.study_area`,
    `figures.terrain` and `figures.hazard`.
  - `cli`: the command line is a package, `structure_from_embeddings.cli`:
    the Typer objects, the root callback and `version` in `cli.groups`, the
    names of earlier versions in `cli.legacy`, the shared options, parsers,
    default folders, batch runner and temp-folder hook in `cli.common`
    (`DATA_OPTION` is `DATA_ROOT_OPTION`), and the commands in one module
    per group, and per product or research part of a group
    (`cli.data_commands` and `cli.research_data_commands`, `cli.map_commands`
    and the map modules beside it, `cli.figures_commands` and
    `cli.sheet_commands`, ...; the docstring of `cli` lists them).
    `python -m structure_from_embeddings.cli` and the `sfe` console script
    run as before.
- The unseen-landscape test of `sfe map train` and `sfe map test` (tools 2.1
  and 2.2) leaves out cells, not landscapes: each landscape's model trains on
  the others without their cells within 500 m of it, the rule of the
  held-out experiments, so a neighbouring landscape still trains with its
  far cells (it was left out whole when its box lay within 500 m). Each
  tested landscape in `test.json` records the cells the buffer left out of
  each neighbour (`cells_left_out_within_buffer`, which replaces
  `left_out_within_buffer`); a fold left without a training cell is a
  warning, and a model none of whose folds can be tested stays untested.

### Fixed

- The products of a model trained on landscapes of `source: dgt` built
  before the provider registry credited their LiDAR as "provider not
  recorded"; they are now credited to the DGT with the attribution and the
  licence of the shipped `pt-dgt` entry. A landscape of another source
  without a build record stays not recorded.
- The shipped mapping table `pt-cos2025-n4.csv` declares the attribution
  and the licence of the COS (DGT, CC BY 4.0), which the map sheet printed
  as not recorded; the AlphaEarth licence is written CC BY 4.0, as the
  other sources are.
- The example sheet of the documentation is a map of Serra da Lousã (443 km²,
  2024) from a model trained on the 25 landscapes of the panel, in place of
  a model trained on six landscapes during the validation of the toolbox.
- The id of an own typology changed from one fit to the next on several
  threads: k-means varies in the last bits of its centres, and the id is
  the sha256 of the record. The scaler and the centres are now written to
  12 significant digits, so the same fit gives the same id; a typology
  file written before keeps its id and still reads.
- `methods.stats.group_scores` passes `average=None` to scikit-learn's
  `precision_recall_fscore_support`, whose default changes in
  scikit-learn 1.12 and warns from 1.10; no number changes.
- The tests ran against the machine: the disk reserve of a run was checked
  against the free space of the drive of the temporary folder, the system
  drive check assumed drive letters, help was read with the colours that
  Typer forces on GitHub Actions, and the map sheet was read with the
  spelling of fonts without ligatures. They now give the same result on
  any machine, and the golden tables allow float32 rounding (1e-6).
- `methods.stats.paired_gain` took the gains in the order of the aligned
  index and the clusters in the order of the first series: a second series
  in another order put landscapes into the wrong clusters, and a landscape
  scored by one strategy only made every number NaN. The series are now
  paired by landscape, and a landscape without both scores is left out and
  not counted (#61). The hazard test passes series in one order with the
  same landscapes in space; in time, a strategy without a cell in a
  landscape gave NaN before.
- The calibration test was described as split conformal prediction; the
  ensembles behind the other landscapes' errors were trained with the
  tested landscape, which makes it a jackknife calibration with landscapes
  as the unit. `experiments.structure.calibration` and
  [docs/METHOD.md](docs/METHOD.md) say so; no number changes (#61).
- `sfe data download-dgt` wrote a tile that the storage does not hold
  (`NoSuchKey`) into `<area>_failed.txt` by its name only; the line now
  carries the storage error and the object key (#6). Fake-session tests
  cover a new login after a 401 and a transfer that drops, which leaves
  neither the tile nor its `.part` file.
- A fresh install on Python 3.11 failed 75 tests: rasterio 1.4, the last
  release for 3.11, multiplies transforms with `*`, which affine 3 deprecates.
  The `geo` extra keeps affine below 3 on Python 3.11 (#11). Nine findings of
  mypy with the NumPy 2.4 stubs of Python 3.11 are fixed without changing
  behaviour.
- The FTP download of a tile the server refuses (550) left the control
  connection open (urllib does not close it); the connections are now closed
  after every FTP transfer (#11).
- `scripts/install.ps1` installed the newest torch of each index, which gave
  different versions for the CPU and the CUDA build. It now installs one
  pinned version (`-Torch`, 2.11.0) for both, before the lock file, and the
  lock file gains the optional model families XGBoost and TabM.
- `sfe map hazard` without `--forest` and `--cos` looked for the COS 2025
  map under the data root only. It now also looks under the workspace, and
  the error names both sources of forest types and where COS is published.
- `sfe map hazard` with the COS 2025 map wrote a record without the limits,
  the test, the area and the year of the structure map, so its map sheet
  said the record came from an earlier version and gave the licence of the
  forest types as not recorded. The record now carries them, with the
  attribution and licence of COS 2025.
- `scripts/install.ps1` created the environment with Python 3.12, where the
  pinned dependencies of `requirements-lock.txt` (made on Python 3.13) do not
  install. The default is now Python 3.13.
- `sfe data build --from-providers --force` removed the table, rasters and
  record of every pending landscape when it planned the batch, before the
  download cap and the disk check: a refused batch left them without terrain
  and surface. It now removes only the gridded blocks of a landscape, just
  before it is gridded again, and the rest stays until the new files are
  written (issue #93, review).
- An evaluation no longer stops when a training fold holds a single cell of
  a structure type.
- The leave-one-landscape-out test no longer builds every training table at
  once, which ran out of memory with thirty landscapes.
- Point-cloud cover no longer ignores ground returns.
- Terrain northness had the wrong sign in the exploratory code.
- Sentinel-2 reflectance is not offset twice for scenes where the catalogue
  has already removed the offset.
- A study area or coverage with a narrow neck or a spike keeps all its area
  when it is moved to another coordinate system; densifying it whole could
  return it with almost none.
- The cover and height layers that 3.1, 3.3 and 3.6 add to the map are added
  from the band itself (`<raster>\height`), so a saved project draws them
  again when it is reopened; the band layers made before were broken when
  the project was opened from another folder.
- The legend of those cover and height layers reads the stretch they are
  drawn with (0 to 1, 0 to 30) under the band and its unit ("Canopy height,
  m"), not the band's own minimum and maximum under "Value".
- 3.5 Draw Map Sheet no longer opens on "The output exists" for a hazard
  map whose sheet 3.3 or 3.4 drew: its default sheet takes the next free
  name (`_sheet_2.pdf`), as the other defaults do.
- 2.1 Train a Model and 2.2 Test a Model on Unseen Landscapes close their
  messages with "Limits of this model:", not "Limits of this map:": they
  make no map.
- 1.1 Plan a Study Area draws its providers layer with one colour per
  provider, named in the legend, and its tiles (and the footprints of 1.3)
  as outlines; the filled tiles hid the providers.
- A rerun of 1.1, 1.2, 1.3 or 1.4 replaces its GeoPackage layers in the map
  instead of adding them a second time; only the rasters of the map tools
  were recognised before.
- A map in tiles opens the AlphaEarth headers of a UTM zone once, not once
  per tile (about two minutes each), and fetches each block once: the tiles
  of a run share one reader, whose header index and fetched bytes are kept in
  `<workspace>/cache/embeddings/alphaearth/v1/cogs` (2 GB at most, the files
  used longest ago removed first) and serve a resumed run too. The maps are
  the same, byte for byte.
- Reading embeddings no longer retries an error that cannot recover: a
  year outside 2017-2025, a missing tile or a missing optional package is
  raised at once instead of after waits of 20 s and 40 s (10 s and 20 s for
  the yearly readers). Both readers follow one retry policy.
- `data add --laz-dir` finds point clouds whatever the case of their
  extension (`.LAZ`, `.Las`) on a case-sensitive file system, as
  `data build` does; both list the folder through one helper.
- `map train` no longer stops when a structure type has a single training
  cell: its type classifier leaves such types out, and falls back to the
  majority type when fewer than two are left, as the evaluations do.
- The confidence band factor takes the 90% quantile at its exact rank (the
  9th of 10 values, the 2700th of 3000); a cumulative sum just below 0.9
  took the next value up. At level 1 it takes the largest value instead of
  failing.
- The sidecar of a map with confidence bands describes the band the model
  file stores: its level, members and half-width per class of predicted
  value (`class_widths`), with the rule that stretches it. The fixed note,
  which quoted the spread band (49% to 99% in single landscapes), and the
  spread factors are gone; SCIENTIFIC_LIMITS item 9 quotes the stored
  band's worst Portuguese landscape (52%, as in RESULTS).
- The cover groups of the `classes` and `scaling` experiments are defined
  as they are computed: a cell counts in the cover group of its structure
  type (the type's mean cover), so a perfect type classifier scores 100%.
  RESULTS and METHOD defined them by the cell's own cover, and the
  `classes` docstring said the groups came from the training landscapes
  only (they come from every landscape that may train). Both experiments
  record their type-to-group map in the manifest `parameters`
  (`cover_group_of_type`), and `scaling` logs it. No number changes.
- The sidecar warning of `map update` says that the map is on the scale of
  the training pairs' later survey, so the offset between their two surveys
  in stable vegetation is carried into every map. The module no longer
  promises a flag for vegetation unlike the training pairs: only the
  interval is checked (`extrapolation`).
- SCIENTIFIC_LIMITS item 6 and RESULTS ("Keeping an old LiDAR map current",
  "In time: 46 Navarra landscapes") name where the stable-cell cover offset
  between the two Navarra flights comes from: the first-return definition
  of cover meets two sensors with different shares of first returns, while
  the canopy-height-model cover barely moves. Part of the class change and
  of the errors of the unchanged map is the survey's. No number changes.
- `sfe evaluate update --targets` without `cover` scores the targets it is
  given; it stopped on a missing cover prediction. The cover-group score and
  the share of cells switched to the embeddings are reported only when cover
  is a target.
- The `summary.txt` of `sfe evaluate update` shows each strategy once: it
  averaged by the number of training landscapes as well, which differs
  between folds of unequal size, so most strategies appeared twice.
  `results.csv` keeps that number in `k`.
- `--max-train-cells 0` means every cell in `sfe evaluate hazard` and
  `sfe evaluate attribution`, as in the other evaluate commands; it gave an
  empty training sample and the run stopped.
- `sfe evaluate hazard` reports its argument errors as configuration errors
  (exit 2), before it makes the output folder: a `--test` other than space
  or time, `--test time` without `--cells`, an unknown `--forest` and an
  unknown `--predictors`; they exited 3 as data errors, the last two after
  the run had started. A hazard threshold outside its range is a
  configuration error wherever it is checked.
- `sfe map update` takes the map year's columns of `yearly_40m.parquet` by
  name, in any order, and stops with a data error naming the bands of the
  model that a stored year lacks; such a year was fetched again from the
  embedding readers instead.
- The learning-curve figure (`curve.png`) draws every model of the run; the
  palette had three series colours and a fourth model was dropped without a
  word. The palette has a fourth colour, so `sfe figures scaling` takes four
  `--region` and `sfe figures scaling-regions` four `--pool`.
- `sfe evaluate fuels` reads the documented vegetation reading by default
  (`--reading vegetation`): without `--reading` it read the fuel table's
  `fuel_type` alias, which in the tables built so far is the `first`
  reading. An unknown `--reading` is a configuration error (exit 2), and a
  selection without any landscape a data error (exit 3); both ended in a
  traceback. The manifest records the reading.
- The unseen-landscape and transfer intervals of `sfe evaluate structure`
  resample blocks of the block size the manifest records; they used the
  default of 1 km whatever the run's block size. The documented runs used
  that default, so their numbers are unchanged.
- `sfe data add` and `sfe map predict --bbox` report only a malformed
  `--bbox` as a bad `--bbox`; any other error after the box was read was
  reported as "--bbox is not four numbers" too.
- `sfe evaluate structure` checks its inputs before the first fit: the
  land-cover branch on a landscape outside mainland Portugal, a missing COS
  map, baselines or feature table, an unknown `--test-only` name and
  `transfer` without test-only landscapes are refused before any table is
  read and before the run folder is made; they stopped the run after the
  branches before them had been fitted. With two landscapes the predictor
  comparisons say that they skip the unseen test.
- The manifest of `sfe evaluate structure` lists every table the run read:
  the main table of each landscape, pool landscapes included, and the
  baselines and feature tables and the COS map of the branches that read
  them (`<name>/<table>`, `cos`). The manifest of `sfe evaluate hazard`
  lists the main and reference tables of the space test (and the
  baselines with `--predictors sentinel2`); it listed nothing but
  `--cells`.
- The land-cover kappa and linear kappa of `sfe evaluate hazard` are scored on
  the four hazard groups: a land-cover guess outside the groups counted as a
  fifth class in kappa while its interval left those cells out, and an
  absent group shortened the distances of the linear kappa. No guess outside
  the groups occurs in the documented runs, so no number changes.
- The Sentinel-2 scene search of `sfe data baselines` reads every page of
  the catalogue's answer; it read the first 200 scenes only, so a
  landscape-year with more scenes depended on the order the server
  returned them in.
- The Sentinel-2 summary of `sfe data baselines` thins the dates of each
  tile on its own and evenly in time: the 16-date budget was shared by
  every tile of the box, so a tile at the edge could take the dates of the
  tile that covers the landscape (Barroso: 13 dates and none from mid-August
  to late December in 99.3% of the cells), and the dates were thinned by
  list position, so a clear summer kept mostly summer. A datatake imaged in
  two overlapping tiles is averaged per pixel instead of counting twice in
  the percentiles. The documented Sentinel-2 numbers wait for a rerun.
- `sfe data build` grids the terrain and surface of a Portuguese (DGT)
  landscape from its point clouds by the rule of every other source (mean
  ground return, highest first return), on the grid of the published
  models. It took the published models themselves, which come as two
  products (Area in 20 of the 25 landscapes: about the mean first return,
  so canopy heights 1 to 6.6 m low; Point in Arga, Gerês, Alvão, Montesinho
  and Barroso: the lowest ground, which lifts ground returns into the shrub
  layer). `--laz-root` reads the point clouds from `<laz-root>/<name>`
  instead of downloading them; the downloaded ones are kept for the
  gridding and the counting, then deleted unless kept. Each published
  tile's `AREA_OR_POINT` tag and the rule are recorded in
  `dgt_tiles/terrain_products.json`, and a landscape folder without it (one
  built over the published models) is gridded and counted again by the next
  `sfe data build`, with `--force` or without it: its table has no record of
  the rules it was built by, so it counts as built under an earlier rule
  (below). The documented Portuguese numbers wait for a rerun.
- Ground returns count in the lowest height layer whatever their height
  above the terrain, as in the fuel strata: they were binned by height, so
  ground on a slope or above a terrain lower than the returns counted as
  0.5-2 m shrub (40-64% of the shrub returns in Arga, Gerês, Alvão and
  Montesinho). Every count cache records its counting rule
  (`COUNT_RULES`) and a cache of another rule, or of none, is counted
  again; the blocks of provider landscapes are gridded again under the new
  `grid_rule`. The documented shrub and
  structure-type numbers wait for a rerun.
- Heights above ground, of the height layers and of the fuel strata, are
  measured against the terrain interpolated bilinearly between the 2 m
  pixel centres, and the gridded surface is the terrain plus the highest
  first return above it: against the pixel that held each return, bare
  ground of a 35° slope put 12-14% of its returns in the 0.5-2 m layer and
  read 0.8-1 m of canopy, and a 15 m canopy read 15.9-16 m (six of the
  eight Canary landscapes have 52-75% of their pixels steeper than 27°).
  The counting rule moves (`COUNT_RULES`, and with it the `grid_rule` of
  provider landscapes), so the count caches and blocks of the
  earlier rules are counted again, and a Portuguese landscape gridded by
  the earlier surface rule is gridded again. The documented numbers of
  steep landscapes wait for a rerun.
- `sfe data fuels` stops with a data error, naming the landscape and the
  median, when the landscape's ground returns lie more than 0.1 m above its
  terrain model in the median (`MAX_GROUND_OFFSET_M`): over the published
  terrain of Arga, Gerês, Alvão, Montesinho and Barroso, 0.18-0.36 m below
  the ground returns, 34% of the cells changed fuel type and grass became
  low shrubs. The fuel strata keep a histogram of the ground-return
  heights for it (`ground_heights`). The documented fuel-type numbers wait
  for a rerun.
- The tests that hold landscapes out on map coordinates keep their training
  cells 500 m from the cells they predict, as the within test already did
  inside a landscape:
  the unseen, transfer, curve, reliability, classes, calibration and scaling
  experiments of `sfe evaluate structure` and the predictor comparisons, the
  hazard test in space, the fuel test and the attribution folds (training
  blocks touching a held-out block). The "+ 7 Canary" leave-one-out trained
  on the 468 cells that Los Tilos and Barlovento share, and on cells within
  500 m of the held-out landscape; its numbers await a rerun. `sfe data add`
  refuses a box whose grid overlaps or touches that of a registered
  landscape (boxes that only touched were accepted), and reading a registry
  logs every two grids closer than 500 m.
- `sfe evaluate structure --type-reference` names the landscapes that define
  the structure types (recorded as `type_reference` in the manifest's
  parameters), so that runs with different training sets share one
  typology. Without it every landscape that may train defines them, so the
  "+ 7 Canary" run, which trained on the Canary landscapes, scored its types
  against another typology than the "Portugal only" run; its type columns
  await a rerun with the 25 Portuguese landscapes as the reference.
- The novelty of `sfe evaluate attribution`, the distance from a cell to its
  nearest training cells, is measured in the embedding space only, as
  documented; it also read the origin predictors of the common model, which
  still takes them.
- The origin density of `scaling-origin` and `sfe evaluate attribution` is a
  property of the survey: the median, over the survey's pool landscapes, of
  each one's median returns per m² (none for a survey without pool
  landscapes). It was each landscape's own median, so a tested landscape's
  LiDAR counts told the model about its structure.
- The structure types are fitted in double precision whatever `--float32`:
  a single-precision load (every attribution run and every `--float32` run)
  fitted k-means in single precision and gave some cells another type than
  a double-precision run. Only the typology is fitted in double precision:
  with `--float32` the models still train on single-precision inputs.
- The embedding shift of the hybrid strategy in `sfe evaluate update` scales
  each source on its own: the mean over AlphaEarth and TESSERA of the
  length of the change over the mean length of the two vectors. The plain
  distance over both ranked the cells as TESSERA alone, whose vectors are
  about 19 times longer. A shift that is not finite is a data error instead
  of a hybrid that silently keeps the old map.
- The 500 m buffer between training and held-out cells (the held-out
  experiments, the hazard and fuel tests, the attribution folds and the
  unseen-landscape test of a model folder) is measured on the ground: a
  held-out landscape in another CRS than a training landscape, across a
  national or UTM-zone boundary, is carried into the training landscape's
  CRS, and two spellings of one CRS (`epsg:3763`, `EPSG:3763`, its WKT) are
  one CRS. Landscapes of different CRS were never compared, so neighbours
  across such a boundary trained each other's folds; the documented runs
  have no such pair.
- The bands of `sfe map train --confidence` leave each landscape out with
  the 500 m buffer of the calibration experiment: the single model and the
  members of a fold train without the other landscapes' cells within 500 m
  of the landscape left out. They left it out by name only, so a
  neighbouring landscape's cells next to it trained its fold and made its
  errors, and so the bands, too narrow.
- The common model of `sfe evaluate attribution` trains without the pool
  cells within 500 m of a panel cell, as the scaling test does. The pools
  of the documented run lie at least 2 km from the panel, so its numbers do
  not move.
- `sfe figures attribution` refits the attribution folds with the 500 m
  buffer measured in each block's CRS: `blocks.csv` of
  `sfe evaluate attribution` gains a `crs` column. Blocks written before
  that column existed are taken to be in one CRS.
- `sfe evaluate structure --experiments scaling-origin` with `mlp` or `net`
  refuses, before reading any table, a run in which a survey has no pool
  landscape: that survey's landscapes have no origin density, which the
  MLP rejects and the network turned into missing predictions. The error
  names the surveys and says to give their pool registries (or to fit
  trees, which take the missing value).
- The thinning of the Sentinel-2 dates of a tile fills its budget of 16
  whenever the tile has more dates: an evenly spaced time whose nearest
  date another time had taken left its place empty (14 of 16 dates where
  a clear summer has a date every five days); it now takes the unused
  date nearest to it, the times in their order, the earlier date on a tie.
- `sfe data build` without `--force` keeps a built landscape only when it
  was built by the rules of the package: a landscape built under an
  earlier rule, or with no record of its rules, is built again, and the
  log says so and why. The tables of `data build` record the rule of their
  terrain and surface and their counting rule in `targets/rules.json`; the
  rasters of a local or index landscape made by another rule are gridded
  again (they were reused while the counts were redone), and a provider
  landscape whose `build.json` records another `grid_rule` is listed,
  fetched and gridded again like a new one, under the download budget, the
  disk check, cancel and resume. A built landscape was kept whatever rule
  it was built by.
- The warning of grids closer than 500 m that reading registries logs lists
  every such pair, not five, and counts in one line the pairs that are
  copies of one ground (an identical grid: the 25 Portuguese landscapes
  rebuilt from their points, the 50 Navarra landscapes flown twice), which
  are intended; the 75 copies hid the two Canary pairs that are not.
- A Portuguese landscape whose terrain and surface are gridded again never
  keeps the published models where the gridded ones go: they are mosaicked
  to temporary files for their grid only, and `terrain_products.json` is
  removed before the regrid and written after it. A regrid that failed part
  way (a point cloud that did not download) left the published models as
  `mdt_2m.tif` and `mds_2m.tif` beside a record of the point rule, and the
  next build trusted them.
- `sfe data add` (new `--data-root`) refuses a box whose grid meets the
  built grid of a registered landscape, and the close-grid warning of
  `sfe data build` measures the built grids: a Portuguese landscape is built
  on the mosaic of whole published tiles, up to a kilometre past the grid
  of its box, which both used. Copies of one ground are still decided by
  the grid of the registered box.
- The ground-offset check of `sfe data fuels` is two-sided and refuses a
  landscape without ground returns: a terrain more than 0.1 m above the
  ground returns in the median passed (it sinks low vegetation into the
  lowest stratum), and so did a point cloud with no ground return (a median
  of NaN). `sfe evaluate fuels` reads existing fuel tables unchecked, as
  METHOD says.
- A pixel without a first return has no surface and is left out of the
  canopy-height statistics of its cell: it took the terrain, so a canopy
  seen only by later returns read as 0 m (in a sparse Castilla y León
  landscape 19.8% of the pixels; at 0.5 pulse per m² forest height was
  0.35 to 0.56 m low from this alone). The valid fraction of a cell is
  measured on the support of the data (pixels with a kept return of any
  number, or next to one), which the terrain raster now carries as its
  missing values. The cells kept change: a cell without any pixel of first
  return is left out, and pixels that hold only later vegetation returns
  count toward the 80% of the support, so cells at the edges of the data
  can come in. The new column `first_return_fraction` of `table_40m.csv`
  gives the share of pixels with a first return. Both the plain path and
  the block path; the rules move (`SURFACE_RULE`, `COUNT_RULES` and the
  `grid_rule` of provider landscapes; with the overlap rule below,
  `COUNT_RULES` is 5), so earlier builds are built again.
- Every build records, per landscape, the upper bound of the kept returns
  whose pulse's first return was dropped (a noise class), by that class:
  `targets/returns.json` (and the count caches) for `data build`,
  `lost_first` in `build.json` for provider landscapes; above 2% the build
  warns, naming the classes, and without return numbers it says the bound
  is not computed. In the Navarra 2017 survey the bound is 4.2 to 9.3%
  (SCIENTIFIC_LIMITS item 6). The targets do not change.
- The grid rule of provider landscapes (`grid_rule` of `build.json`, and
  the stamp of every block) is made of the rule of the terrain and surface
  and of the counting rule: `mean-ground/highest-first-above-bilinear-terrain/first-returns-only/no-overlap/count-5`.
  It named only the counting rule (it ended in `/5`), so a
  new surface rule without a new counting rule would have reused the
  blocks and tables of the earlier one. Provider landscapes built under
  the earlier string are built again, their tables kept as for any
  earlier rule.
- The relief under the cell maps gives the terrain without a value (off the
  data, where the terrain is now missing: reservoirs, the edges of the
  survey) the value of the nearest pixel that has one. It took the
  landscape's median, which cast a cliff along every such edge.
- Every build records the share of its kept cells with a first return in
  fewer than half of their pixels (`first_return_fraction` below 0.5:
  `sparse_first` in `targets/returns.json`, and in `build.json` for
  provider landscapes) and warns, naming their number, when it exceeds 5%
  of the cells: a cell is kept with one pixel of first return of 400, which
  then gives its height. `first_return_fraction` is the column to filter
  on; the targets do not change.
- The share of kept returns whose first return was dropped (#85) has two
  bounds, and the build warns on the lower one. The bound recorded so far
  was the upper one, which assumes every later return of a pulse with a
  dropped first is kept: in La Palma, where class 12 holds the whole second
  flight line, every return of its pulses, it read 15.8% for `palma_tilos`
  while 0.19% of the pulses lost their first, and every Canary landscape
  would have warned. The count now also keeps the kept later returns and
  the later returns the kept first returns can own; the lower bound is the
  first less the second, the upper the smaller of the first and the later
  returns the dropped first returns could own. Both are recorded
  (`lost_first_lower` and `lost_first_upper` in `targets/returns.json`,
  `lower` and `upper` in the `lost_first` of `build.json`; records of
  before hold only the upper one, as `lost_first_bound` or `bound`) and
  logged, and the warning, above 2% of the lower bound, names the classes
  of the dropped first returns. The count caches and blocks of before are
  counted again; the targets do not change.
- Whether a landscape gives return numbers (`return_numbers` of
  `targets/returns.json` and of `lost_first` in `build.json`) is read over
  every point, flagged as overlap or not, and is that of any of its tiles,
  on both paths. The plain path read it over the points not flagged and
  required it of every tile, so one empty file, or one of a second flight
  line only, made the whole landscape one without return numbers and its
  bound was not computed; the block path already took any block.
- Points flagged as overlap (the LAS 1.4 bit of a second flight line) are
  dropped in every path: the terrain and surface, the return counts, the
  fuel strata and the blocks of provider landscapes (which count them in
  `points.overlap` of `build.json`). A point format without the bit drops
  nothing. No survey on disk sets the bit, so no documented number moves;
  SCIENTIFIC_LIMITS item 7 gives the flight-line overlap limit (cells of two
  lines 0.08 to 0.56 m higher). The rules move (`SURFACE_RULE`,
  `COUNT_RULES` 5, and the `grid_rule` below).
- Sentinel-2 reflectance is floored at one quantum (the scale, 1e-4)
  before the indices: dark pixels of the 2025 scenes fell below zero, and
  232 cells of two landscapes had an index percentile between -11.6 and
  +11.9. An index outside -1 to 1 is left out and counted in the log, a
  band without a scale takes 1e-4 with a note, and the log line of each
  scene names its processing baseline and the offset flag of the
  catalogue. The Sentinel-2 numbers wait for the rerun of the baselines
  (no measurable effect is expected: the hazard control is 74.78% with and
  without those cells).
- When `sfe data build` replaces a table built under an earlier rule (the
  rule rebuilds it, or `--force` does), the earlier table is kept beside
  the new one as `table_40m_legacy.csv`, then `table_40m_legacy_2.csv` and
  so on, never overwritten, with its rule record (`targets/rules.json`, or
  the `build.json` of a provider landscape) and the reason in
  `<name>.rules.json`; the log says where. So is a table that no point
  build wrote, replaced with `--force` in a provider batch. A table of the
  current rule replaced with `--force` is not kept (it is built again the
  same), nor are the rasters of an earlier rule: the build writes those of
  the new rule in their place (a provider build that released its point
  clouds left them beside the new table, where the reference, covariates,
  fuels and hillshade read them).
- A table is vouched for only by the record of the build that wrote it.
  `sfe data build` read only `targets/rules.json`, the provider batch only
  `build.json`, and neither removed the other's: a plain `data build` built
  a landscape of the provider registry again from its own source, on
  another grid, and its `build.json` then vouched for the replaced table on
  the next provider run; a provider rebuild with `--force` left a
  `targets/rules.json` that a later plain build took as current. A plain
  `data build` now skips a table built from the provider registry and says
  so (use `--from-providers`, or `--force` to build it from the landscape's
  own source, which keeps it with its `build.json`); each build removes the
  other's records (`build.json`; `targets/rules.json`,
  `targets/returns.json` and `dgt_tiles/terrain_products.json`) when it
  writes its table, and a table that no point build wrote, replaced with
  `--force` in a provider batch, is kept with its `targets/rules.json`. A
  table that earlier versions left with both records is vouched for by
  neither: a plain build builds it again, a provider batch replaces it only
  with `--force`, and both keep it with both records.
- The side tables of a table built again (`reference_40m.parquet`,
  `covariates_40m.parquet`, `fuel_strata_40m.csv`, `baselines_40m.csv`,
  `extra_40m.csv`, `yearly_40m.parquet`) were skipped as built by their
  commands and kept values of the earlier terrain and cells; the inner
  merge of `sfe evaluate hazard` then dropped cells without a word. When
  the main table is built again under a new rule, or replaced by the other
  build, the side tables that depend on the terrain are set aside under the
  legacy names, with the reason and the main table's record, never
  deleted, and their commands build them again. The tables of the cells'
  values only stay on the same grid while they hold every cell of the new
  table (they are checked once it is written) and are set aside otherwise,
  all of them on another grid. The log names each one.
- The land-cover baseline of `sfe evaluate hazard --test space` gives each
  forest type the most common LiDAR hazard group of that type in the other
  landscapes, at the same thresholds (a tie goes to the lower group). It
  took the most common structure, which need not give the most common
  group when two structures share one, and so was weaker than it should
  be, in favour of the embeddings; its documented numbers await a rerun.
- Nearby landscapes are held out and resampled together: landscapes whose
  boxes lie closer than 5 km form a cluster (single linkage,
  `--cluster-km`; 0 gives each landscape its own), and the folds of
  `sfe evaluate update`, `sfe evaluate trajectory`, the unseen-pair test of
  `sfe map train-update` and the attribution test deal whole clusters. The
  intervals and paired gains of `sfe evaluate hazard` resample clusters,
  with the Wilcoxon test on the clusters' mean gains (the time test takes
  the clusters the update test writes into its cells). The manifests record
  the clusters (`parameters.clusters`; that of `sfe map train-update` when
  it tests, whose model file has them in its test too). With the folds of
  landscapes, 40 of the 46 tested Navarra
  pairs had a pair less than 5 km away in training; fewer clusters than
  folds is now a configuration error. With every landscape its own cluster
  the scores are those of before; the documented numbers await reruns.
- The hybrid strategy of `sfe evaluate update` tunes its threshold on
  out-of-fold predictions of the training landscapes (four inner folds of
  whole clusters, fewer when there are fewer) over the whole range, from
  switching every cell to switching none. It was tuned on the embeddings
  model's in-sample predictions and searched only between the 50th and 99th
  percentiles of the move, so for cover it switched about half of the cells
  in every fold. The documented Hybrid row awaits a rerun.
- In the cluster intervals of `sfe evaluate hazard`, a landscape that the
  clusters do not name is its own cluster, as documented: the landscape
  bootstrap refused such a landscape, and the paired gain returned a
  missing interval and p.
- The `shifted` strategy of the hazard test in time adds the mean change of
  the landscapes outside the landscape's cluster of nearby landscapes, as
  the update test's folds leave them out; it took every other landscape,
  cluster-mates included. With every landscape its own cluster nothing
  changes.
- The folds that deal clusters of nearby landscapes are as even as the
  clusters allow: the largest cluster first, each to the fold with the fewest
  landscapes. Dealt round in a seeded order, the five folds of the Navarra
  pairs tested 7, 10, 12, 4 and 13 landscapes; now 12, 10, 8, 8 and 8.
  Single landscapes keep the folds of before.
- An update model whose pairs all form one cluster at the gap in use is
  saved untested with the reason: `sfe map train-update --test unseen` said
  that each pair lies within 500 m of all the others, which was not the
  cause; it now names the gap and the pairs and says what to do (pairs
  farther away, or a smaller `--cluster-km`). The model file keeps the
  reason (`untested_reason`), and `sfe map update`, tool 3.6 and the sidecar
  of the map give it instead of the advice to train with `--test unseen`.
- The manifest of `sfe evaluate attribution` records the clusters of
  nearby landscapes its folds deal, and that of `sfe map train-update` the
  clusters of its unseen-pair test, as the CHANGELOG said they did: they
  were only in `blocks.csv` and in the model file.

### Removed

The commands, modules and names below were removed during 0.3.0, before
the first public release.

- The eight-family model zoo, nested tuning, CNN and graph models, bootstrap
  calibration simulator, YAML project workflow, table schemas, CHM-only
  targets, tree detection, surface pipeline, fuel-load crosswalk, ArcGIS
  command-builder stub (replaced by the version 1 toolbox above), and the `benchmarks/`
  folder, with their tests, docs and CI workflows.
- The `pydantic` dependency.
- The fire-susceptibility test (`evaluate-susceptibility`,
  `structure_from_embeddings.susceptibility`), added during 0.3.0: it ranked
  the cells that burned in 2025 from land cover, structure or embeddings. It
  measured where fires occurred, not potential fire behaviour, and is
  superseded by `sfe evaluate hazard`.
- The burned areas (`download-burned`, `build-burned`,
  `structure_from_embeddings.burned`), added during 0.3.0: the ICNF burned
  areas 1975-2025, downloaded as served, and the share of each 40 m cell
  burned per year or period. Their only reader was the susceptibility test;
  the files they wrote (`raw/icnf_areas_ardidas/`, `burned_40m.csv`) are no
  longer read.
- The poster figures (`poster-figures`, `structure_from_embeddings.poster`):
  its four figures are drawn by `sfe figures scaling-regions`, `map-age`,
  `attribution` and `model-heads`, from inputs named on the command line.
- The run log: the decorator `provenance.logged_run` and its `RunLog`, which
  no command used; the run manifest is the record of a run.
- Catalog and settings code that no command reached: the AlphaEarth
  ingestion and point-sampling paths (`ingest_alphaearth_embeddings`,
  `AlphaEarthSource`) with `io.write_cog`; the TESSERA point source
  `catalog.tessera` (`sfe data build` still reads TESSERA embeddings); the
  DGT helpers `credentials_from_env` and `has_credentials`, the collection
  lists and layout constants of `catalog.dgt`, `DgtCddClient.collections()`
  and the client's `credentials` argument; the package-level re-exports of
  `catalog` and `lidar`; exit codes 4, 5 and 6 and `SchemaError`; and the
  `Settings.data_dir` and `output_dir` properties.
- Names that only tests used, and branches that no caller reached:
  `structure.structure_types` (use `fit_typology(...).assign`),
  `validation.leave_one_group_out`, `UpdateModel.features`,
  `hazard.STRUCTURES`, `attribution.TERRAIN` (equal to
  `landcover.TERRAIN_COLUMNS`), the `features.EMBEDDING_PREFIXES` re-export,
  the `n_types` argument of `neural.landscape_grids` and the `trees` switch of
  `neural.spatial_test` (the trees control always runs). `within_landscape`
  returns only its scores, and `cos_fractions` and `add_reference_predictors`
  only their table, without the code-to-label dictionary. A model file whose
  confidence bands predate the per-class widths (0.3.0 development snapshots)
  now fails when it draws its bands: retrain it.
- `docs/assets/` (two logos with the old name FuelGeoFM, linked from no
  document).
- The nine-tool research toolbox for ArcGIS Pro, added during 0.3.0
  (`shells/arcgis/research/`: `StructureFromEmbeddings.pyt`, alias
  `sferesearch`, and its helper `sfe_arcgis.py`), with its tests. The
  version 1 toolbox replaces its map tools; the experiments it ran are run
  from the command line (`sfe evaluate structure`, `sfe evaluate hazard` and
  the other `sfe evaluate` commands). Its last version remains in the
  history before its removal.

### Command names in development snapshots

The development snapshots of 0.3.0, like 0.2, used flat command names. Each
exits 2 with a message naming its new path; the options are unchanged,
except `--overwrite`, now `--force`.

| Development snapshot | 0.3.0 |
| --- | --- |
| `sfe landscapes` | `sfe data landscapes` |
| `sfe add-landscape` | `sfe data add` |
| `sfe build` | `sfe data build` |
| `sfe build-baselines` | `sfe data baselines` |
| `sfe build-features` | `sfe data features` |
| `sfe build-yearly` | `sfe data yearly` |
| `sfe build-covariates` | `sfe data covariates` |
| `sfe build-fuels` | `sfe data fuels` |
| `sfe build-reference --overwrite` | `sfe data reference --force` |
| `sfe sample-landscapes` | `sfe data sample` |
| `sfe download-dgt --overwrite` | `sfe data download-dgt --force` |
| `sfe evaluate NAMES --experiments ...` | `sfe evaluate structure NAMES --experiments ...` |
| `sfe evaluate-update` | `sfe evaluate update` |
| `sfe evaluate-hazard` | `sfe evaluate hazard` |
| `sfe evaluate-trajectory` | `sfe evaluate trajectory` |
| `sfe evaluate-spatial` | `sfe evaluate spatial` |
| `sfe evaluate-attribution` | `sfe evaluate attribution` |
| `sfe evaluate-fuels` | `sfe evaluate fuels` |
| `sfe train` | `sfe map train` |
| `sfe predict` | `sfe map predict` |
| `sfe train-update` | `sfe map train-update` |
| `sfe update-map` | `sfe map update` |
| `sfe evaluate-susceptibility` | removed |
| `sfe download-burned` | removed |
| `sfe build-burned` | `sfe data burned` |
| `sfe poster-figures` | removed: `sfe figures scaling-regions`, `map-age`, `attribution`, `model-heads` |

`sfe config init`, `sfe config show` and `sfe version` keep their names.

## 0.2.0

First port: AlphaEarth and TESSERA access, DGT downloader, CHM targets,
spatial block folds and a single-landscape benchmark on Serra de Arga.
