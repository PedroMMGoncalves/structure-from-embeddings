# Command reference

Generated from the command tree by `scripts/cli_reference.py`; do not edit it by hand. After a change
to a command, run `python scripts/cli_reference.py` and commit the result
(`tests/test_docs.py::test_cli_reference_is_current` fails until then).

structure-from-embeddings: canopy structure and structural fire hazard from satellite embeddings and LiDAR.

Every command takes `--help`. A default written in words is resolved when the command runs:
`paths.data` and `paths.outputs` are the settings of [CONFIGURATION.md](CONFIGURATION.md).

## Exit codes

| Code | Meaning |
| ---: | --- |
| 0 | success |
| 1 | unexpected error: a programming error, printed with its traceback |
| 2 | configuration or usage error: a bad option or setting, a missing optional dependency included (the message names the extra to install) |
| 3 | data error: a missing or unreadable table, raster or model file, a batch in which a landscape failed included |
| 4 | not enough disk or memory: the message gives what is needed and what is free |
| 5 | cancelled through the run folder (`cancel.request`); the same command run again resumes |

## Root options

They go before the group: `sfe --run-dir out/map_run --progress events map predict ...`.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run-dir` | Path | none | run folder: lock, progress.jsonl, unit states for resume, cancel.request; a rerun with the same values skips the finished units |
| `--progress` | Progress | `text` | text, or events: also one '@@sfe {json}' line per event on stdout |
| `--threads` | int | none | threads of every numeric library (OMP, MKL, OpenBLAS, numexpr, GDAL, torch, LAZ) [default: the threads of `sfe config set`, else as the environment sets them] |

## Commands

- `sfe version`: Print the package version.
- `sfe data`: Landscapes and their per-cell tables. `landscapes`, `years`, `add`, `build`, `propose`, `plan`, `providers list`, `providers show`, `providers add-local`, `providers fetch`, `baselines`, `sample`, `features`, `yearly`, `covariates`, `fuels`, `reference`, `burned`, `download-dgt`.
- `sfe evaluate`: Experiments and tests behind the documented results. `structure`, `update`, `hazard`, `trajectory`, `attribution`, `spatial`, `fuels`, `hazard-heads prepare`, `hazard-heads build-baselines`, `hazard-heads fit`, `hazard-heads report`, `hazard-heads confirm`, `hazard-heads compare`, `hazard-heads yearly-embeddings`, `hazard-heads transfer`, `hazard-heads intervals`.
- `sfe map`: Model files and map products. `train`, `test`, `models`, `predict`, `train-update`, `update`, `hazard`, `forest-table`.
- `sfe figures`: Figures from saved runs and maps, one PNG each. `map-sheet`, `curve`, `layers`, `prediction`, `scaling`, `scaling-regions`, `map-age`, `attribution`, `model-heads`, `landscape-maps`, `study-area`, `hazard-maps`, `hazard-landscapes`, `update-plane`, `update-maps`.
- `sfe config`: Layered settings and credentials; the check of a machine. `init`, `show`, `set`, `check`, `accounts list`, `accounts set`, `accounts test`, `accounts remove`.

### `sfe version`

`sfe version [OPTIONS]`

Print the package version.

## `sfe data`

Landscapes and their per-cell tables.

### `sfe data landscapes`

`sfe data landscapes [OPTIONS]`

List the registered landscapes and whether their table is built.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data years`

`sfe data years [OPTIONS]`

List the embedding years: the years a map can be made for and a landscape can be paired with.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data add`

`sfe data add [NAME] [OPTIONS]`

Register a new landscape, or the landscapes of a polygon layer (--aoi).

Without --laz-dir it is a landscape covered by the Portuguese national
LiDAR, downloaded by `sfe data build`. With --laz-dir it uses the point
clouds in that folder; the box and the CRS are read from the files when
not given. With --aoi each feature is a landscape, split where it crosses
providers or surveys (`<name>_<provider>`), with its polygon, provider
and survey; `sfe data build` grids it from the provider's point clouds.
A box is refused when its grid overlaps or touches that of a registered
landscape: the built grid of one that --data-root holds (a Portuguese
landscape is built on whole tiles, past its box), else the grid of its box.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAME]` | str | none | short name: lower-case letters, digits or '_'; with --aoi, the name of the whole layer |
| `--year` | int | none | LiDAR flight year; with --aoi, optional: the provider's index or survey gives it, and the build takes it from the points |
| `--bbox` | str | `""` | min_lon,min_lat,max_lon,max_lat in WGS84; optional with --laz-dir |
| `--label` | str | `""` | display name |
| `--laz-dir` | Path | none | folder of LAS/LAZ files you downloaded (any survey) |
| `--crs` | str | `""` | projected CRS of those files, in metres, as EPSG:n; read from them if absent |
| `--test-only` | flag | off | never train on this landscape; only test on it |
| `--min-returns` | int | `0` | returns a cell needs to be scored; 0 keeps the default of 2000 |
| `--registry` | Path | `configs/landscapes.yaml` | registry file to append to |
| `--aoi` | Path | none | polygon layer: one landscape per feature (--name-field), or the whole layer as NAME, gridded from the point clouds of the provider registry |
| `--aoi-layer` | str | none | layer of --aoi [default: the first] |
| `--name-field` | str | none | with --aoi: the field of the landscape names [default: name, when the layer has it] |
| `--provider` | str | `auto` | with --aoi: a provider id, or auto: every provider |
| `--survey` | str | `latest` | with --aoi: a survey id of the provider, or latest |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data build`

`sfe data build [NAMES...] [OPTIONS]`

Download LiDAR and embeddings and build the analysis table of each landscape.

A landscape that fails is reported and the others still run; the command
then exits with an error naming the failures. Landscapes added with
`sfe data add --aoi` (and every landscape with --from-providers) are
gridded from the point clouds of their provider: the tiles are listed,
fetched into `<workspace>/lidar`, verified, gridded in 1 km blocks that a
rerun resumes, and released unless kept; `<data-root>/landscapes.gpkg`
gives their status. Without --force a built landscape is kept only when it
was built by the rules of the package; one built under an earlier rule (or
with no record of its rules) is built again, downloading its point clouds
again where they were released, and the log says why. The table it
replaces (also with --force) is kept beside it as table_40m_legacy.csv
(then _legacy_2, ...), with its rule record; the rasters are not kept
(the build writes those of the new rule in their place). Its side tables are set aside the same way (moved to
their legacy names) so that their commands build them again: those of
the terrain at once, those of the cells' values only (baselines, extra
features, yearly embeddings) on another grid or when they miss a cell of
the new table; the log names them.
A table is vouched for only by the record of the build that wrote it:
without --from-providers a table built from the provider registry is
skipped, and the log says so (use --from-providers, or --force to build
it from the landscape's own source, which keeps it as above); a table
with the records of both builds is built again. Every build keeps what
can be extracted from the point clouds (DATA.md, kept products); a table
missing, or built again, is made from them when they follow the rules,
with no point cloud, download or login, and --force reads the point
clouds again (they must be there, or downloaded again); by
default (--cell-sizes 40,20,10) the tables of 20 and 10 m cells are then
made from them in the same run, in the data roots <data-root>/cells_20m
and cells_10m, and a landscape without kept products is skipped there.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--force` | flag | off | rebuild even when the table exists |
| `--project-root` | Path | none | project folder whose config/local holds the project's settings and credentials [default: SFE_PROJECT, else the working directory] |
| `--names-from` | Path | none | also the landscapes named in this JSON result of `sfe data add --aoi` |
| `--max-download-gb` | float | `20.0` | provider landscapes: the most to download, GB; above it the build is refused (exit 4) |
| `--allow-above-budget` | flag | off | download even when the total is above --max-download-gb |
| `--keep-point-clouds`, `--no-keep-point-clouds` | flag | off | keep the downloaded point clouds (the 2 m terrain and surface and the 10 m counts are kept by every build) [default: for provider landscapes the setting of `sfe config set`, for the others no] |
| `--from-providers` | flag | off | grid every landscape from the point clouds of the provider registry by the one rule of lidar/blocks.py (mean ground return, highest first return) on the grid of its box, also the DGT landscapes, which otherwise keep the grid of the published DGT terrain tiles |
| `--cell-sizes` | str | `40,20,10` | the cell sizes of the tables, of 10, 20 and 40 m: the 40 m table is built in every case, and the 20 and 10 m tables named are made in the same run from the products the 40 m build keeps, without the point clouds, in <data-root>/cells_20m and cells_10m [default: all three; 40 for the 40 m table alone] |
| `--laz-root` | Path | none | DGT landscapes: read the point clouds from <laz-root>/<name> (the files that overlap the landscape's grid) instead of downloading them; they are never deleted |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data propose`

`sfe data propose [OPTIONS]`

Propose LiDAR landscapes inside a study area: squares on the 40 m lattice, each inside one survey.

The squares are drawn at random with the seed, wholly inside the area and
inside the part of one provider's survey (where its tiles are, when its
index is on disk), at least 1 km apart, and with at least --min-forest of
their cells in a forest type when a forest layer is given, and 1 km away
from the landscapes of --registry, if given. The output is a
polygon layer to edit and then build with `sfe data add --aoi` and `sfe
data build`. Nothing is downloaded and no request is made.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--aoi` | Path | required | polygon layer of the study area |
| `--aoi-layer` | str | none | layer of --aoi [default: the first] |
| `--n` | int | `12` | number of landscapes, 1 to 100; tool 1.2 asks for 3 or more, the landscapes the unseen-landscape test of a model needs |
| `--size-km` | float | `2.0` | side of the squares in km, 0.4 to 5, a multiple of 0.04 |
| `--seed` | int | `2027` | seed of the random draw |
| `--prefix` | str | none | first part of the landscape names, written in lower case with '_' [default: the layer name of --aoi] |
| `--forest` | Path | none | forest polygon layer, with --forest-field and --forest-table |
| `--forest-layer` | str | none | layer of --forest [default: the first] |
| `--forest-field` | str | none | field of --forest with the forest types |
| `--forest-table` | Path | none | CSV value,hazard_type[,label] from the field's values to hazard types (sfe map forest-table writes one) |
| `--min-forest` | float | `0.5` | least share of a square's cells in a forest type |
| `--registry` | Path | none | landscape registry whose landscapes the squares keep 1 km away from (tool 1.2: the workspace's) |
| `--data-root` | Path | none | folder of the built landscapes of --registry, whose built grids are then used |
| `--output` | Path | required | GeoPackage to write (layer landscapes) |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data plan`

`sfe data plan [OPTIONS]`

Plan a study area: which providers serve it, with what share and years, what LiDAR it would download.

Nothing is downloaded and no request is made: tiles are listed where the
index is on disk (local folders, the shipped tile lists), and sizes come
from the index or from the entry's nominal bytes per km2.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--aoi` | Path | required | polygon layer of the study area (GeoPackage, shapefile, file geodatabase) |
| `--aoi-layer` | str | none | layer of --aoi [default: the first] |
| `--years` | str | `""` | years to map, separated by commas [default: the latest embedding year] |
| `--crs` | str | `auto` | grid CRS, projected in metres, or auto: the grid CRS of the provider with the largest share, else the UTM zone of the centre |
| `--output` | Path | required | GeoPackage to write, with the layers parts, tiles and uncovered |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data providers list`

`sfe data providers list [OPTIONS]`

List the LiDAR providers: the shipped entries and those of the workspace, highest priority first.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data providers show`

`sfe data providers show PROVIDER_ID [OPTIONS]`

Show one provider entry: its surveys and indexes, access, CRS, classes, licence and coverage.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `PROVIDER_ID` | str | required | provider id, e.g. pt-dgt |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data providers add-local`

`sfe data providers add-local NAME [OPTIONS]`

Register a folder of your own point clouds as the provider local-NAME of the workspace.

The header of every file gives its footprint, written to
`<workspace>/providers/local-NAME_index.gpkg`, and the entry
`local-NAME.yaml`. Local entries serve their footprints before any other
provider. The files are never changed, moved or deleted.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `NAME` | str | required | 3-40 lower-case letters, digits or '-', a letter or digit at both ends; the provider id is local-NAME |
| `--folder` | Path | required | folder of LAS, LAZ or COPC files, read in place |
| `--recursive` | flag | off | also the files of its subfolders |
| `--crs` | str | none | projected CRS of the files, in metres, as EPSG:n [default: from the headers] |
| `--year` | int | none | flight year [default: from the GPS time of the points] |
| `--ground` | str | `2` | ground classes, separated by commas |
| `--exclude` | str | `7,18` | classes to leave out (noise, overlap), separated by commas |
| `--force` | flag | off | replace the local entry of this name, e.g. after the folder changed |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data providers fetch`

`sfe data providers fetch PROVIDER_ID [OPTIONS]`

Fetch the point-cloud tiles of a provider that meet a box into the workspace, verified and resumable.

The tiles come from the provider's index (read online when it needs a
request, and kept for 30 days in `<workspace>/cache/index`) and go to
`<workspace>/lidar/<provider>/<survey>`, where every landscape finds
them. A rerun skips the files already there and resumes a transfer that
stopped. A provider with accounts logs in once (0.2 Manage Accounts). The disk
above the reserve of `sfe config set` and `--max-download-gb` are checked
before the first byte (exit 4); tiles that fail are named (exit 3).
Local entries are read in place: nothing is fetched.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `PROVIDER_ID` | str | required | provider id (sfe data providers list) |
| `--bbox` | str | required | min_lon,min_lat,max_lon,max_lat in EPSG:4326 |
| `--survey` | str | `latest` | survey id of the provider, or latest |
| `--max-download-gb` | float | `20.0` | the most to download, GB; above it the fetch is refused (exit 4) |
| `--allow-above-budget` | flag | off | download even when the total is above --max-download-gb |
| `--dry-run` | flag | off | list the tiles and their size; nothing is downloaded |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe data baselines`

`sfe data baselines [NAMES...] [OPTIONS]`

Research: Add the Sentinel-2 and public height-map baselines for built landscapes.

Downloads the ETH 2020 canopy-height tiles (about 400 MB each, two for
mainland Portugal) to the height-map cache on first use. A tile the server
answers with an empty or unreadable file is not kept, and the cells it
covers get no height-map value.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--force` | flag | off | rebuild even when the table exists |
| `--height-map-cache` | Path | <data-root>/raw/eth_chm | folder of the ETH height-map tiles |

### `sfe data sample`

`sfe data sample [OPTIONS]`

Research: Draw random landscapes for the scaling test and write them to a new registry.

The boxes avoid every landscape in the given registries. The output is
never overwritten without --force: the boxes must stay fixed once scored.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--n` | int | required | number of landscapes to draw |
| `--output` | Path | required | registry to write, e.g. configs/landscapes_pool.yaml |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--seed` | int | `2027` |  |
| `--min-wildland` | float | `0.5` | least share of wild cover |
| `--panel-gap-km` | float | `5.0` | least distance to existing boxes |
| `--region` | str | `portugal` | portugal (COS + DGT survey), or a region with listed tiles and WorldCover: castilla-leon, navarra, catalunya, la-palma, la-gomera, euskadi |
| `--laz-index` | str | none | override the region's tile list |
| `--box-size` | float | `1.0` | box size relative to the standard 0.05 x 0.045 degrees (e.g. 0.5 on islands) |
| `--max-candidates` | int | none | boxes to try before stopping [default: 40 per box asked] |
| `--prefix` | str | none | first letters of the names, to keep a second draw apart from the first |
| `--force` | flag | off | overwrite the output registry |

### `sfe data features`

`sfe data features [NAMES...] [OPTIONS]`

Research: Add within-cell spread and multi-year embeddings for built landscapes.

A landscape that fails is reported and the others still run; the command
then exits with an error naming the failures.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--years-either-side` | int | `1` | years before and after the flight for the multi-year mean |
| `--force` | flag | off | rebuild even when the table exists |

### `sfe data yearly`

`sfe data yearly [NAMES...] [OPTIONS]`

Research: Read the embeddings of every year in a range on each landscape's grid.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--years` | str | required | first-last, e.g. 2017-2024 |
| `--force` | flag | off | rebuild even when the table exists |

### `sfe data covariates`

`sfe data covariates [NAMES...] [OPTIONS]`

Research: Terrain, CHELSA climate and SoilGrids soil for every cell, for the attribution test.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built non-pool ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--force` | flag | off | rebuild even when the table exists |

### `sfe data fuels`

`sfe data fuels [NAMES...] [OPTIONS]`

Research: Count fuel strata from the point clouds and classify the Prometheus fuel types.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built ones with point clouds when omitted |
| `--laz-root` | Path | required | folder with one sub-folder of LAS/LAZ files per landscape |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |

### `sfe data reference`

`sfe data reference [NAMES...] [OPTIONS]`

Research: Dominant COS class and terrain per 40 m cell (reference_40m.parquet).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built Portuguese ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--cos` | Path | none | COS GeoPackage [default: <data-root>/raw/cos/cos2025v1.gpkg] |
| `--force` | flag | off | rebuild even when the table exists |

### `sfe data burned`

`sfe data burned [NAMES...] [OPTIONS]`

Research: Share of each 40 m cell burned in each year or period, from the ICNF layers (burned_40m.csv).

The fire history of the hazard heads reads it (years before the survey
only). The layers cover mainland Portugal (EPSG:3763): a grid in another
CRS is refused, and without names only the Portuguese landscapes run.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built Portuguese ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--layers` | Path | <data-root>/raw/icnf_areas_ardidas | folder of the ICNF burned-area layers (ardida_<period>.zip) |
| `--force` | flag | off | rebuild even when the table exists |

### `sfe data download-dgt`

`sfe data download-dgt [OPTIONS]`

Research: Download DGT CDD tiles for a WGS84 bbox or an AOI (layered credentials).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--bbox` | str | none | min_lon,min_lat,max_lon,max_lat in WGS84; or use --aoi |
| `--aoi` | Path | none |  |
| `--output` | Path | `dgt_data` |  |
| `--collections` | str | `MDT-2m,MDS-2m` |  |
| `--flat` | flag | off | one folder, no per-product subfolders |
| `--force` | flag | off | overwrite files that exist |
| `--dry-run` | flag | off |  |
| `--area-name` | str | none |  |
| `--project-root` | Path | none | project folder whose config/local holds the project's settings and credentials [default: SFE_PROJECT, else the working directory] |

## `sfe evaluate`

Experiments and tests behind the documented results.

### `sfe evaluate structure`

`sfe evaluate structure [NAMES...] [OPTIONS]`

Run the experiments and write scores, figures and a manifest.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all when omitted |
| `--experiments` | str | `within,unseen` | comma list of: within, unseen, transfer, curve, sources, landcover, baselines, layers, features, reliability, classes, calibration, scaling, scaling-origin |
| `--models` | str | `ridge,trees` | comma list of: ridge, trees, mlp, net |
| `--output` | Path | paths.outputs/evaluation |  |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--cos` | Path | none | COS land-cover GeoPackage [default: <data-root>/raw/cos/cos2025v1.gpkg] |
| `--max-train-cells` | int | `6000` | cells per training landscape for the slower models; 0 for all |
| `--jobs` | int | `1` | worker processes for the model fits; scores do not depend on it |
| `--test-only` | str | `""` | comma list of landscapes never used for training; scored by the transfer experiment |
| `--type-reference` | str | `""` | comma list of the landscapes that define the structure types; empty: every selected landscape that is neither test-only nor pool. The same list gives runs with different training sets one typology |
| `--float32` | flag | off | read the tables in single precision (half the memory) |
| `--save-cells` | flag | off | also write the held-out predictions of every model (cells.parquet) and the structure types (types.csv); needs unseen or transfer |

### `sfe evaluate update`

`sfe evaluate update [OPTIONS]`

Test updating an old LiDAR map with embeddings, on landscapes flown twice.

The folds deal whole clusters of nearby pairs (boxes closer than
--cluster-km); the manifest records the clusters.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--pair-suffix` | str | required | old flight of X is named X<suffix>, e.g. _2017 |
| `--output` | Path | paths.outputs/update |  |
| `--model` | str | `trees` | ridge, trees, mlp or net |
| `--folds` | int | `5` | landscape folds |
| `--targets` | str | `cover,height,shrub` | comma list of structure targets |
| `--save-cells` | flag | off | also write every held-out cell's predictions to cells.parquet |
| `--cluster-km` | float | `5.0` | pairs whose boxes lie closer than this (km) form a cluster, held out together; 0: each pair alone |

### `sfe evaluate hazard`

`sfe evaluate hazard [OPTIONS]`

Score the structural fire hazard groups of Fernandes (2009) in space or in time.

Space: each landscape not marked test-only is held out in turn and its
forest cells (COS 2025, `sfe data reference`) are classified from the
predicted and from the LiDAR cover and height; the land-cover baseline
gives each forest type its most common LiDAR hazard group in the other
landscapes, at the same thresholds. Time: the per-cell predictions of `sfe evaluate update
--save-cells` are classified into mapped classes and scored against the
new flight. Every score is repeated for 40/50/60% cover and 6/8/10 m.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--test` | str | `space` | space (landscapes held out in turn) or time (an old map updated) |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--cells` | Path | none | score saved per-cell predictions instead of fitting: the cells.parquet of an earlier space run, or of `sfe evaluate update --save-cells` (required for --test time) |
| `--output` | Path | paths.outputs/hazard |  |
| `--model` | str | `trees` | ridge, trees, mlp or net (space test) |
| `--max-train-cells` | int | `6000` | training cells per landscape (space test); 0 for all |
| `--predictors` | str | `embeddings` | space test: embeddings (both), alphaearth, tessera or sentinel2 (needs `sfe data baselines`) |
| `--forest` | str | `diverse` | forest type given to every cell (time test) |
| `--bootstrap` | int | `2000` | bootstrap replicates over landscapes |

### `sfe evaluate trajectory`

`sfe evaluate trajectory [OPTIONS]`

Map age and the full yearly trajectory, on landscapes flown twice.

The folds deal whole clusters of nearby pairs (boxes closer than
--cluster-km); the manifest records the clusters.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--pair-suffix` | str | required | old flight of X is named X<suffix>, e.g. _2017 |
| `--years` | str | required | first-last, the years of the two flights |
| `--output` | Path | paths.outputs/trajectory |  |
| `--model` | str | `trees` | ridge, trees, mlp or net |
| `--neural` | flag | off | add the temporal transformer (needs torch) |
| `--folds` | int | `5` | landscape folds |
| `--cluster-km` | float | `5.0` | pairs whose boxes lie closer than this (km) form a cluster, held out together; 0: each pair alone |

### `sfe evaluate attribution`

`sfe evaluate attribution [OPTIONS]`

Relate the common model's errors to vegetation, climate, soil, terrain and novelty.

The folds deal whole clusters of nearby landscapes (boxes closer than
5 km); the manifest records the clusters.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--output` | Path | paths.outputs/attribution |  |
| `--max-train-cells` | int | `3000` | cells per pool landscape; 0 for all |

### `sfe evaluate spatial`

`sfe evaluate spatial [NAMES...] [OPTIONS]`

Leave-one-landscape-out: a CNN on the embedding grid against per-cell models (needs torch).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all built ones when omitted |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--output` | Path | paths.outputs/spatial |  |
| `--steps` | int | `1500` | training steps of each network |

### `sfe evaluate fuels`

`sfe evaluate fuels [NAMES...] [OPTIONS]`

Leave-one-landscape-out: Prometheus fuel types from the embeddings.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | landscape names; all with a fuel table when omitted |
| `--models` | str | `trees` | comma list of: trees, mlp, net |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--max-train-cells` | int | `6000` | cells per training landscape; 0 for all |
| `--reading` | str | `vegetation` | all, vegetation or first: the reading of the fuel rules |
| `--output` | Path | paths.outputs/fuels |  |

### `sfe evaluate hazard-heads prepare`

`sfe evaluate hazard-heads prepare [OPTIONS]`

Prepare the base: panel, reserve pool, bases b_ (150 reserve landscapes) and c_ (all), trajectories, 10 m.

Further steps: transfer (the base t_ of the transfer regions and its
trajectories), nav (the diagnostic base bn_: b_ and the Navarra cells of
t_), baselines and baselines-full (Sentinel-2 and ETH height of b_ and
c_, from the baselines tables of build-baselines); trajpast,
trajpast-full and trajpast-transfer (the trajectory of the years up to
the survey of b_, c_ and t_); seq and seq-full (the yearly sequences of
b_ and c_ for the temporal head); targeted-reference, targeted-burned,
targeted, targeted-traj, targeted-trajpast, targeted-seq, bt, ct and
targeted-shares (the targeted landscapes of #104: their reference and
burned tables, the base tg_, its trajectories and sequences, the bases
bt_ = b_ + tg_ and ct_ = c_ + tg_, and their shares of closed and low
cells against the random reserve). The retained head is the temporal
head on ct_. A step whose output exists is skipped unless --force is
given.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--steps` | str | `panel,pool,base,full,traj,traj-full,fine` | comma list of: panel, pool, base, full, traj, traj-full, fine, trajpast, trajpast-full, transfer, trajpast-transfer, nav, baselines, baselines-full, seq, seq-full, targeted-reference, targeted-burned, targeted, targeted-traj, targeted-trajpast, targeted-seq, bt, ct, targeted-shares; run in this order |
| `--data-root` | Path, repeatable | [hazard_heads] data_roots, else paths.data | folder of built landscapes; repeat for several, searched in order |
| `--reference-root` | Path | [hazard_heads] reference_root, else the first data root | folder of <name>/reference_40m.parquet, burned_40m.csv and baselines_40m.csv |
| `--yearly-root` | Path, repeatable | [hazard_heads] yearly_root | folder of <name>/embeddings_10m_<year>.npz; repeat for several, searched in order |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |
| `--store-folder` | Path | the work folder | where the large files of the steps traj*, trajpast*, seq*, targeted*, bt and ct go |
| `--workers` | int | `3` | threads decoding the yearly files (step seq) |
| `--disk-floor` | float | `50.0` | free space in GiB the steps seq* leave on the disk of the store folder |
| `--cos` | Path | <reference root>/raw/cos/cos2025v1.gpkg | COS 2025 GeoPackage (step targeted-reference) |
| `--burned-layers` | Path | <reference root>/raw/icnf_areas_ardidas | folder of the ICNF burned-area layers (step targeted-burned) |
| `--force` | flag | off | redo a step whose output exists |

### `sfe evaluate hazard-heads build-baselines`

`sfe evaluate hazard-heads build-baselines [OPTIONS]`

Build baselines_40m.csv (Sentinel-2, ETH 2020 height) of the reserve landscapes of the bases b_ and c_.

The tables are written beside each landscape's main table, in the first
data root that holds it (the work of `sfe data baselines`, over several
roots); a table that exists is kept. Start several processes with
--lane 0..n-1 --lanes n; STOP_BASELINES in the work folder stops them.
A height-map tile the server answers with an empty file leaves the
height columns of its cells missing; a landscape that fails is listed
and the others go on. Then run prepare --steps baselines,baselines-full.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--lane` | int | `0` | this process takes every --lanes-th landscape from --lane |
| `--lanes` | int | `1` | processes sharing the landscapes |
| `--height-map-cache` | Path | <data root>/raw/eth_chm | folder of the ETH height-map tiles |
| `--data-root` | Path, repeatable | [hazard_heads] data_roots, else paths.data | folder of built landscapes; repeat for several, searched in order |
| `--reference-root` | Path | [hazard_heads] reference_root, else the first data root | folder of <name>/reference_40m.parquet, burned_40m.csv and baselines_40m.csv |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |

### `sfe evaluate hazard-heads fit`

`sfe evaluate hazard-heads fit [NAMES...] [OPTIONS]`

Fit variants by name, or, without names, take every variant nobody has fitted or claimed.

Every fit waits until the memory the variant needs (gb, default 14)
plus 4 GiB is free, and none starts while the work folder holds
STOP_BATTERY. A worker claims a variant (claims/<name>); several workers
may share one work folder. Network variants need torch (the nn extra).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `[NAMES...]` | str | none | variants to fit; none: take every variant left, as a worker |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |

### `sfe evaluate hazard-heads report`

`sfe evaluate hazard-heads report [OPTIONS]`

Write battery.csv: the measures of the reference and of every variant fitted, on the panel test.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |

### `sfe evaluate hazard-heads confirm`

`sfe evaluate hazard-heads confirm [OPTIONS]`

Fit the confirmation runs that are missing, then write confirm.csv (held-out reserve landscapes).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |
| `--table-only` | flag | off | write confirm.csv from the runs that exist; fit none |

### `sfe evaluate hazard-heads compare`

`sfe evaluate hazard-heads compare [OPTIONS]`

Write compare.csv and compare_pairs.csv: seed means of named rows on the panel test, and paired intervals.

The rows (label: runs whose predictions are averaged) and the pairs
(first minus second, landscape-block bootstrap) are the compare section
of the variants file; a row with a missing run is left out.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |
| `--draws` | int | `2000` | bootstrap draws of whole landscapes |

### `sfe evaluate hazard-heads yearly-embeddings`

`sfe evaluate hazard-heads yearly-embeddings [OPTIONS]`

Keep the embeddings of every year 2017-2025 at 10 m beside the flight year, into the first yearly root.

For each landscape whose flight-year embeddings are kept under a data
root (embeddings_10m.npz), the other years are read on the same grid and
written to <yearly root>/<name>/embeddings_10m_<year>.npz; a year the
source does not have is recorded as missing_<year>.txt. A rerun skips
what exists; one landscape and year at a time; <yearly root>/STOP or less
than 40 GB free stops the run. Run several processes on disjoint --only
lists, as many as the providers allow.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--registry` | Path, repeatable | required | landscape registry (YAML); repeat for several |
| `--only` | str | `""` | comma list of landscapes; empty: every landscape of the registries |
| `--check` | flag | off | read the flight year again and compare it; write nothing |
| `--data-root` | Path, repeatable | [hazard_heads] data_roots, else paths.data | folder of built landscapes; repeat for several, searched in order |
| `--yearly-root` | Path, repeatable | [hazard_heads] yearly_root | folder of <name>/embeddings_10m_<year>.npz; repeat for several, searched in order |

### `sfe evaluate hazard-heads transfer`

`sfe evaluate hazard-heads transfer [OPTIONS]`

Fit the transfer runs that are missing, then write transfer.csv (structure measures by transfer region).

A transfer run trains on Portugal and is scored on the base t_ (Spain,
Navarra, the Canary Islands); a run whose training holds a landscape of
t_ is refused unless marked diagnostic, and its rows say so.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |
| `--table-only` | flag | off | write transfer.csv from the runs that exist; fit none |

### `sfe evaluate hazard-heads intervals`

`sfe evaluate hazard-heads intervals [OPTIONS]`

Write intervals_panel.csv and intervals_confirm.csv: landscape-block bootstrap of the main rows.

A table whose section in the variants file lists pairs of rows also
writes intervals_<table>_pairs.csv: the paired intervals of the first row
of each pair minus the second.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--work` | Path | paths.outputs/hazard_heads | the folder of the base, the predictions and the tables |
| `--variants` | Path | the variants.yaml of the package | variants file (YAML) |
| `--tables` | str | `panel,confirm` | comma list of: panel, confirm |
| `--draws` | int | `2000` | bootstrap draws of whole landscapes |

## `sfe map`

Model files and map products.

### `sfe map train`

`sfe map train [OPTIONS]`

Train once and save the model, so `sfe map predict --model-file` can reuse it.

A `.sfemodel` output is a model folder: any family of the registry, its
typology, its card, and its unseen-landscape test, which informs and
never blocks (fewer than 3 landscapes: trained but untested). Any other
output is a model file of earlier versions (ridge, trees, mlp or net).
With --run-dir, a model folder that finished with the same values is kept.

--inputs adds context inputs beside the embeddings: study for those of the
model the study retained (with --model temporal), or a comma list of ctx
(neighbourhood), type (forest type, from --forest), fire (fire history,
from --burned), terrain (from --dem) and years (the yearly embeddings,
temporal only). Its maps read the same inputs (sfe map predict --aoi).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--output` | Path | required | model folder to write, e.g. models/hgb.sfemodel; or a model file, e.g. models/trees.joblib |
| `--train-on` | str | `""` | comma list of landscapes; all built ones when empty |
| `--model` | str | `trees` | family: auto, ridge, rf, hgb, xgb, lgbm, knn, mlp, net, tabm, temporal, trees or mlp-sk (a .joblib file: ridge, trees, mlp or net, the kinds of earlier versions) |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--max-train-cells` | int | `6000` | cells per training landscape; 0 for all |
| `--confidence` | int | `0` | ensemble members for 90% bands of cover and height (e.g. 5); 0 for none |
| `--params` | str | `""` | model folder: settings of the family, 'name=value; ...' |
| `--typology` | str | `own` | model folder: own (fitted on the training landscapes), project, or the typology.json of an earlier model |
| `--test` | str | `unseen` | model folder: unseen (the unseen-landscape test) or none |
| `--forest` | Path | none | model folder: forest-type polygon layer for the hazard part of the test |
| `--forest-layer` | str | none | layer of --forest [default: the first] |
| `--forest-field` | str | none | field of --forest with the forest types [default: the field a shipped mapping table declares] |
| `--forest-table` | Path | none | CSV value,hazard_type[,label] from the field's values to hazard types (sfe map forest-table writes one) [default: the shipped table that declares the field] |
| `--inputs` | str | `""` | context inputs beside the embeddings: study (those of the retained model, with --model temporal) or a comma list of ctx, type, fire, terrain, years; none when empty |
| `--burned` | Path | none | burned areas for the fire inputs: a polygon layer with a year field (--burned-field), or a folder of zipped burned-area layers, one per period (ardida_<period>.zip) |
| `--burned-field` | str | none | field of --burned with the year of each fire |
| `--dem` | str | `copernicus` | terrain model for the terrain inputs: copernicus (Copernicus DEM GLO-30, read online) or a raster file |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |
| `--force` | flag | off | with --run-dir: forget what the run folder kept of earlier runs and start again |

### `sfe map test`

`sfe map test [OPTIONS]`

Test a model folder on unseen landscapes again: test.json, the card and a manifest are written into it.

Each training landscape is predicted by the same family, settings, cap
and typology trained on the others, without their cells within 500 m of
it. The test informs; it never changes the model.

A model with context inputs (sfe map train --inputs) names its sources
without the folders of the computer that trained it: give again those it
reads, --forest (forest type, and the hazard part), --burned and a --dem
file; the Copernicus DEM and the tables of the package need nothing.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--model-file` | Path | required | model folder (.sfemodel) written by `sfe map train` |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--forest` | Path | none | forest-type polygon layer for the hazard part of the test |
| `--forest-layer` | str | none | layer of --forest [default: the first] |
| `--forest-field` | str | none | field of --forest with the forest types [default: the field a shipped mapping table declares] |
| `--forest-table` | Path | none | CSV value,hazard_type[,label] from the field's values to hazard types (sfe map forest-table writes one) [default: the shipped table that declares the field] |
| `--burned` | Path | none | burned areas for the fire inputs: a polygon layer with a year field (--burned-field), or a folder of zipped burned-area layers, one per period (ardida_<period>.zip) |
| `--burned-field` | str | none | field of --burned with the year of each fire |
| `--dem` | str | `""` | terrain model for the terrain inputs: copernicus (Copernicus DEM GLO-30, read online) or a raster file [default: the model's, when it is copernicus] |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |
| `--force` | flag | off | with --run-dir: forget what the run folder kept of earlier runs and start again |

### `sfe map models`

`sfe map models [OPTIONS]`

List the model families (with what each needs and which one auto picks) and the trained model folders.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--folder` | Path | none | folder of model folders [default: <workspace>/models of `sfe config set`] |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe map predict`

`sfe map predict [OPTIONS]`

Map canopy cover, height, shrub layer and structure type for a box or a study area.

The model is loaded from --model-file, or trained on the built landscapes.
With --aoi the cells whose centre lies inside the polygons are mapped and
the others are NoData, in tiles of 10 km on the lattice of the grid CRS,
so that an area of any size needs the memory of one tile; the memory and
disk the map needs are checked before anything is read (exit 4). The
embeddings of each tile are kept in <workspace>/cache/embeddings when a
workspace is set (sfe config set), and any later map of those cells and
that year reads them from there. The result is a prediction that has not
been checked at the target location. With --run-dir, an --aoi map that
finished with the same values is kept, not made again, and one that
stopped resumes at the tiles it had not done. A model folder with context
inputs (sfe map train --inputs) maps a study area only. It names its
sources without the folders of the computer that trained it: give again
those it reads, --forest, --burned and a --dem file; the Copernicus DEM
and the tables of the package need nothing.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--bbox` | str | none | min_lon,min_lat,max_lon,max_lat in WGS84; or give --aoi |
| `--year` | int | required | embedding year to map |
| `--output` | Path | required | GeoTIFF to write |
| `--model-file` | Path | none | model folder (.sfemodel) or model file written by `sfe map train`; skips training |
| `--train-on` | str | `""` | comma list of landscapes; all built ones when empty |
| `--model` | str | `trees` | ridge, trees, mlp or net |
| `--crs` | str | `EPSG:3763` | projected CRS of the output grid, in metres, or auto (the grid CRS of the LiDAR provider with the largest share, else the UTM zone of the centre); with --aoi the default is auto |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--max-train-cells` | int | `6000` | cells per training landscape; 0 for all |
| `--aoi` | Path | none | polygon layer of the study area (GeoPackage, shapefile, file geodatabase); or give --bbox |
| `--aoi-layer` | str | none | layer of --aoi [default: the first] |
| `--forest` | Path | none | model with forest-type inputs: the forest-type polygon layer it was trained with |
| `--forest-layer` | str | none | layer of --forest [default: the first] |
| `--forest-field` | str | none | field of --forest with the forest types |
| `--forest-table` | Path | none | CSV value,hazard_type[,label] from the field's values to hazard types (sfe map forest-table writes one) |
| `--burned` | Path | none | burned areas for the fire inputs: a polygon layer with a year field (--burned-field), or a folder of zipped burned-area layers, one per period (ardida_<period>.zip) |
| `--burned-field` | str | none | field of --burned with the year of each fire |
| `--dem` | str | `""` | terrain model for the terrain inputs: copernicus (Copernicus DEM GLO-30, read online) or a raster file [default: the model's, when it is copernicus] |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |
| `--force` | flag | off | with --run-dir: forget what the run folder kept of earlier runs and start again |

### `sfe map train-update`

`sfe map train-update [OPTIONS]`

Train the map-update model on landscapes flown twice, for `sfe map update`.

With --test unseen the model file also holds its unseen-pair test: the
RMSE, R2 and bias of cover, height and shrub layer on each pair left out
in turn, beside those of the old map left unchanged. Every map made with
the model carries the test, or says that there is none. The test needs 3
pairs in more than one cluster; otherwise the model is saved untested,
with the reason, which the maps made with it give.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--output` | Path | required | model file to write, e.g. models/update.joblib |
| `--pair-suffix` | str | required | old flight of X is named X<suffix>, e.g. _2017 |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--model` | str | `trees` | ridge, trees, mlp or net |
| `--max-train-cells` | int | `6000` | cells per pair; 0 for all |
| `--test` | str | `none` | unseen: also test the model, each pair predicted by a model trained on the pairs outside its cluster of nearby pairs and more than 500 m away, and keep the test in the model file; none: no test |
| `--cluster-km` | float | `5.0` | with --test unseen: pairs whose boxes lie closer than this (km) form a cluster, tested together; 0: each pair alone |

### `sfe map update`

`sfe map update NAME [OPTIONS]`

Bring a landscape's LiDAR map forward to a later year with that year's embeddings.

Any built landscape can be updated, in any CRS: the update model (`sfe
map train-update`, trained on landscapes flown twice) takes its LiDAR
structure and its embeddings of the LiDAR year and of --year. The map is a
GeoTIFF of cover, height and shrub layer on the landscape's grid. Its
sidecar records the update model's pairs and their intervals, whether this
interval is an extrapolation of theirs, the model's unseen-pair test (or
that it has none) and the limits of the map, which the GeoTIFF tags
repeat. A prediction, not validated at the location. With --run-dir, an
update that finished with the same values is kept, not made again.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `NAME` | str | required | landscape flown once, built with `sfe data build` |
| `--year` | int | required | year to map; not before the survey |
| `--model-file` | Path | required | model written by `sfe map train-update` |
| `--output` | Path | required | GeoTIFF to write |
| `--registry` | Path, repeatable | `configs/landscapes.yaml` | landscape registry (YAML); repeat to merge several |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |
| `--force` | flag | off | with --run-dir: forget what the run folder kept of earlier runs and start again |

### `sfe map hazard`

`sfe map hazard [OPTIONS]`

Classify a structure map into the structural fire hazard groups of Fernandes (2009).

With --forest, the forest type of each cell is the dominant value of a
polygon layer in any CRS, mapped to the forest types by --forest-table;
cells whose value is not a forest type are class 0 (not assessed), cells
without a structure value or a forest polygon are no data. Without it,
the forest type is the dominant COS 2025 class; cells outside the COS
forest classes are class 0, and the map must be in the CRS of the COS map
(EPSG:3763). The groups are a structural potential under one simulated
scenario, from predicted structure, not an observation of fire behaviour.
With --run-dir, a --forest map that finished with the same values is kept:
the same structure and table files and the same forest features (a new
export of the same features is the same layer).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--structure` | Path | required | GeoTIFF written by `sfe map predict` or `sfe map update` (bands cover and height) |
| `--output` | Path | required | GeoTIFF to write |
| `--cos` | Path | none | COS 2025 GeoPackage [default: raw/cos/cos2025v1.gpkg under the data root, else under the workspace] |
| `--cover-cut` | float | `0.5` | canopy cover from which a stand is closed, 0-1 |
| `--height-cut` | float | `8.0` | stand height from which a stand is tall, m |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--forest` | Path | none | forest-type polygon layer in any CRS (GeoPackage, shapefile, file geodatabase), in place of --cos |
| `--forest-layer` | str | none | layer of --forest [default: the first] |
| `--forest-field` | str | none | field of --forest with the forest types [default: the field a shipped mapping table declares] |
| `--forest-table` | Path | none | CSV value,hazard_type[,label] from the field's values to hazard types (sfe map forest-table writes one) [default: the shipped table that declares the field] |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |
| `--force` | flag | off | with --run-dir: forget what the run folder kept of earlier runs and start again |

### `sfe map forest-table`

`sfe map forest-table [OPTIONS]`

Write the table from the values of a forest layer's field to the hazard types, for a user to fill.

One row per value with its hectares (on an equal-area projection), largest
first. hazard_type is pre-filled where a shipped table declares the field,
and the types already filled in an existing --output are kept. The
comments at the top list the allowed hazard types and none. Fill the
table in a text editor or a spreadsheet, save it as CSV UTF-8 and give it
to `sfe map hazard --forest-table`.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--forest` | Path | required | forest-type polygon layer in any CRS (GeoPackage, shapefile, file geodatabase) |
| `--forest-field` | str | required | text or integer field of --forest whose values the table maps |
| `--output` | Path | required | CSV to write: value, area_ha, hazard_type, label |
| `--forest-layer` | str | none | layer of --forest [default: the first] |
| `--aoi` | Path | none | study area polygon layer: only the values inside it, with their area inside it |
| `--aoi-layer` | str | none | layer of --aoi [default: the first] |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

## `sfe figures`

Figures from saved runs and maps, one PNG each.

### `sfe figures map-sheet`

`sfe figures map-sheet [OPTIONS]`

A one-page sheet of a map, or the map sheet of a test landscape against LiDAR.

With --map: an A4 sheet of a hazard or structure map, as PDF and PNG, for
a report: the map with the study area, a legend with the area of each
class in ha and %, the inputs, the model's unseen-landscape test, the
limits of the product and the sources with their licences, all from the
product's records.

With --predictions and --landscape: the predicted hazard groups over the
relief, the LiDAR groups, the under- and over-predicted cells, a
graticule, legend, scale bar, north arrow and locator, the tables of the
landscape and of every landscape of the predictions, and a note from the
run record; structure classes when the landscape has no forest types.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--map` | Path | none | GeoTIFF of `sfe map hazard` or `sfe map predict`, with its sidecar <stem>.json: the one-page sheet of the map |
| `--predictions` | Path | none | per-cell predictions of any head (cover_hat and height_hat, by cell_id or by row of --cells-meta): the map sheet of --landscape against its LiDAR |
| `--landscape` | str | none | the landscape drawn, with --predictions |
| `--cells-meta` | Path | none | cells table whose rows the index of --predictions numbers (the base meta of the hazard heads); its LiDAR cover, height and forest types serve the table of all landscapes |
| `--record` | Path | <predictions stem>.json, else manifest.json beside the predictions | run record of the predictions, for the note under the map |
| `--registry` | Path, repeatable | configs/landscapes.yaml | landscape registry (YAML) of the landscapes; repeat to merge several |
| `--data-root` | Path, repeatable | data_roots of [hazard_heads], else paths.data | folder of built landscapes, searched in order; repeat |
| `--reference-root` | Path | reference_root of [hazard_heads], else the first data root | folder of <name>/reference_40m.parquet, the forest types of the cells |
| `--basemap` | Path | basemap of [figures] in settings.toml, else none | country outlines for the locator (a vector file, e.g. the Natural Earth admin 0 countries) |
| `--cover-cut` | float | `0.5` | canopy cover threshold: open below, closed at or above |
| `--height-cut` | float | `8.0` | stand height threshold in m: low below, tall at or above |
| `--title` | str | from the sidecar: 'Structural fire hazard, {area}, {year}'; with --predictions '{label} – Structural fire hazard predicted from satellite embeddings' | title of the sheet (with --map at most 80 characters) |
| `--output` | Path | <map stem>_sheet.pdf; paths.outputs/figures/map_sheet_<landscape>.png | with --map the PDF to write, the PNG beside it; with --predictions the PNG |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe figures curve`

`sfe figures curve [OPTIONS]`

Research: Unseen-landscape error against the number of training landscapes.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate structure` run with the curve experiment |
| `--output` | Path | paths.outputs/figures/curve.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures layers`

`sfe figures layers [OPTIONS]`

Research: Skill per height layer, with and without the canopy height and cover.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate structure` run with the layers experiment |
| `--output` | Path | paths.outputs/figures/layers.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures prediction`

`sfe figures prediction [OPTIONS]`

Research: A picture of a predicted map, one panel per band.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--map` | Path | required | GeoTIFF written by `sfe map predict` |
| `--output` | Path | paths.outputs/figures/<map name>.png |  |
| `--title` | str | year and model from the map's .json | title drawn on the figure |

### `sfe figures scaling`

`sfe figures scaling [OPTIONS]`

Research: Cover error, height error and structure type against random training landscapes, by region.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate structure` run with the scaling experiment |
| `--region` | str, repeatable | required | LABEL=REGISTRY: a line for the test landscapes of the registry; repeat (at most 4) |
| `--reference` | str, repeatable | none | LABEL=DIR: an `sfe evaluate structure` run with unseen or transfer, a diamond in the region LABEL; repeat |
| `--output` | Path | paths.outputs/figures/scaling.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures scaling-regions`

`sfe figures scaling-regions [OPTIONS]`

Research: Structure type right against random training landscapes: one panel per region, one line per pool.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--pool` | str, repeatable | required | LABEL=DIR: an `sfe evaluate structure` run with the scaling experiment, a line each; repeat (at most 4) |
| `--region` | str, repeatable | required | LABEL=REGISTRY: a panel for the test landscapes of the registry; repeat |
| `--output` | Path | paths.outputs/figures/scaling_regions.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures map-age`

`sfe figures map-age [OPTIONS]`

Research: Error in changed cells against how many years the embeddings lag the LiDAR.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate trajectory` run |
| `--output` | Path | paths.outputs/figures/map_age.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures attribution`

`sfe figures attribution [OPTIONS]`

Research: What explains the common model's errors: each covariate group alone, and without it.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate attribution` run |
| `--output` | Path | paths.outputs/figures/attribution.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures model-heads`

`sfe figures model-heads [OPTIONS]`

Research: Trees, MLP, one-cell network and CNN on the same held-out landscapes.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--spatial` | Path | required | folder of an `sfe evaluate spatial` run |
| `--mlp` | Path | none | folder of an `sfe evaluate structure` run with unseen and --models mlp |
| `--output` | Path | paths.outputs/figures/model_heads.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures landscape-maps`

`sfe figures landscape-maps [OPTIONS]`

Research: LiDAR beside a model's held-out prediction in one landscape, from the cells the run saved.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate structure --save-cells` run |
| `--landscape` | str | required | the landscape drawn |
| `--model` | str | the run's map model: trees when it fitted it, else the first of its --models | ridge, trees, mlp or net |
| `--registry` | Path, repeatable | none: the landscape's name | landscape registry (YAML) for the landscape's label; repeat to merge several |
| `--output` | Path | paths.outputs/figures/maps_<landscape>.png |  |
| `--title` | str | the figure's own | title drawn on the figure |

### `sfe figures study-area`

`sfe figures study-area [OPTIONS]`

Research: Where the landscapes are: each group as squares on an equal-area map.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--group` | str, repeatable | required | LABEL=SOURCE: the landscapes of a registry (YAML) or of a run folder's cells.parquet, one colour each, in order; {n} in LABEL is their number; repeat (at most 4) |
| `--registry` | Path, repeatable | none | landscape registry (YAML) with the boxes of the run folders' landscapes; repeat |
| `--basemap` | Path | none | country outlines (a vector file, e.g. the Natural Earth admin 0 countries) |
| `--highlight` | str, repeatable | none | NAME=TEXT[@DX,DY[,ALIGN]]: mark a landscape and write TEXT DX, DY km away, aligned left (default), center or right; repeat |
| `--label` | str, repeatable | none | TEXT@LON,LAT: a place name on the map; repeat |
| `--frame` | str | the landscapes with a margin | W,S,E,N: the map frame in degrees |
| `--output` | Path | paths.outputs/figures/study_area.png |  |

### `sfe figures hazard-maps`

`sfe figures hazard-maps [OPTIONS]`

Research: Hazard groups of one landscape predicted and from LiDAR, as a map sheet over the relief when it is built.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--cells` | Path | required | cells.parquet of an `sfe evaluate hazard --test space` run that fitted its models |
| `--landscape` | str | required | the landscape drawn |
| `--registry` | Path, repeatable | none: no year | landscape registry (YAML) for the flight year in the panel titles; repeat |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--cover-cut` | float | `0.5` | canopy cover threshold: open below, closed at or above |
| `--height-cut` | float | `8.0` | stand height threshold in m: low below, tall at or above |
| `--layout` | str | `sheet` | sheet: the map sheet (predicted groups over the relief, LiDAR groups, errors, frame and tables); panels: the four equal panels of LiDAR, embeddings, land-cover map and differences |
| `--basemap` | Path | basemap of [figures] in settings.toml, else none | country outlines for the locator (a vector file, e.g. the Natural Earth admin 0 countries) |
| `--output` | Path | paths.outputs/figures/hazard_maps_<landscape>.png |  |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe figures hazard-landscapes`

`sfe figures hazard-landscapes [OPTIONS]`

Research: Forest cells in the LiDAR hazard group per landscape: embeddings against the land-cover map alone.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate hazard --test space` run |
| `--registry` | Path, repeatable | none: the names | landscape registry (YAML) for the labels; repeat |
| `--note` | str, repeatable | none | NAME=TEXT: TEXT beside the landscape NAME; repeat |
| `--output` | Path | paths.outputs/figures/hazard_landscapes.png |  |

### `sfe figures update-plane`

`sfe figures update-plane [OPTIONS]`

Research: The updated map against the old one per landscape, and changed cells caught against unchanged cells moved.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--run` | Path | required | folder of an `sfe evaluate hazard --test time` run |
| `--note` | str, repeatable | none | NAME=TEXT: TEXT beside the landscape NAME; repeat |
| `--output` | Path | paths.outputs/figures/update_plane.png |  |

### `sfe figures update-maps`

`sfe figures update-maps [OPTIONS]`

Research: Hazard classes of one landscape from the old and new LiDAR and the updated map, over the relief when it is built.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--cells` | Path | required | cells.parquet of an `sfe evaluate update --save-cells` run |
| `--landscape` | str | required | the landscape drawn (its new flight) |
| `--data-root` | Path | paths.data | folder holding one folder per landscape |
| `--registry` | Path, repeatable | none: no years | landscape registries (YAML) of both flights, for their years in the titles; repeat |
| `--pair-suffix` | str | none | old flight of X is named X<suffix>, e.g. _2017 (its year in the titles) |
| `--forest` | str | `diverse` | forest type given to every cell, as in the time test |
| `--cover-cut` | float | `0.5` | canopy cover threshold: open below, closed at or above |
| `--height-cut` | float | `8.0` | stand height threshold in m: low below, tall at or above |
| `--output` | Path | paths.outputs/figures/update_maps_<landscape>.png |  |

## `sfe config`

Layered settings and credentials; the check of a machine.

### `sfe config init`

`sfe config init [OPTIONS]`

Create settings.toml and credentials.toml templates.

The default scope is the user profile (`%APPDATA%\structure-from-embeddings` on Windows),
outside the git checkout. `--scope local` writes `config/local/` and is
gitignored.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--scope` | str | `user` | user (recommended) or local |
| `--force` | flag | off | overwrite existing templates |
| `--project-root` | Path | none | project folder whose config/local holds the project's settings and credentials [default: SFE_PROJECT, else the working directory] |

### `sfe config show`

`sfe config show [OPTIONS]`

Print resolved settings and the credential source (password redacted).

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--project-root` | Path | none | project folder whose config/local holds the project's settings and credentials [default: SFE_PROJECT, else the working directory] |

### `sfe config set`

`sfe config set [OPTIONS]`

Save the workspace and the run settings in the user settings file; its other lines stay.

Only the options given change. The workspace is made when missing and
must be writable; its `cache/lists` folder holds the lists the toolbox
dialogs read.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--workspace` | Path | none | folder for caches, landscapes, models and run folders; made when missing |
| `--threads` | int | none | threads per process of every numeric library |
| `--device` | str | none | auto, cpu or cuda |
| `--disk-reserve-gb` | float | none | disk space to keep free, GB; work that would use it is refused |
| `--keep-point-clouds`, `--no-keep-point-clouds` | flag | off | keep downloaded point clouds after a build |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe config check`

`sfe config check [OPTIONS]`

Check this machine: Python, package, extras, torch and the GPU, the family auto picks, workspace, disk, threads.

Each row is OK, a warning or an error, with its fix. One row lists
the LiDAR providers, and one per provider that needs an account gives
the state of that account (no request). With --online, one request per
embedding source and one HEAD per provider index. Exit 2 when a row is
an error (wrong toolbox contract, no workspace or one that is not
writable, a provider entry that cannot be read); warnings inform. With
--json-out, the rows are its items.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--online` | flag | off | also one request per embedding source and per provider index (nothing downloaded) |
| `--toolbox-contract` | int | none | the contract of the toolbox that asks; another one than the package's is an error |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe config accounts list`

`sfe config accounts list [OPTIONS]`

List the providers and the state of their accounts; no secret is shown and no request is made.

A state is one of: no account needed, missing, saved but not tested,
accepted, refused (with the HTTP code) or unreachable (with the error),
with the date of the last test.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe config accounts set`

`sfe config accounts set PROVIDER_ID [OPTIONS]`

Save the account of a provider in your user profile, the password encrypted for your Windows user.

The password comes from the environment variable SFE_SECRET (tool 0.2
sets it for this command only) or from a hidden prompt. It is never
written in clear, printed or logged. Then test it: `sfe config accounts
test PROVIDER`.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `PROVIDER_ID` | str | required | provider id, e.g. pt-dgt (sfe data providers list) |
| `--user` | str | required | the user name of the account |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe config accounts test`

`sfe config accounts test PROVIDER_ID [OPTIONS]`

Test the access of a provider with one request; nothing is downloaded.

The request is the one its entry names: the login and a search for one
item, one index request, one HEAD on a known tile, or a look into its
folder. The result (accepted, refused or unreachable) is kept beside the
account. Exit 2 when the account is missing, 3 when it is refused or the
provider does not answer.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `PROVIDER_ID` | str | required | provider id, e.g. pt-dgt (sfe data providers list) |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

### `sfe config accounts remove`

`sfe config accounts remove PROVIDER_ID [OPTIONS]`

Remove the account of a provider from your user profile.

| Argument or option | Type | Default | Description |
| --- | --- | --- | --- |
| `PROVIDER_ID` | str | required | provider id, e.g. pt-dgt (sfe data providers list) |
| `--json-out` | Path | none | write the outputs, a short summary, the warnings and the limits of the run as JSON |

## Old command names

The flat names of 0.2 and of the development snapshots of 0.3.0 exit with code 2 and a message.

### Renamed

Each prints `` `<old>` is now `sfe <new>`. `` and runs nothing; the options are unchanged, except
`--overwrite` of `data reference` and `data download-dgt`, which is now `--force`.

| Typed | Now |
| --- | --- |
| `landscapes` | `sfe data landscapes` |
| `add-landscape` | `sfe data add` |
| `build` | `sfe data build` |
| `build-baselines` | `sfe data baselines` |
| `build-features` | `sfe data features` |
| `build-yearly` | `sfe data yearly` |
| `build-covariates` | `sfe data covariates` |
| `build-fuels` | `sfe data fuels` |
| `build-reference` | `sfe data reference` |
| `build-burned` | `sfe data burned` |
| `sample-landscapes` | `sfe data sample` |
| `download-dgt` | `sfe data download-dgt` |
| `evaluate-update` | `sfe evaluate update` |
| `evaluate-hazard` | `sfe evaluate hazard` |
| `evaluate-trajectory` | `sfe evaluate trajectory` |
| `evaluate-spatial` | `sfe evaluate spatial` |
| `evaluate-attribution` | `sfe evaluate attribution` |
| `evaluate-fuels` | `sfe evaluate fuels` |
| `train` | `sfe map train` |
| `predict` | `sfe map predict` |
| `train-update` | `sfe map train-update` |
| `update-map` | `sfe map update` |

`sfe evaluate` followed by landscape names or options: `sfe evaluate` is now a group: the structure experiments run with `sfe evaluate structure` (same arguments and options).

### Renamed options

Each still runs as its new name, with a deprecation note on standard error; no help shows it.

| Command | Typed | Now |
| --- | --- | --- |
| `sfe data build` | `--keep-laz` | `--keep-point-clouds` |
| `sfe map forest-table` | `--field` | `--forest-field` |

### Removed

Commands removed in 0.3.0, before the first public release, answer with a message.

| Typed | Message |
| --- | --- |
| `evaluate-susceptibility` | `evaluate-susceptibility` was removed in 0.3.0: fire-occurrence ranking is outside the scope; structural hazard is scored by `sfe evaluate hazard`. |
| `download-burned` | `download-burned` was removed in 0.3.0; `sfe data burned --layers` reads the ICNF layers downloaded before. |
| `poster-figures` | `poster-figures` was removed in 0.3.0: its four figures are drawn by `sfe figures scaling-regions`, `map-age`, `attribution` and `model-heads`. |
