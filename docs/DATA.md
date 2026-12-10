# Data layout

Everything the commands read and write about landscapes sits under one data
root: `--data-root`, by default the `paths.data` setting, which is `data/` in
the project folder unless set ([CONFIGURATION.md](CONFIGURATION.md)). Nothing
in it is edited by hand.

```text
<data-root>/
  raw/                         national sources, as downloaded, never modified
    cos/cos2025v1.gpkg         COS 2025 land cover (DGT), downloaded by hand
    eth_chm/*.tif              ETH 2020 global canopy height tiles (fetched by sfe data baselines)
  <landscape>/                 one folder per registered landscape
    mdt_2m.tif, mds_2m.tif     terrain and surface gridded from the points (the grid of the landscape); no value
                               off the support of the data, and no surface where a pixel has no first return;
                               kept by every build, its point clouds kept or released (a build from the provider
                               registry that released them kept none before issue #93)
    dgt_tiles/                 of a Portuguese landscape: the published terrain and surface tiles (MDT-2m,
                               MDS-2m: they give the grid; kept, 2.45 MB per km2 of arga as they reach past the
                               landscape), and its point clouds (LAZ) while a build runs
      terrain_products.json    the published tiles' AREA_OR_POINT tags, the point clouds and the rule used
    first_2m.tif, returns_2m.tif, ground_2m.tif, intensity_2m.tif, height_1m.tif
                               the kept pixel products (below)
    embeddings_10m.npz         AlphaEarth and TESSERA at their native 10 m on the grid of the landscape (below)
    targets/laz_counts/        while a build runs: what each file gave, so a stopped build resumes; removed once
                               the table is written (the kept products hold it)
    targets/points_10m.npz     the extraction of every 10 m cell, and points_10m.json its record (below)
    targets/rules.json         the rules the rasters and the table were built by; a table of an earlier rule is built again
    targets/returns.json       the kept returns, the lower and upper bounds of those whose first return was
                               dropped (lost_first_lower, lost_first_upper, with their counts; a record of
                               before holds lost_first_bound, the upper one), and the share of cells with a
                               first return in fewer than half their pixels; written again from the products
                               (their record keeps the counts) by a build made from them
    targets/blocks/            of a build from the provider registry, while it runs: the gridded 1 km blocks, so
                               a rerun resumes; removed once its products are written and read back (and its
                               table, unless it is skipped for its year); --force removes them just before
                               the landscape is gridded again, and nothing else
    build.json                 of a build from the provider registry: its record, with the grid rule
    table_40m.csv              the analysis table
    table_40m_legacy.csv       a table built under an earlier rule, kept when `sfe data build` replaced it (then
      table_40m_legacy_2.csv   _legacy_2, ...: never overwritten), each with its rule record and the reason in
      *.rules.json             <name>.rules.json; the rasters of the earlier rule are not kept: the build
                               writes those of the new rule in their place
    baselines_40m.csv          Sentinel-2 summary and ETH height
    extra_40m.csv              extra predictors
    covariates_40m.parquet     terrain, climate and soil
    yearly_40m.parquet         embeddings of every year in a range
    fuel_strata_40m.csv        fuel strata and Prometheus types
    reference_40m.parquet      dominant COS class and terrain
    burned_40m.csv             share of each cell burned in each ICNF year or period (Portugal)
```

A table is vouched for only by the record of the build that wrote it:
`targets/rules.json` (with `dgt_tiles/terrain_products.json` and
`targets/returns.json`) of `sfe data build` from the landscape's own source,
`build.json` of `sfe data build --from-providers` or of a landscape added with
`sfe data add --aoi`. Each build removes the other's records when it writes
its table. Without `--from-providers`, a table built from the provider registry
is skipped with a message (use `--from-providers`, or `--force` to build it
from the landscape's own source); with it, a table that no point build wrote
is replaced only with `--force`. Either replacement keeps the earlier table as
`table_40m_legacy.csv` with the record of the build that wrote it. A table
beside the records of both builds (left by earlier versions, which removed
neither) is vouched for by neither: `sfe data build` builds it again, as a
table without a record, and `--from-providers` replaces it only with
`--force`; both keep it with both records.

The side tables of a table built again under a new rule, or replaced by the
other build, are set aside under the same legacy names
(`reference_40m_legacy.parquet`, `covariates_40m_legacy_2.parquet`, ..., each
with its `.rules.json`: the reason and the record of the main table they were
built on), never deleted, so that their commands build them again and no
command reads values of the earlier terrain or cells. Those that depend on
the terrain (`covariates_40m.parquet`, `fuel_strata_40m.csv`,
`reference_40m.parquet`) go at once. The tables of the cells' values only
(`baselines_40m.csv`, `extra_40m.csv`, `yearly_40m.parquet`) go at once when
the new table is on another grid (a replacement by the other build), and
otherwise, once the new table is written, only when they miss one of its
cells (a cell the new rule keeps); holding every cell on the same grid they
stay, as their values do not depend on the terrain. The log names each table
set aside.

## Kept products and cell sizes

The landscapes are read once and their point clouds released, so every build
that reads them, of every source and on both paths, keeps beside its table
what can be extracted from them (`structure_from_embeddings.data.products`
and `lidar.extract`, products of version 3), whether its point clouds are
kept or released, and also when a provider landscape is skipped for its
flight year (its table can then be made from them once the embeddings of its
year exist):

| File | What | Encoding |
| --- | --- | --- |
| `mdt_2m.tif`, `mds_2m.tif` | 2 m terrain and surface | float32, NaN off the data |
| `first_2m.tif`, `returns_2m.tif`, `ground_2m.tif` | per 2 m pixel, the first, all and ground returns within -2 to 60 m of the terrain | uint16 (uint32 where a pixel holds more) |
| `intensity_2m.tif` | per 2 m pixel, the mean intensity of its first returns, rounded to the unit of the survey (the exact sums by stratum are in `points_10m.npz`) | uint16; 0 where no first return |
| `height_1m.tif` | per 1 m pixel, the highest first return above the bilinear terrain | uint16, centimetres above -2 m; 65535 where no first return |
| `targets/points_10m.npz` | the extraction of every 10 m cell (below) | NumPy arrays, deflated; each integer array in the smallest type that holds its values exactly, its bytes shuffled (`_types` names the type to read it back as) |
| `targets/points_10m.json` | its record: rules, bin edges and units, the attributes the survey provides and their ranges, what was absent, the GPS time type, the point formats, the bytes of each file | JSON |
| `embeddings_10m.npz` | AlphaEarth and TESSERA of the flight year at their native 10 m on the grid of the landscape | int8 codes, by bzip2 (and the TESSERA scale of each pixel, float32); a value the codes do not give back exactly stays float32 |

The GeoTIFFs are deflated (level 9) with the predictor of their type, in 256
pixel tiles. Every file is written through a `.part` file, so a stopped build
never leaves half of one, and the extraction is read back from its `.part`
file (every array, and the extraction made of them, as in memory; the count
rasters as written) before it replaces the products on disk: else the build
stops with a data error and keeps its caches, blocks and point clouds.
Nothing a build keeps is deleted before its replacement is written: a build
that fails, or a batch that `--force` cannot start (the download cap, the
disk), leaves the table, rasters, products and records as they were.

On disk, measured on two landscapes built with them (issue #93): arga (36 km²,
20.6 kept returns per m²) keeps 242 MB of products, 6.7 MB per km² (terrain
and surface 40 MB, the other rasters 87 MB of which `height_1m.tif` 45 MB, the
extraction 68 MB, the embeddings 47 MB); palma_tilos (26 km², 11.8 kept
returns per m²) 183 MB, 7.0 MB per km². With the 40 m table (1.4 MB per km²)
and the 20 and 10 m tables (0.3 MB per km²), 8.5 and 8.8 MB per km²: about
250 GB for 29,000 km². A Portuguese landscape built from its own source also
keeps the published DGT tiles of its grid (`dgt_tiles/`, 2.45 MB per km² of
arga).

**The extraction of a 10 m cell** (the cells nest in the 40 m cells; a return
is placed in its 40 m cell, then in the 10 m cell of that cell it falls in):

- height histograms of the returns within -2 to 60 m of the bilinear terrain,
  in bins whose edges hold every edge the package uses (the layers 0.5, 2, 4,
  8 and 16 m, the fuel strata 0.3, 0.6, 2 and 4 m, the 12 m continuity rule):
  one bin below 0 m, 0.1 m bins to 4 m, 0.5 m bins to 60 m and one for 60 m
  itself (`height_edges`); for all, first, last and single returns, by group:
  the ground classes, classes 3, 4 and 5, and the other kept classes. A first
  return is return number 1 (as in the counts of the tables), a last return
  the number of returns of a pulse that has some, a single return both: every
  return of a malformed pulse too (return number 0, above the returns of its
  pulse, a pulse of 0 returns) is in one part below. Stored
  sparse, as the parts these kinds are made of (`stored_kinds` of the record:
  single returns, first and last returns of several, intermediate returns;
  each return in one, first = single + first of several, last = single + last
  of several, all = the four): the sorted keys
  `((cell * 4 + part) * 5 + group) * 154 + bin` by their differences
  (`hist_key_step`) and their counts (`hist_count`); a negative part is
  refused, not stored.
  The six layer counts of the tables are their sums exactly, and so are the
  fuel strata of `sfe data fuels` but for returns at exactly 4 m (counted
  above, not from, 4 m) and the highest return, known to its bin;
- the intensity of those returns, its sum and sum of squares by
  stratum (the ground returns, then the other returns by layer), for all and
  for first returns (`intensity_sum`, `intensity_sq`); the counts are those
  of the histograms. Intensity is as the survey stores it, not calibrated
  across surveys;
- of every kept return of the cell whatever its height: the kept and the kept
  first returns (`kept`), the returns by return number and by number of
  returns of the pulse, 1 to 4 and 5 or more (`return_number`,
  `pulse_returns`), the sum and the maximum of the absolute scan angle in
  degrees (`scan_sum`, `scan_max`), the number of distinct point source ids,
  the flight lines (`sources`, and their pairs `source_pairs`), the first and
  last GPS time of files of adjusted standard GPS time (`gps_min`,
  `gps_max`: a date) and, apart, of files of GPS week seconds
  (`gps_week_min`, `gps_week_max`: a time of the week only), and the sums of
  the other attributes the survey provides, red, green, blue, near infrared
  and its extra dimensions (`attribute_sum`, names in `attribute_names`), for
  all and for first returns, with the kept returns from files without each
  of them (`attribute_missing`: the mean of an attribute is its sum over the
  kept returns less these);
- of the returns not kept: their counts by class (`dropped`, classes in
  `dropped_classes`), and the withheld and the overlap-flagged points
  whatever their class (`withheld`, `overlap`);
- of the ground returns over the whole grid, their heights in 1 cm bins from
  -1 to +1 m, the first bin holding those below -1 m and the last those
  above +1 m (`ground_heights`, the terrain check of the fuel strata);
- the ranges the extraction saw of intensity, scan angle and both GPS times
  (`seen`, kept with the arrays, so caches and blocks keep them).

A survey that lacks an attribute builds as any other: its products hold zeros
there and the record names it under `absent`: `gps_time` (neither GPS time
was seen), `intensity` and `scan_angle` (none seen, or only zeros),
`return_numbers`, `point_source_ids`, `vegetation_classes` (no return of
classes 3, 4 or 5). A file whose header box misses some of its returns is
counted again on the whole grid, so the products hold every return the
table counts; the record names it (`counted_on_the_whole_grid`). What is
not kept: the points themselves, their attributes beyond these sums and
counts (no per-return intensity, colour or angle, no return number beyond
first, last, single and intermediate in the histograms, no classification
flags, user data, scanner channel or waveform), and anything at a finer
scale than the 1 m and 2 m rasters (individual trees).

The kept products are looked at before the point clouds on every path: a
table that is missing, or built again without `--force`, is made from them
and from the kept embeddings when they, the terrain and the surface follow
the rules of the package on the grid of the landscape, with no file listed,
downloaded or read and no login (a provider landscape: in the plan, before
any tile is listed). `--force` reads the point clouds again (they must be
there, or are downloaded again). Kept products of an earlier rule or version,
or none (a landscape built before they were kept), are made again from the
point clouds. The 40 m table is that of the build before the products were
kept, byte for byte: its counts are the sums of the histograms and its
embeddings the means of the grids it reads, which `embeddings_10m.npz` gives
back bit for bit (the float32 values the readers give).

`sfe data build` makes, in the same run (`--cell-sizes 40,20,10`, the
default; `40` for the 40 m table alone), the tables of 20 and 10 m cells from
the kept products, without the point clouds: canopy height, cover, support and
first-return fraction from the rasters on the smaller cells, the counts as the
sums of the histograms, and the embeddings from `embeddings_10m.npz` (one
pixel per 10 m cell, the mean of four per 20 m cell). A landscape without kept
products is skipped there, with a message.

The tables of one cell size live in a data root of their own:

```text
<data-root>/                   the products and the 40 m tables
  cells_10m/                   the data root of the 10 m tables (cells_20m/ for 20 m)
    cell_size.json             its cell size and the data root of the products
    <landscape>/
      table_10m.parquet        the table of 10 m cells (the LiDAR columns of table_40m.csv; cell ids on the
                               10 m grid that name the size, arga:10m:r5:c7), columnar: 360,000 rows for a
                               landscape of 36 km2
      targets/rules.json       the rules of the products, the cell size, their folder, sparse_first, and what
                               the table was made from (made_from: the stamps of the products and of the
                               kept embeddings, their year and the origin of the grid)
```

The embedding columns of a 10 or 20 m table are not stored a second time:
reading the table (`data.tables.read_main_table`) takes them from the kept
grids of its landscape, the float32 values of the grids as float64 (those of
the 40 m CSV are their decimal text, equal to within a part in 10^7); a table
made without kept grids (faked readers) holds them itself. A table whose
record names other products or embeddings than those its landscape keeps now
(a 40 m build since, of another year, say) is made again by the next `sfe
data build` (the earlier one kept aside, as for an earlier rule), and reading
it before that is a data error. A run records both files among its inputs
(`<name>` and `<name>/embeddings`). A landscape whose 40 m build fails does not
stop the tables of the other cell sizes of the others: they are made, then
the failure is reported; a landscape without a 40 m table gets none.

Every command that reads tables takes its cell size from its `--data-root`
(`--data-root <data-root>/cells_10m` for 10 m cells); the record of each
table names its cell size (none: 40 m), and a table is read only in a data
root of that size: a load of tables of mixed cell sizes stops with a
configuration error naming the landscapes. The side tables (baselines, extra
features, yearly embeddings, covariates, fuel strata, COS reference) are
built on 40 m cells only, and so are the maps, their figures and the tests
that need side tables or pairs of flights (`evaluate update`, `trajectory`,
`attribution`, `fuels`): given a data root of another cell size they stop
with a configuration error (exit 2). The trade-off: the file names and the
commands stay those of the 40 m tables, and one `--data-root` selects a cell
size everywhere, at the cost of one more folder per cell size.

## Embedding sources

- **AlphaEarth**: the COGs of
  `gs://alphaearth_foundations/satellite_embedding/v1/annual/<year>/<UTM zone>/`,
  64 bands of signed int8 (`-128` NoData), dequantised to [-1, 1]
  (`catalog.alphaearth`). `catalog.alphaearth.tile_counts` counts the COGs
  of each year and zone of an area from the listings, without opening one.
  On 9 December 2026 zone 29N (mainland Portugal) held 437 COGs for each
  year 2017-2025 (`tests/integration/test_live_embeddings.py`).
- **TESSERA**: 128 bands from the store
  `https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate`, pinned in
  `data.embeddings.TESSERA_STORE`. A pixel no tile covers stays NaN, and the
  reader logs how many there are.

A model folder records both: the AlphaEarth collection and its version, the
TESSERA store, its variant and the geotessera version
(`maps.model_folder.embedding_inputs`).

## Tables

Each per-landscape table, the command that writes it
(`structure_from_embeddings.data.tables.TABLES`) and what reads it. A command
that needs a table that is not built stops with exit 3 and names the command
to run.

| Table | Written by | Read by |
| --- | --- | --- |
| `table_40m.csv` | `sfe data build` | every command |
| `baselines_40m.csv` | `sfe data baselines` | `sfe evaluate structure --experiments baselines`; `sfe evaluate hazard --predictors sentinel2` |
| `extra_40m.csv` | `sfe data features` | `sfe evaluate structure --experiments features` |
| `covariates_40m.parquet` | `sfe data covariates` | `sfe evaluate attribution` |
| `yearly_40m.parquet` | `sfe data yearly` | `sfe evaluate trajectory`; `sfe map update`, which reads the year's embeddings from the services when the table lacks them |
| `fuel_strata_40m.csv` | `sfe data fuels` | `sfe evaluate fuels` |
| `reference_40m.parquet` | `sfe data reference` | `sfe evaluate hazard` (space test) |
| `burned_40m.csv` | `sfe data burned` | the fire history of `sfe evaluate hazard-heads prepare` (years before the survey) |

`burned_40m.csv` holds, for each cell, the share of its 16 pixels of 10 m
whose centre lies in a burned-area polygon of the ICNF, one column
`burned_<period>` per published layer (1975-1989, 1990-1999, 2000-2008,
then one per year). The layers are read as downloaded, zipped shapefiles
`ardida_<period>.zip`, from `<data-root>/raw/icnf_areas_ardidas` or the
folder of `--layers`; they cover mainland Portugal (EPSG:3763) and a grid
in another CRS is refused. The shares describe past fires as mapped; they
are a predictor (the fire history of the hazard heads), not a target.

The CSV and Parquet tables are written through a `.part` file and renamed
when complete, so a stopped command never leaves a truncated table.

### Columns of `table_40m.csv`

| Column | Meaning |
| --- | --- |
| `cell_id`, `landscape`, `row`, `col` | the cell: `<landscape>:r<row>:c<col>`, row 0 at the top of the grid |
| `x_center`, `y_center` | the centre of the 40 m cell, in the landscape's CRS (m) |
| `height_p95` | 95th percentile of surface minus terrain over the cell's pixels with a first return (m) |
| `cover_chm_2m` | share of those pixels above 2 m |
| `valid_fraction` | share of the cell's 400 pixels on the support of the data (a return or next to one); a cell needs 0.8 |
| `first_return_fraction` | share of the cell's 400 pixels with a first return, the pixels that give `height_p95` and `cover_chm_2m`; the column to filter on, since one such pixel keeps a cell (the share of cells below 0.5 is `sparse_first` in `targets/returns.json` or `build.json`, and above 5% of the cells the build warns) |
| `n_all_<layer>`, `n_first_<layer>` | returns of all numbers and first returns in each height layer (`0_0p5`, `0p5_2`, `2_4`, `4_8`, `8_16`, `16_plus`), ground in the lowest |
| `ae_00` ... `ae_63`, `te_000` ... `te_127` | the AlphaEarth and TESSERA embeddings of the flight year, averaged over the cell |

The targets of [METHOD.md](METHOD.md) (`cover`, `share_<layer>`, `dens_<layer>`, `shrub`, `stype`) are derived
from these columns when a table is loaded.

## Rules

- **One row per 40 m cell, keyed by `cell_id`** (`<landscape>:r<row>:c<col>`), in
  every per-landscape table. Tables join on `cell_id`; none repeats the
  columns of another.
- **Raw sources stay as served.** Anything derived from them is written per
  landscape, on the landscape's grid, by a command. `sfe data download-dgt`
  writes a `manifest.json` with what was fetched, when, and the hashes; its
  default folder is `dgt_data` in the working directory, not the data root.
- **COS only on Portuguese grids.** COS 2025 is in EPSG:3763 (PT-TM06). Without
  landscape names, `sfe data reference` builds only the landscapes whose terrain
  model is in EPSG:3763 and skips the others; named landscapes are built
  whatever their CRS, and one outside COS fails (exit 3). `sfe map hazard`
  refuses a structure map in another CRS.
- **Results go to `outputs/`** (the `paths.outputs` setting), never into the
  data root.
- **Iterate on one or two landscapes.** A new analysis is designed and checked
  on a pilot; the hundreds of pool landscapes are for runs whose design is
  settled.

## Registries

The committed registries (`configs/landscapes*.yaml`) keep their names,
boxes, years, flags and order: `tests/test_registries.py` checks the entry
counts and flags below and a hash of the content of each file
(`tests/registries.lock`). A pool registry is a fixed random draw: its header
names the seed, `sfe data sample` refuses to overwrite it without `--force`,
and it is never drawn again, because a new draw depends on live services and
would not reproduce it.

Registries behind documented results ([RESULTS.md](RESULTS.md)):

| Registry | Entries | Flags | Seed | Results |
| --- | ---: | --- | --- | --- |
| `configs/landscapes.yaml` | 25 | | | every Portuguese result: "Headline" to "What explains where the model is right"; "Structural fire hazard" (in space) |
| `configs/landscapes_spain.yaml` | 4 | test-only | | "Transfer to Spain", the Spanish columns of "Extra predictors", "Reliability: model disagreement and classifier confidence", "Random landscapes: the scaling test", "One model for Portugal and Spain", "Network heads and spatial context", "Does the model know where it is wrong?", "What explains where the model is right" |
| `configs/landscapes_canarias.yaml` | 8 | test-only | | "Transfer to the Canary Islands, and its repair" (with copies whose `test_only` is switched off), the Canary columns of the sections above |
| `configs/landscapes_pool.yaml` | 200 | pool | 2027 | "Random landscapes: the scaling test", "One model for Portugal and Spain", the Portugal rows of "More Canary landscapes, drawn at random", "What explains where the model is right" |
| `configs/landscapes_pool_cyl.yaml` | 100 | pool | 2027 | "One model for Portugal and Spain", "What explains where the model is right" |
| `configs/landscapes_pool_navarra.yaml` | 50 | pool | 2027 | the same, and the new flights of the pairs of "Keeping an old LiDAR map current" and of "Structural fire hazard" (in time) |
| `configs/landscapes_pool_catalunya.yaml` | 50 | pool | 2027 | "One model for Portugal and Spain", "What explains where the model is right" |
| `configs/landscapes_pool_euskadi.yaml` | 40 | pool | 2027 | the same |
| `configs/landscapes_pool_palma.yaml` | 23 | pool | 2027 | "More Canary landscapes, drawn at random" |
| `configs/landscapes_pool_gomera.yaml` | 5 | pool | 2027 | the same |
| `configs/landscapes_pt_points.yaml` | 25 | test-only | | the 25 Portuguese landscapes rebuilt from their point clouds (same boxes as `landscapes.yaml`): "Part of the gap is processing" in "One model for Portugal and Spain"; [SCIENTIFIC_LIMITS.md](SCIENTIFIC_LIMITS.md) item 16. Its `laz_dir` paths are those of the development machine |
| `configs/landscapes_navarra_2017.yaml` | 50 | test-only | | the old flights (2017) of the Navarra pairs, each `X_2017` with the box of `X` in `landscapes_pool_navarra.yaml`: "Keeping an old LiDAR map current", "Structural fire hazard" (in time) |

The Spanish pools of seed 2027 hold 240 boxes; the documented runs used the
237 with built tables, and the 46 Navarra pairs built in both flights.

Later draws, with no documented result yet: each avoids every box drawn
before it (the earlier pools and the panel), and their 532 landscapes are
built on the data root of the development machine. They are fixed like the
others and are never drawn again.

| Registry | Entries | Flags | Seed |
| --- | ---: | --- | --- |
| `configs/landscapes_pool_pt2.yaml` | 300 | pool | 2028 |
| `configs/landscapes_pool_cyl2.yaml` | 47 | pool | 2028 |
| `configs/landscapes_pool_navarra2.yaml` | 10 | pool | 2028 |
| `configs/landscapes_pool_euskadi2.yaml` | 4 | pool | 2028 |
| `configs/landscapes_pool_catalunya2.yaml` | 80 | pool | 2028 |
| `configs/landscapes_pool_cyl3.yaml` | 33 | pool | 2029 |
| `configs/landscapes_pool_catalunya3.yaml` | 36 | pool | 2029 |
| `configs/landscapes_pool_catalunya4.yaml` | 22 | pool | 2030 |
| `configs/landscapes_pool_targeted.yaml` | 182 | pool | |

### Targeted pool

`configs/landscapes_pool_targeted.yaml` (issue #104) holds training
landscapes chosen where closed and low stands of the risky forest types are
likely, because they are rare in the random reserve (closed and low cells
are 1.05% of it). They only ever train: the test stays the 25 random panel
landscapes, so the prevalence of the test does not change. The rule was
fixed, and the boxes drawn, before any score was computed on them, and
uses public layers only, never the LiDAR targets:

- candidates: a regular grid of standard boxes over mainland Portugal, 1 km
  apart, on the survey of the Portuguese national LiDAR (DGT);
- land at least 95% of the box and wild cover (COS 2025 forest, shrubland,
  agroforestry, open spaces) at least 50%, the rules of the random draws;
- the share of the box in the COS 2025 classes of eucalypt, maritime pine
  and *Acacia* (the forest types that can be in hazard group 4) at least
  0.2;
- more than 1 km from every box of the random reserve
  (`landscapes_pool.yaml`, `landscapes_pool_pt2.yaml`) and more than 5 km
  from every panel box (`landscapes.yaml`), distances of
  `data.sampling.separation_km`;
- every box that passed, ordered by the share of the risky types; no seed.

`tests/test_registries.py::test_targeted_pool_respects_panel_distance`
checks the distances. The share of closed and low cells in the targeted
landscapes against the random reserve is written by
`sfe evaluate hazard-heads prepare --steps targeted-shares`
(`targeted_shares.csv`). Training prevalence then differs from test
prevalence: a model may find more group 4 at a lower precision.

The Castilla y León tile list that `configs/landscapes_spain.yaml` and the
`castilla-leon` region of `sfe data sample` read is a dated file on the
regional portal, not a copy in `configs/indexes/`.
