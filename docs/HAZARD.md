# Structural fire hazard

`sfe evaluate hazard` classifies 40 m cells into the structural fire hazard
groups of Fernandes (2009) and tests how well the classes derived from
embedding predictions agree with the classes derived from airborne LiDAR, in
space (landscapes held out of training) and in time (an old LiDAR map updated
with later embeddings). `sfe map hazard` applies the same classification to a
structure map made by `sfe map predict` or `sfe map update` ([Hazard
maps](#hazard-maps)); `sfe figures map-sheet --predictions` draws the
predicted groups of a test landscape against LiDAR ([The map
sheet](#the-map-sheet-of-a-test-landscape)). Modules: `structure_from_embeddings.methods.hazard`
(classification), `structure_from_embeddings.experiments.hazard` (tests) and
`structure_from_embeddings.maps.forest_hazard` and `maps.cos_hazard` (maps, with what they share in
`maps.hazard`).

## What the groups are

Fire hazard is used here in the sense of potential fire behaviour of a
vegetation, set by its fuels and independent of whether a fire starts or what
it damages (Hardy, 2005). Fernandes (2009) translated the forest types of the
Portuguese national forest inventory into fuel models and simulated surface
rate of spread, fireline intensity and crown fire potential under one dry,
windy scenario (6 m wind 30 km h⁻¹, relative humidity 20%, 35 °C, 30% slope).
Each inventory type combines a dominant species group with a simple
structure: open or closed canopy, low or tall stand. The range of fire
potential was as wide within a species group as between groups, and the
types fall into four hazard groups, 1 (lowest) to 4 (highest):

| Forest type | Open, tall | Closed, tall | Closed, low | Open, low |
| --- | --- | --- | --- | --- |
| Diverse forests, cork oak, deciduous oaks | 1 | 1 | 2 | 3 |
| Maritime pine | 1 | 2 | 4 | 3 |
| Eucalypt | 2 | 2 | 4 | 3 |
| *Acacia* | 1 | 1 | 4 | 3 |

Deciduous oaks and *Acacia* occur only as closed, low types in the inventory
typology; their other structures take the group of the diverse forests.

The groups are a structural potential under one simulated weather scenario.
The package does not simulate fire behaviour and does not compare the groups
with observed fires.

## Inputs

- **Forest type:** the dominant COS 2025 level-4 class of the cell (class names from the COS 2025 legend)
  (`reference_40m.parquet`, written by `sfe data reference`):

  | COS 2025 class | Forest type |
  | --- | --- |
  | 5.1.1.1 cork oak | cork oak |
  | 5.1.1.2 holm oak, 5.1.1.4 chestnut, 5.1.1.5 carob, 5.1.1.8 other broadleaves | diverse forests |
  | 5.1.1.3 other oaks | deciduous oaks |
  | 5.1.1.6 eucalypt | eucalypt |
  | 5.1.1.7 acacias | *Acacia* |
  | 5.1.2.1 maritime pine | maritime pine |
  | 5.1.2.2 stone pine, 5.1.2.3 other conifers | diverse forests |

  Other classes, shrubland (6.1.1.1) included, are not classified.
- **Canopy cover:** first returns above 2 m divided by all first returns.
- **Stand height:** the 95th percentile of the canopy height model in the
  cell.

## Thresholds

The paper reports class means but no limits (Table III): crown cover of
22–44% in open types and 60–84% in closed ones, stand height of about 6 m in
low types and 10 m in tall ones. The defaults, closed from 50% cover and tall
from 8 m, lie between those means; a value equal to the threshold counts as
closed or tall. Every score is repeated for 40, 50 and 60% cover and 6, 8
and 10 m height. This bounds the threshold choice only: whether the 95th
percentile of the canopy height model matches inventory stand height, whether
first-return cover matches crown cover, and whether the dominant class of a
40 m cell represents mixed stands are not tested.

## Mapped classes

Where the forest type is unknown, as in Navarra, `mapped_class` gives every
cell the groups of one forest type (`--forest`, default the diverse forests)
and adds a class 0 for land outside forest: height below 5 m or cover below
10%, the thresholds of the FAO forest definition (FAO, 2018) applied to each
cell without its area and land-use criteria. A cell that crosses them moves
into or out of the forest structural class, which is not necessarily a change
of land use.

## The test in space

```bash
sfe data reference
sfe evaluate hazard --output outputs/hazard_space
```

Each landscape not marked test-only or pool is held out in turn. Gradient-
boosted trees trained on the others (at most 6,000 cells per landscape, drawn
once with a fixed seed) predict cover and height in its forest cells. The
group of the predicted structure is compared with the group of the LiDAR
structure. The land-cover baseline gives each forest type the most common
LiDAR hazard group of that type in the other landscapes, at the same
thresholds, a tie going to the lower group; it isolates what structural
information adds to a map that already knows the forest type. (Two
structures can share a group, so the modal structure, which the baseline
took before, is not the best single guess of the group.)

Scores: agreement, Cohen's kappa and its linearly weighted form, macro-
averaged F1, precision and recall per group, mean absolute error in groups,
the share of wrong cells two or more groups away and the share put too high.
At the default thresholds: 95% intervals of agreement and kappa from 2,000
bootstrap resamples of whole landscapes, the interval of the difference
between the two strategies, and the median per-landscape gain with a paired
Wilcoxon test. Where landscapes lie closer than 5 km to each other they form
a cluster (single linkage of their boxes), and the resampled unit is the
cluster: its landscapes are drawn together, and the Wilcoxon test runs on
the mean gain of each cluster. The 25 Portuguese landscapes are more than
5 km apart, each its own cluster; `cells.parquet` and the manifest record
the clusters.

`--predictors` replaces the embeddings by AlphaEarth alone, TESSERA alone or
the Sentinel-2 yearly summary of `sfe data baselines` (ten bands and three
indices, 10th percentile, median and 90th percentile), with the same
training cells. `--cells` scores a saved `cells.parquet` again without
refitting.

## The test in time

```bash
sfe evaluate update --registry configs/landscapes.yaml \
    --registry configs/landscapes_pool_navarra.yaml \
    --registry configs/landscapes_navarra_2017.yaml \
    --pair-suffix _2017 --targets cover,height --save-cells --output outputs/update_navarra_hazard
sfe evaluate hazard --test time --cells outputs/update_navarra_hazard/cells.parquet --output outputs/hazard_time
```

The per-cell predictions of every update strategy are classified into mapped
classes and scored against the mapped class of the new flight. The strategy
`lidar only` of the update test, a model given the old LiDAR structure alone,
is the control for the embeddings: the paired differences between `update`
and `lidar only` on the same cells are reported with landscape intervals. A cell has
changed when its class differs between the flights. The strategy `shifted`
is added: the old cover and height plus the mean change between the flights
in the landscapes outside its cluster of nearby landscapes (as the update
test's folds leave them out), which removes a uniform difference between
the surveys. In Navarra the difference is not uniform across classes, and
`lidar only` also captures the part that depends on the structure.

Scores per strategy: agreement over all cells, share of changed cells put in
their new class, share of unchanged cells kept, change precision (the share
of the cells a strategy changes whose class really changed), change F1,
false-change rate, balanced accuracy and Matthews correlation of the
changed/unchanged decision. At the default thresholds: bootstrap intervals
that resample whole clusters of nearby landscapes (the clusters of the
update test, which held each cluster out together and wrote it into its
cells; 13 clusters for the 46 Navarra pairs at 5 km), the median
per-landscape gain over the old map with a Wilcoxon test on the clusters'
mean gains, the composition
of the changes (between forest groups, into and out of the forest class)
with the share of each the update gets right, and the mean change of cover
and height in cells whose class did not change, by class.

## Outputs

| File | Content |
| --- | --- |
| `results.csv` | One row per test, strategy, threshold pair and metric, with `low` and `high` for intervals |
| `landscapes.csv` | Agreement per landscape and strategy at the default thresholds |
| `confusion.csv` | Space test: LiDAR group against predicted group |
| `cells.parquet` | Space test, when fitted: forest type, LiDAR and predicted cover and height per cell |
| `summary.txt` | The main scores and intervals |
| `manifest.json` | Command, arguments, inputs and outputs with hashes, seeds and environment |

Results are in [RESULTS.md](RESULTS.md#structural-fire-hazard) and the limits
in [SCIENTIFIC_LIMITS.md](SCIENTIFIC_LIMITS.md).

## Hazard maps

```bash
sfe map predict --bbox=-8.30,40.10,-8.25,40.14 --year 2024 --output maps/box.tif
sfe map hazard --structure maps/box.tif --output maps/box_hazard.tif
```

`sfe map hazard` reads a structure map written by `sfe map predict` (bands
`cover`, `height`, `shrub`, `stype`, and the band widths of a model trained
with `--confidence`) or by `sfe map update` (`cover`, `height`, `shrub`). The
bands are found by name, not by position; values equal to the raster's
nodata, or not finite, are missing.

- **Grid.** The output keeps the CRS, transform and shape of the structure
  map. The map must be north-up and its cell size a whole multiple of the
  10 m COS pixel (every map the package writes has 40 m cells).
- **Forest type.** The dominant COS 2025 level-4 class of each cell, from the
  10 m pixel centres of the COS polygons (`--cos`, by default
  `raw/cos/cos2025v1.gpkg` under the data root, else under the workspace), mapped to the forest types of
  [Inputs](#inputs). This is the rule of `sfe data reference`, so on a
  landscape grid the map uses the forest types of the test in space. COS
  2025 is in EPSG:3763 and is not reprojected: a structure map in another CRS
  is refused (write it with `sfe map predict --crs EPSG:3763`, the default),
  so with COS the hazard maps cover mainland Portugal only. Elsewhere, or
  with another forest map, give a polygon layer of forest types
  (`--forest`, `--forest-field` and the table of `sfe map forest-table`;
  [CLI.md](CLI.md#sfe-map-hazard)).
- **Classes**, decided in this order: no data (255) where no COS class covers
  the cell; 0 where the COS class is not one of the forest classes, whatever
  the structure; no data where the cell is forest but its cover or height is
  missing; else the group 1 to 4 of the predicted cover and height at
  `--cover-cut` (default 0.5) and `--height-cut` (default 8 m). The class 0 of
  the [mapped classes](#mapped-classes) (height below 5 m or cover below 10%)
  is not applied: a forest cell is classified by its structure, as in the
  test in space.
- **Output.** A one-band GeoTIFF (uint8, nodata 255) with a colour table and
  the class names in its tags; a JSON sidecar `<output stem>.json` with a
  warning, the input map and its sidecar, the COS file, layer and field, the
  CRS and cell size, the thresholds, the rule, the classes, the forest types
  and groups, the number of cells of each class and forest type, and the
  package version; and the run manifest `<output stem>.manifest.json`
  ([PROVENANCE.md](PROVENANCE.md)).

Thresholds outside their range are refused before any file is read (exit 2).
A structure map without bands named `cover` and `height`, a rotated grid, a
cell size that is not a multiple of 10 m or a CRS other than that of the COS
map exit 2; a missing or unreadable structure map, a missing COS file or a
map that no COS polygon covers exit 3. In ArcGIS Pro, tools 3.3 and 3.4 of
the toolbox run this command
([shells/arcgis/README.md](../shells/arcgis/README.md)).

Limits:

- The map classifies **predicted** structure and has not been checked at the
  place it covers. Where the test in space applies (Portuguese forest,
  landscapes left out of training), the groups from the embeddings agree with
  the LiDAR groups in about 80% of the forest cells, half of the wrong cells
  are two or more groups away, and group 4 (closed, low maritime pine,
  eucalypt and *Acacia*) is reproduced poorly
  ([RESULTS.md](RESULTS.md#structural-fire-hazard)). For a year or a place
  outside those conditions the agreement is not known.

  > Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the agreement of about 80% to move and group 4 to become rarer.

- The groups are a structural potential under one simulated weather
  scenario (Fernandes 2009), not an observation or a simulation of fire
  behaviour at the place mapped.
- The forest type is the dominant COS class of the cell: a mixed stand takes
  the type of its largest share. The thresholds bound a choice the paper does
  not make ([Thresholds](#thresholds)).
- A map of `sfe map update` carries the errors of the update (the test in
  time) and those of the old LiDAR map it starts from.

## The map sheet of a test landscape

The default map of a landscape with LiDAR, for a report, an abstract or a
poster: predicted groups against the LiDAR groups, in one fixed layout
(`structure_from_embeddings.figures.map_sheet`, its frame and style in
`figures.map_frame`).

```bash
# the predictions of a hazard head, numbered by the rows of its base meta
sfe figures map-sheet --predictions work/hat_mlp_context_traj_full.parquet \
    --cells-meta work/c_meta.parquet --landscape caramulo \
    --basemap basemaps/ne_10m_admin_0_countries.zip --output outputs/map_sheet_caramulo.png
# the cells of a test in space (the four equal panels: --layout panels)
sfe figures hazard-maps --cells outputs/hazard/cells.parquet --landscape caramulo --registry configs/landscapes.yaml
```

![The map sheet of Serra do Caramulo: predicted hazard groups, LiDAR groups, errors and tables](figures/map_sheet_caramulo.png)

- **Inputs.** `--predictions`: a Parquet or CSV file of per-cell
  predictions of any head, with `cover_hat` and `height_hat` (or
  `pred_cover`, `pred_height`) and either a `cell_id` or an index that
  numbers the rows of `--cells-meta` (a `<prefix>meta.parquet` of the hazard
  heads, whose LiDAR cover, height and forest type then serve the table of
  all landscapes). The landscape drawn comes from its tables in the data
  roots and the reference root of `[hazard_heads]` (or `--data-root`,
  `--reference-root`): the main table (LiDAR cover and height, cell
  centres), `reference_40m.parquet` (the forest type) and `mdt_2m.tif`.
- **Panels.** A: the groups of the predicted cover and height, half
  transparent over a multidirectional hillshade of the terrain model (lights
  from 225, 270, 315 and 360 degrees at 45 degrees); B: the LiDAR groups;
  C: the forest cells whose predicted group is lower (under-predicted, red)
  or higher (over-predicted, blue) than LiDAR's, both shares in the title.
  Cells outside the forest types show the relief under a light veil.
- **Frame.** Graticule in degrees and minutes (in the CRS of the landscape's
  registry entry), the legend of the four groups and "not forest", a scale
  bar of 0 - half - whole true to panel A, a north arrow, and a locator: the
  land part of the outlines (`--basemap`, or `basemap` of `[figures]`,
  [CONFIGURATION.md](CONFIGURATION.md#settings-the-figures-table)) that holds
  the landscape, with every landscape of the predictions inside it.
- **Tables.** Per LiDAR group, for the landscape and for every landscape of
  the predictions: share of the scored forest cells, and the shares
  predicted right, under- and over-predicted, with the row of all forest
  cells (`experiments.hazard_heads.measures.group_table`). On the same cells
  the row of all cells gives the `agreement`, `under` and `over` of the
  hazard-head measures, and groups 3 and 4 their `g3 found` and `g4 found`.
- **Note.** The cell size and the terrain model, then how the prediction
  was made, in plain words, from the run record beside the predictions
  (`<stem>.json`, the `hat_<name>.json` of a head: its model, predictors and
  folds; else the folder's `manifest.json`, e.g. of the test in space);
  `--record` names another. The model and each predictor block are named
  through one table (`MODEL_WORDS`, `BLOCK_WORDS` of
  `experiments.hazard_heads.sheet_inputs`): "Predicted by a neural network
  on the satellite embeddings with neighbourhood, forest type, fire history,
  terrain and yearly trajectory, fitted in 5 folds of whole landscapes: ...".
  The variant name is kept in the sheet's manifest (`config.head`), not on
  the map.

| Case | Behaviour |
| --- | --- |
| No terrain model | Drawn on an even grey; the note and the manifest say so |
| Forest cells missing from the predictions | Drawn as "no prediction" in A, left out of C and the tables, counted in the note |
| No forest type in the landscape (no reference) | The four structures (open or closed, low or tall) instead of the groups; a cell is forest by its own cover and height (5 m, 10%); C and the tables give the cells in another class |

Limits: the sheet shows a test, not a product. The locator and the
graticule need the CRS of the landscape; the frame does not check that the
outlines and the landscapes share a region. One sheet of a 5 x 5 km
landscape (Caramulo, predictions numbered by a cells table of 10 million
rows) took 24.7 s and a peak working set of 1,290 MiB on one thread.

## Hazard heads: rerunning the tables

`sfe evaluate hazard-heads` reruns the battery of heads aimed at groups 3
and 4 (closed and low stands, the hard case of the test in space): the
reference trees, the tree variants, the network on the frozen embeddings,
the confirmation on reserve landscapes kept out of every choice, and the
landscape-block intervals. Module:
`structure_from_embeddings.experiments.hazard_heads`; the variants are in
its `variants.yaml` (`--variants` reads another file).

**Design.** Test: the forest cells (COS 2025) of the 25 panel landscapes of
`configs/landscapes.yaml`, in 5 folds of whole landscapes (the names sorted,
in the order of `numpy.random.default_rng(2027).permutation`, the k-th
landscape of that order in fold `k % 5`). Training: every cell of the panel
landscapes outside the fold and of reserve landscapes of
`configs/landscapes_pool.yaml` and `configs/landscapes_pool_pt2.yaml` that
lie more than 500 m from every panel box, taken in one fixed order (the same
permutation of their sorted names): base `b_` the first 150, base `c_` all
of them. Closed and low cells (cover at least 0.5, height below 8 m) weigh
8 unless a variant says otherwise. The confirmation fits one model on the
base `c_` (or `ct_`) without the last 100 reserve landscapes of the fixed
order and scores their forest cells. The fixed order, the nested subsets
(`reserve`) and the held-out landscapes take the random reserve only: the
targeted landscapes (`t001` to `t182`) are training cells and are never
held out, so `c_` and `ct_` hold out the same 100 landscapes. The fixed
order was drawn on 1 December 2026 from the 485 reserve landscapes built at
that time; the 15 finished later (`reserve_late` of the variants file; none
within 500 m of the panel) are training cells of the full bases in the same
way, so `b_` and the held-out landscapes do not change with them.

**Inputs.** Only `prepare` and `build-baselines` read landscapes, from the roots of the
`[hazard_heads]` table of `settings.toml` ([CONFIGURATION.md](CONFIGURATION.md)),
or of the options `--data-root` (repeatable), `--reference-root` and
`--yearly-root`, which replace them:

| Root | Holds | Default |
| --- | --- | --- |
| data roots | built landscapes: `<name>/table_40m.csv`, `<name>/targets/points_10m.npz`, `cells_10m/<name>/table_10m.parquet`; searched in order | `paths.data` |
| reference root | `<name>/reference_40m.parquet` (COS level-4 class, terrain; `sfe data reference`), `<name>/burned_40m.csv` (burned share per period and year; `sfe data burned`); tried first for `baselines_40m.csv` and the transfer landscapes; a list of folders is searched in order for each landscape (a layout with the side tables inside each landscape folder gives the same folders as the data roots), and new tables go to the first | the first data root |
| yearly roots | `<name>/embeddings_10m_<year>.npz` and `<name>/missing_<year>.txt`, 2017 to 2025 (`yearly-embeddings` writes them into the first); a landscape's folder is taken from the first root that holds it | none; needed by the trajectory, sequence and transfer steps |
| base folders | base files kept outside the work folder (`base_folders`): every command reads a base file from the work folder, else from the first base folder that holds it; put the fastest disk first (the temporal head reads its base in random chunks) | none |

A root or folder that does not exist stops the command (exit 2) and names it.

**Commands**, in order (`--work` defaults to `<paths.outputs>/hazard_heads`;
run with `sfe --threads 1` on a shared machine):

```bash
sfe --threads 1 evaluate hazard-heads prepare --work W          # panel, pool, base, full, traj, traj-full, fine
sfe --threads 1 evaluate hazard-heads build-baselines --work W --lane 0 --lanes 4   # one of 4 processes
sfe --threads 1 evaluate hazard-heads prepare --work W --steps baselines,baselines-full,transfer,nav
sfe --threads 1 evaluate hazard-heads prepare --work W --steps trajpast,trajpast-full,trajpast-transfer,seq
sfe --threads 1 evaluate hazard-heads prepare --work W --steps targeted-reference,targeted,targeted-traj,bt,targeted-shares
sfe --threads 1 evaluate hazard-heads prepare --work W --steps seq-full,targeted-trajpast,targeted-seq,ct   # base of the retained model
sfe --threads 1 evaluate hazard-heads fit reference --work W    # the reference row
sfe --threads 1 evaluate hazard-heads fit temporal_final_full --work W   # the retained model on the panel
sfe --threads 1 evaluate hazard-heads fit mlp --work W          # one variant by name (several names allowed)
sfe --threads 1 evaluate hazard-heads fit --work W              # a worker: every variant left; start several
sfe evaluate hazard-heads report --work W                       # battery.csv
sfe --threads 1 evaluate hazard-heads confirm --work W          # the confirmation runs, then confirm.csv
sfe --threads 1 evaluate hazard-heads transfer --work W         # the transfer runs, then transfer.csv
sfe evaluate hazard-heads compare --work W                      # compare.csv, compare_pairs.csv
sfe evaluate hazard-heads intervals --work W                    # intervals_panel.csv, intervals_confirm.csv, *_pairs.csv
```

`prepare --steps` chooses steps; a step whose output exists is skipped
unless `--force` is given. Beyond the default steps: `transfer` (the base
`t_` of the transfer regions of the variants file, Spain, Navarra and the
Canary Islands, with its trajectories), `nav` (the diagnostic base `bn_`:
`b_` and the Navarra cells of `t_`, without forest type, fire history or
terrain; they only train), `baselines` and `baselines-full` (the
Sentinel-2 summary, the ETH 2020 height and the Sentinel-2 mean of the 8
neighbours for each cell of `b_` and `c_`, taken by column name from the
`baselines_40m.csv` of each landscape, NaN where a landscape or cell has
none). `build-baselines` writes those tables with `sfe data baselines`
over several data roots (lanes for parallel processes, `STOP_BASELINES`
to stop, `--height-map-cache` for the ETH tiles); a height-map tile the
server answers with an empty or unreadable file is not kept in the cache
and its cells get no height-map value, and a landscape that fails does not
stop the others.

Every fit, by name or by a worker, waits until the memory a process can
take (on Windows the smaller of the free physical memory and the free
commit) reaches the variant's `gb` (default 14) plus 4 GiB; none starts
without it. A worker claims a variant by making
`claims/<name>`, skips the variants that are fitted, claimed or whose
`needs` are missing. A `MemoryError` gives the claim back; another error keeps
it and stops the worker; a file `STOP_BATTERY` in the work folder stops
every worker before its next fit. The network variants need torch (the
`nn` extra; a GPU when there is one); without it they stop with a message
naming the extra and the tree variants still run.

**Trajectory.** The block `traj` summarises the embeddings of every year
2017-2025 (trend, spread, change since the earliest year), so a landscape
flown in 2024 saw 2025, a year a map of 2024 cannot have (#103). The block
`trajpast` takes the years up to and including the survey year only (steps
`trajpast`, `trajpast-full`, `trajpast-transfer`); it is the trajectory of
the retained head (`mlp_context_trajpast_full`, confirmation
`c_context_trajpast`, transfer `x_context_trajpast`). The variants with
`traj` are kept to reproduce the earlier rows and are superseded.

**Temporal head** (#103, kind `temporal`): a small transformer over the
yearly vectors of each cell up to the survey year, ordered relative to the
flight year, joined with the context block (`temporal_context`, three
seeds). The steps `seq`, `seq-full` and `targeted-seq` write the sequences
of `b_`, `c_` and `tg_` (`<prefix>seq.npy`, float16, with a mask of the
usable years and the flight year of each cell); a year after the survey is
never usable and the reader never takes it. torch is optional. A temporal
variant may be a confirmation (`holdout`, as the network): `c_temporal`
and `ct_temporal` (two seeds each).

**Retained model** (#103, #104): the temporal head with the context,
trained on `ct_` (`c_` followed by `tg_`: the panel, the 485 usable random
reserve landscapes and the 180 targeted landscapes; step `ct`):
`temporal_final_full` on the panel test, `ct_temporal` and `ct_temporal_s1`
on the confirmation. The rows and pairs that compare it with the
Sentinel-2 analogue and with the earlier heads are in the `compare` and
`intervals` sections of the variants file.

**Targeted landscapes** (#104): `configs/landscapes_pool_targeted.yaml`,
drawn by the rule in [DATA.md](DATA.md#targeted-pool). The steps write their
reference and burned tables into the reference root
(`targeted-reference`, `targeted-burned`: `sfe data reference` and
`sfe data burned` with a folder apart; `--cos` and `--burned-layers` name
their sources), the base `tg_`,
its trajectories, the base `bt_` (`b_` followed by `tg_`, the panel folds
unchanged) and `targeted_shares.csv`. `mlp_context_bt` (150 random + the
targeted landscapes) is compared with `mlp_context_r287` (287 random) in
`compare`.

**Comparison** (`compare`): the panel measures of the mean prediction of
the runs of each row of the `compare` section (seed means) and the paired
landscape-block intervals of the first row of each pair minus the second.

**Transfer.** A transfer run fits one network on every cell of a
Portuguese base and scores every cell of `t_`, in pieces of 200,000 rows,
on structure (cover and height errors, agreement of the four shapes,
closed and low found and precision) by region: forest types and fire
history exist only in Portugal. A run whose training holds a landscape of
`t_` is refused unless marked `diagnostic: true`; the rows of a diagnostic
run in `transfer.csv` say so, and are not transfer results. The base `bn_`
(issue #106) is such a training: no run trained on it reports a transfer
to Navarra.

**Outputs** (in the work folder):

| File | Content |
| --- | --- |
| `meta.parquet`, `emb.npy`, `ctx.npy` | panel cells: targets, forest type, fire history; embeddings; their 3 x 3 neighbourhood means |
| `reserve_meta.parquet`, `reserve_emb.npy` | the reserve pool |
| `b_*`, `c_*` (`meta.parquet`, `emb.npy`, `ctx.npy`, `traj.npy`, `trajpast.npy`) | the two bases; `traj`: yearly trend, spread and change since the earliest year of each embedding dimension; `trajpast`: the same up to the survey year |
| `b_seq.npy`, `b_seqmask.npy`, `b_seqflight.npy` (and of `c_`, `tg_`, `ct_`) | the yearly sequences of the temporal head |
| `tg_*`, `bt_*`, `ct_*`, `targeted_shares.csv` | the targeted base, `b_` + targeted, `c_` + targeted, and the shares of closed and low cells |
| `compare.csv`, `compare_pairs.csv` | seed means of named rows and their paired intervals |
| `f_meta.parquet`, `f_emb.npy` | 10 m cells: every panel cell, 25,000 per reserve landscape of `b_` |
| `reserve_hat_150.parquet`, `results_reserve_150.json` | the reference predictions and its measures |
| `hat_<variant>.parquet`, `hat_<variant>.json` | predictions of a variant on the panel cells; trees, minutes, device and spec |
| `confirm_<run>.parquet` | predictions of a confirmation run on the forest cells of the held-out landscapes |
| `t_*`, `bn_*` | the transfer base (with `region`) and the diagnostic base |
| `b_baselines.npy`, `c_baselines.npy` | 80 columns per cell: 39 Sentinel-2, 2 ETH 2020 height, 39 Sentinel-2 means of the 8 neighbours (blocks `s2`, `chm`, `s2ctx`) |
| `transfer_<run>.parquet`, `transfer.csv` | predictions of a transfer run on every cell of `t_`; its measures by region and over all |
| `battery.csv` | measures of every head: group 4 and group 3 found and precision, agreement, under, over, groups 3 and 4 together, height RMSE and bias in group 4, average precision of group 4 among maritime pine, eucalypt and *Acacia*, precision at 30% and 50% of group 4 found; also 3 x 3 smoothing, the height cut chosen in the training folds and means of heads |
| `confirm.csv` | the same measures on the held-out reserve landscapes |
| `intervals_panel.csv`, `intervals_confirm.csv` | 95% intervals from 2,000 draws of whole landscapes (seed 2027), and of the paired difference from the reference row |
| `intervals_panel_pairs.csv`, `intervals_confirm_pairs.csv` | the paired intervals of the further pairs of rows of each table (first minus second) |
| `<table>.manifest.json` | command, inputs with hashes, outputs, warnings |

**Reproducing the earlier runs.** The variants file holds the values of the
scratch battery that produced the earlier tables (phase 1, phase 2 with the
seeds and the quantile 0.40 of the network with context and trajectory on
the full reserve, and the confirmation runs `c_*`); the seeds,
standardisation in pieces, 16-bit path, weights, losses and OneCycle settings
are those of the scratch code, so a rerun on the same data agrees within the
seed noise of the GPU. The convolutional pilot is not part of it. The
Sentinel-2 network of 2026-12-04 is `mlp_sentinel2`: in the scratch file it
was named `mlp_s2`, the name of the network of seed 2, whose predictions it
replaced there; the variants file now refuses a name given twice.

**Fire history** (the `fire` block): one rule for panel and reserve cells
(`prepare.fire_features`). Only the years before the survey year enter (the
survey year is left out: whether its fire came before or after the flight
is not known); a cell burned in a year when at least half of it burned; the
block holds the years since the last fire (60 when none), the number of
fires and the largest burned share of the last 10 and of the last 20 years
before the survey. Results before 2026-12-04 used fires of every year, at
any share, for the reserve cells; the affected fits were rerun.

The reference trees set a tenth of the panel and reserve cells aside for
the early stop in one draw, the tree variants in another, as the scratch
code did.

Limits: the targets are LiDAR-derived and there is no field validation;
many heads are compared on the same five folds, so the best row is
optimistic by selection, which the confirmation on 100 held-out reserve
landscapes addresses for the network rows only.

## Beyond the classification

An earlier design for simulating potential fire behaviour from LiDAR and
embedding structure (national fuel models, canopy fuels, Rothermel and
Van Wagner, ERA5-Land weather scenarios) was not implemented; it remains in
the git history (commit `3c6ba6a`).

## References

- FAO: Terms and definitions: FRA 2020, Forest Resources Assessment Working
  Paper 188, Food and Agriculture Organization of the United Nations, Rome,
  2018.
- Fernandes, P. M.: Combining forest structure data and fuel modelling to
  classify fire hazard in Portugal, Ann. For. Sci., 66, 415,
  <https://doi.org/10.1051/forest/2009013>, 2009.
- Hardy, C. C.: Wildland fire hazard and risk: problems, definitions, and
  context, Forest Ecol. Manag., 211, 73–82,
  <https://doi.org/10.1016/j.foreco.2005.01.029>, 2005.
