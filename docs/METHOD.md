# Method

## Grid and landscapes

Each landscape is a WGS84 box in `configs/landscapes.yaml` with its LiDAR
flight year. The analysis grid has 40 m cells in the landscape's CRS
(EPSG:3763 in mainland Portugal; elsewhere the projected CRS of the point
clouds, given in the registry or read from the files), aligned with the
top-left corner of the landscape's 2 m terrain mosaic. Row 0 is the northern
row; `x_center` and `y_center` are in the same CRS.

## LiDAR targets (`structure_from_embeddings.lidar.layers`, `structure_from_embeddings.data.targets`)

Source: classified LiDAR point clouds; in mainland Portugal, the LAZ tiles of
the DGT national airborne survey. For every source the 2 m terrain is the
mean height of the ground returns of each pixel, gaps filled by linear
interpolation, and the 2 m surface the terrain plus the highest first return
above the terrain (`structure_from_embeddings.lidar.surfaces`); a pixel
without a first return has no surface, and both models have no value off the
support of the data (pixels with a return or next to one). The terrain
under a return is interpolated bilinearly between the pixel centres, the
planes of the outermost centres extended to the edge of the grid
(`lidar.layers.terrain_at`): measured against the pixel that holds it, a
return on a slope is up to tan(slope) × 1.4 m too high or too low, which put
bare ground of slopes above about 27° in the 0.5–2 m layer. The DGT's published terrain (MDT)
and surface (MDS) models give only the grid of a Portuguese landscape: they
come as two products, neither on this rule (tagged Area: mean ground and about
the mean first return; tagged Point: lowest ground and highest first return).
The tag of each published tile is recorded in `dgt_tiles/terrain_products.json`.

| Target | Definition |
| --- | --- |
| `height` | 95th percentile of surface − terrain over the pixels of the cell that have a first return (m) |
| `cover` | first returns above 2 m ÷ all first returns |
| `share_<layer>` | returns in the layer ÷ all returns |
| `dens_<layer>` | −ln(returns below the layer ÷ returns below or in the layer) |
| `shrub` | `dens` of the 0.5–2 m layer |
| `stype` | structure type: k-means (six classes) on the layer shares, cover and log(1 + height) of all landscapes pooled, numbered by increasing mean height |

Layers are 0–0.5, 0.5–2, 2–4, 4–8, 8–16 and above 16 m. Only ground and
vegetation returns (classes 2–5) are counted, without the returns flagged as
overlap (the LAS 1.4 bit of a second flight line, dropped in the terrain and
surface too), and ground returns are kept so that shares and cover are
fractions of everything the pulses hit. A pulse
whose first return is in a dropped class (noise) keeps its later returns
without a first one; each build records two bounds of their share of the kept
returns (`targets/returns.json`, or `lost_first` in the `build.json` of a
provider landscape): the lower one, the kept later returns (return number 2
or more) less those the kept first returns can own (n - 1 for each of n
returns), and the upper one, the smaller of the kept later returns and those
the dropped first returns could own, by the class of the dropped first
return. It logs both and warns, naming those classes, when the lower bound
exceeds 2%. A second flight line dropped whole by its class drops the later
returns of its pulses too, so it raises the upper bound only. The bounds need
return numbers, which a landscape gives when any of its points has one. The targets are not corrected for it. Ground
returns count in the lowest layer whatever their height above the terrain, as
in the fuel strata, so ground on a slope is never counted as vegetation; the
higher layers hold vegetation returns only. Heights, of the layers and of the
fuel strata, are above the bilinear terrain. Heights
outside −2 to 60 m are ignored. A cell needs at least 80% of its pixels on the
support of the data, at least one pixel with a first return, a canopy height
of at most 60 m and at least 2,000 returns (the landscape's `min_returns`).
The cells are 40 m in the 40 m tables; `sfe data build` makes the tables of
20 and 10 m cells too, from the products it keeps ([DATA.md](DATA.md)): the
same rules then hold on the 25 or 100 pixels of a 10 or 20 m cell, and the
minimum of returns keeps its density per square metre, scaled by the area of
the cell (2,000 returns on 40 m cells are 500 on 20 m cells and 125 on 10 m
cells).
No other rule changes with the cell size. A pixel whose canopy only later
returns reached is left out of the height and of the canopy-height cover
instead of reading as bare ground (it gave 0 m), and the share of pixels with
a first return is kept as `first_return_fraction`, the column to filter on:
a cell kept with one such pixel of 400 has its height from that pixel. Each
build records the share of the kept cells below 0.5 (`sparse_first` in
`targets/returns.json`, or in the `build.json` of a provider landscape) and
warns, naming their number, when it exceeds 5%. In a sparse survey the
highest first return of a 2 m pixel still sits below the canopy top: thinning
real tiles to 0.5 to 1 pulse per m² lowers forest height by 1.2 to 2.6 m.

The density formula corrects for occlusion: a layer under a dense canopy
receives fewer pulses, so its returns are compared with the pulses that
reached it, not with all pulses.

## Predictors (`structure_from_embeddings.data.embeddings`)

AlphaEarth (64 dimensions) and TESSERA (128 dimensions) annual embeddings for
the flight year. Each product is read once for the landscape, resampled by
nearest neighbour to a 10 m grid aligned with the cells, and averaged over the
16 pixels of each cell. No encoder is trained or fine-tuned.

Reference predictors (`structure_from_embeddings.data.landcover`): fractions of each COS 2025
level-4 land-cover class per cell, and mean elevation, slope, northness and
eastness from the terrain model.

## Models (`structure_from_embeddings.methods.models`)

| Name | Model | Settings |
| --- | --- | --- |
| `ridge` | standardised inputs, Ridge regression | alpha 1 |
| `trees` | histogram gradient-boosted trees | 200 iterations, 15 leaves, learning rate 0.1 |
| `mlp` | standardised inputs, neural network, one fit per target | layers 128 and 64, early stopping |
| `net` | standardised inputs and targets, one network for cover, height, shrub layer and type (`structure_from_embeddings.methods.netmodel`, torch) | three layers of 128, dropout 0.1, AdamW, 3,000 steps of 16,384 cells, loss = mean squared error + cross-entropy |

`net` is the one-cell network of the spatial test as a model kind. Where a
test fits one model per target (`sfe evaluate update` and
`sfe evaluate trajectory`), `net` fits one network per target;
`sfe evaluate structure` and `sfe map train` fit the joint network. The
attribution test always fits trees. `net` is meant to be trained on every
cell (`--max-train-cells 0`). On a GPU a fit takes seconds; with `--jobs`
above 1 each worker opens the GPU.

Which models an experiment of `sfe evaluate structure` fits is fixed by
`structure_from_embeddings.experiments.routing` and recorded as `routing` in
the run's manifest: `within`, `unseen`, `transfer`, `curve` and `sources`
fit every kind of `--models`; `baselines`, `landcover`, `features`,
`reliability` and `layers` always fit trees (`layers` its own tree models
for each layer); `classes`, `calibration`, `scaling` and `scaling-origin`
fit the one kind given when it gives class probabilities, and trees when
`--models` names ridge or several kinds. The landscape maps of a run show
trees when they were fitted, else the first kind.

With `sfe map train --confidence N` the model also stores N ensemble members, each
trained on a bootstrap sample of the landscapes, and a band per target
fitted with each landscape left out in turn (a single model's error, the
ensemble's spread), the cells of the other landscapes within 500 m of it
left out of those fits as in `calibration`. The band has a half-width per class of predicted value
(height below 2, 2–5, 5–10, 10–20, above 20 m; cover below 0.1, 0.1–0.4,
above 0.4), the 90% quantile of the error in that class with each landscape
weighted equally, stretched by spread / usual spread where the ensemble
spread is above the median spread of that class in the training
landscapes. `sfe map predict` writes that half-width for cover and height and the
probability of the predicted type. This takes about N + 1 fits per training
landscape.

Settings are fixed. There is no tuning, so no score is selected on test data.

## Experiments (`structure_from_embeddings.experiments.structure`)

| Experiment | Design |
| --- | --- |
| `within` | Inside each landscape: 1 km blocks in five folds, training cells within 500 m of a test cell removed |
| `unseen` | Train on all other landscapes, predict the held-out one |
| `curve` | The unseen test with 1 to N−1 training landscapes: ridge on up to six random subsets at every step, the other models on two subsets at 1, 2, 4 and 8 training landscapes and at N−1 |
| `sources` | `within` and `unseen` for AlphaEarth alone, TESSERA alone and both |
| `landcover` | `within` and `unseen` for land cover, land cover + terrain, embeddings, and all three, with the tree model |
| `baselines` | `within` and `unseen` for the Sentinel-2 summary, embeddings, both, and the public height map as a predictor; plus the height map read directly against LiDAR height |
| `layers` | Skill per height layer inside each landscape, and the skill that remains after canopy height and cover are regressed out |
| `transfer` | Train once on every landscape that is not test-only and predict each test-only landscape |
| `features` | `within`, `unseen` and `transfer` for the embeddings plus within-cell spread, neighbourhood means and the multi-year mean (`sfe data features`) |
| `reliability` | Five models on bootstrap samples of training landscapes; the spread of their predictions against the error of their mean |
| `classes` | Structure type with six types and with three cover groups, overall and on the cells with the highest class probability. A cell's cover group is the cover group of its structure type (the type's mean cover below 10%: open, 10–40%: sparse, above 40%: closed, over every landscape that may train, the held-out one included), for the LiDAR and the guess alike, so a perfect type classifier scores 100%; the run records the map in its manifest `parameters` (`cover_group_of_type`) |
| `calibration` | Five models on bootstrap samples of training landscapes, each with its own seed (`structure_from_embeddings.experiments.structure.calibration`). Type: expected calibration error of the mean class probability over ten bins. Cover and height: a 90% band, the ensemble spread times a factor fitted on the out-of-landscape errors of the other landscapes (a jackknife calibration with landscapes as the unit: the factor holds no error of the tested landscape, but the models behind the other errors trained on it, so it is not split conformal); reported as the share of LiDAR values inside the band and its mean half-width. The same predictions also give three other bands: the spread times a factor per class of predicted value, a fixed width per class, and the fixed width stretched where the spread is above its usual value for the class (the band `sfe map train --confidence` uses) |
| `scaling` | Models trained on growing random subsets of the `pool` landscapes, each scored on the same panel of non-pool landscapes, test-only ones included. Its cover groups are those of `classes`, with the types' mean cover on the panel; the map is logged and recorded as in `classes` |

Test-only landscapes never train and never define the structure types. They
are scored by `transfer`, the transfer part of `features`, `reliability`,
`classes` and `calibration` (by a model trained on every other landscape) and
by `scaling` and `scaling-origin` (as members of the panel); the other
experiments leave them out.

The structure types of a run are defined by every landscape that may train
(neither test-only nor pool), unless `--type-reference` names the defining
landscapes; the manifest records them as `type_reference`. Runs given the
same reference share one typology whatever else they train on, so their
type scores can be compared.

The tests that hold landscapes out on map coordinates keep the 500 m buffer
of `within` between landscapes too: the training cells within 500 m of a
cell of a held-out landscape on the ground are removed before any training
cap (`structure_from_embeddings.methods.validation.far_from`). Distances are
measured in the training landscape's CRS, a held-out landscape of another
CRS (across a national or UTM-zone boundary) being carried into it, and two
spellings of one CRS count as one. This applies to `unseen`, `transfer`,
`curve`, the unseen and transfer parts of `sources`, `baselines`,
`landcover` and `features`, `reliability`, `classes`, `calibration` (each
ensemble), `scaling` and `scaling-origin` (pool cells near a panel cell),
the hazard test in space, the fuel test, the common model of the
attribution test (pool cells near a panel cell), the leave-one-out fits of
the bands of `sfe map train --confidence`, and the unseen-landscape test of
`sfe map train` and `sfe map test`; the attribution folds leave out the
training blocks within 500 m of a held-out 1 km block. Three tests hold out
whole landscapes without it, because their paired tables keep no map
coordinates (the cells of the two flights are matched, then x and y are
dropped): the update and
trajectory tests (`sfe evaluate update`, `sfe evaluate trajectory`, folds
that deal whole clusters of landscapes closer than 5 km; the hazard test in
time scores the update's cells) and the test of an update model
(`sfe map train-update`, `maps.update`), which leaves out one cluster of
nearby pairs at a time and the pairs whose box lies within 500 m of it
(pairs that all form one cluster leave nothing to test: the model is then
saved untested with that reason, which `sfe map update` and the sidecar of
its map give). The spatial
test of the network heads (`sfe evaluate spatial`) trains on the whole
grids of the other landscapes, without the buffer; none of its 25
Portuguese landscapes lies within 500 m of another. Landscapes that share ground would otherwise train on the cells they
are tested on: palma_tilos and palma_barlovento share 468 cells (their
boxes touch and the grids are snapped outward), and the grids of
gomera_garajonay and gomera_norte are 400 m apart. Reading a registry logs
every two grids closer than 500 m, except the copies of one ground (an
identical grid: one CRS, origin and shape, whatever the names), which it
counts in one line: the 25 Portuguese landscapes rebuilt from their points
and the 50 Navarra landscapes flown twice. `sfe data add` refuses a box whose
grid overlaps or touches that of a registered landscape. Where the data root
holds a landscape, its built grid counts (a Portuguese landscape is built on
the mosaic of whole published tiles, up to a kilometre past its box), for
the warning of `sfe data build` too; elsewhere the grid of its box.

Training caps (`--max-train-cells`, 6,000 by default; 0 for every cell). In
`sfe evaluate structure` every fit across landscapes takes at most that many
random cells of each training landscape, drawn with a fixed seed
(`structure_from_embeddings.data.subsample`): the held-out and transfer fits
of `unseen`, `transfer`, `curve`, `sources`, `baselines`, `landcover` and
`features`, the fits of `classes` and `scaling`, and each ensemble member of
`reliability` and `calibration`, which draws its own cells. Ridge, where it
is fitted, is exempt and uses every cell. The fits inside one landscape
(`within`, the within parts of `sources`, `baselines`, `landcover` and
`features`, and `layers`) use every cell of their folds. Pool landscapes are
read with at most that many cells each. The other commands cap every
training landscape too: the hazard test in space, the update and trajectory
tests, the fuel test, `sfe map train`, `sfe map predict` and
`sfe map train-update` at 6,000, the attribution test at 3,000 per pool
landscape, and the spatial test its trees at 6,000 (the networks see every
cell).

### The random pool

The 25 Portuguese landscapes were chosen by hand. The `scaling` experiment
uses landscapes drawn at random instead (`sfe data sample`,
`structure_from_embeddings/data/sampling.py`): boxes of 0.05 by 0.045 degrees, at least 95% on
land, at least half in forest, shrubland, agroforestry or sparse vegetation,
every LiDAR tile present from one flight year, at least 5 km from every
existing landscape and 1 km from each other, spread over nine strata (north,
centre and south crossed with the dominant wild cover). Portugal uses the COS
2025 land-cover map and the DGT catalogue; Spanish regions use ESA WorldCover
2021, with its classes mapped to the COS classes of the same role, and the
regional tile lists. The pools behind the documented results were drawn
with seed 2027; later draws, which avoid every earlier box, used seeds 2028
to 2030 ([DATA.md](DATA.md#registries)). Each pool was committed before any
score was computed on it and is never drawn again. In
`sfe evaluate structure` pool landscapes only train: every other experiment
leaves them out and they never define the structure types. The update and
trajectory tests and `sfe map train-update` pair landscapes by name (`X` and
`X<suffix>`) and ignore the pool and test-only flags: the Navarra pairs are
the pool landscapes of `configs/landscapes_pool_navarra.yaml` and the
test-only 2017 flights of `configs/landscapes_navarra_2017.yaml`.

### Origin predictors

The `scaling-origin` experiment adds, for every cell, the survey (one-hot),
the point density and the flight year as predictors, so that one model can
train on several national surveys without confusing their differences with
vegetation. The point density is that of the survey: the median, over the
survey's pool landscapes, of each one's median returns per m², the same for
every landscape of the survey
(`structure_from_embeddings.methods.predictors.origin_features`).
A tested landscape's own LiDAR counts never enter it, because within a
survey they follow the landscape's structure; a survey without pool
landscapes has no density (the tree models take the missing value; with
`mlp` or `net`, which cannot, `scaling-origin` is refused before any fit
until the pool registries of those surveys are loaded). The attribution
test, which always fits trees, uses the same predictors.

## Keeping an old map current (`structure_from_embeddings.experiments.update`, `structure_from_embeddings.experiments.trajectory`)

Landscapes flown twice are paired by cell position: the old flight is a
landscape named `<name><suffix>` (e.g. `n001_2017`) on the same grid. The new
LiDAR is the truth; the old LiDAR structure (cover, height, shrub layer and
layer densities) and the embeddings are the inputs. `sfe data yearly`
reads AlphaEarth and TESSERA for every year of a range into
`yearly_40m.parquet`. Landscapes are split into five folds, whole clusters
of nearby landscapes at a time: landscapes whose boxes lie closer than 5 km
are linked, by single linkage (`--cluster-km`; 0 gives each landscape its own
cluster), so that no tested landscape has a cluster-mate in training. The
clusters are dealt largest first, each to the fold with the fewest
landscapes so far (clusters of one size in a seeded order), so the folds are
as even as the clusters allow (for the Navarra pairs 12, 10, 8, 8 and 8
landscapes); single landscapes are dealt round in the seeded order, as
before. Fewer clusters than folds is refused. The manifest records the clusters
(`parameters.clusters`). Training cells are capped at 6,000 per landscape.

| Strategy | Inputs |
| --- | --- |
| persistence | The old LiDAR, unchanged |
| LiDAR only | A model given the old LiDAR structure alone; the control for the embeddings in the update |
| hybrid | The old LiDAR, except in the cells whose embeddings moved most between the flights, which take the embeddings model; the threshold of the move is the one that minimises the error on the training landscapes of the embeddings model's out-of-fold predictions (four inner folds of whole clusters of the training landscapes, fewer when there are fewer clusters), tried from switching every cell, through every percentile of the move from the 0th to the 100th, to switching none. The move of a cell is, for AlphaEarth and for TESSERA, the length of the change over the mean length of the old and new vectors, averaged over the two sources, so that neither source's scale decides |
| embeddings, year Y | Embeddings of year Y only |
| update, year Y | Old LiDAR + embeddings of the old flight year and of year Y |
| trajectory | Old LiDAR + embeddings of every year between the flights |
| network on the trajectory | Same inputs, a two-layer perceptron (256, 128) |
| network on the flight years | Old LiDAR + embeddings of the two flight years, same perceptron |
| transformer | One token per year plus one for the old LiDAR; two layers, four heads, width 64 |

Map age is the number of years between Y and the new flight. Scores are
given for all cells and separately for stable and changed cells; a cell has
changed when its LiDAR cover moved by more than 0.2 or its height by more
than 3 m between the flights.

## Network heads (`structure_from_embeddings.experiments.spatial`, `structure_from_embeddings.experiments.trajectory`)

The encoders stay frozen; only the heads are trained, on the GPU when there
is one. Both grid networks take the standardised embeddings of a whole
landscape grid plus a mask channel and predict cover, height, shrub layer
(mean squared error on standardised targets) and structure type (cross
entropy) together. The spatial network has three 3 × 3 convolutions with
dilations 1, 2 and 4 (a 15 × 15 cell field, 600 m); the one-cell network has
the same widths (128) with 1 × 1 convolutions. Training: 1,500 steps of 16
random 48 × 48 crops with flips, AdamW, one-cycle learning rate up to 0.002,
dropout 0.1. Each landscape is held out in turn; the networks see every cell
of the others, trees at most 6,000 per landscape (a control with every cell
gave the same tree scores).

## What explains the errors (`structure_from_embeddings.experiments.attribution`)

The common model (Portuguese and Spanish pools with origin predictors, 3,000
cells per pool landscape, none within 500 m of a panel cell) predicts every
panel landscape. Cell errors and
covariates are averaged over 1 km blocks with at least 200 cells:

| Group | Covariates | Source |
| --- | --- | --- |
| vegetation | LiDAR height, cover and share of each structure type | the targets |
| climate | mean temperature, annual precipitation, precipitation seasonality, aridity index | CHELSA v2.1, 1981–2010, about 1 km |
| soil | clay, sand, organic carbon, coarse fragments, 0–5 cm | SoilGrids 2.0, 250 m |
| terrain | elevation, slope, northness, eastness | LiDAR terrain |
| novelty | mean distance to the 10 nearest training cells in standardised embedding space | 20,000 training cells |

Responses are the block's mean absolute height and cover error, the share of
cells with the right type, and the height and cover errors divided by the
block's mean LiDAR height (floor 2 m) or cover (floor 0.1). For each response
a gradient-boosted tree model (200 iterations, 15 leaves, at least 20 blocks
per leaf) is fitted on each group alone, on all groups, and on all groups but
one, scored by R² in five folds of whole clusters of landscapes closer than
5 km (the Canary landscapes form clusters; the manifest records them,
`parameters.clusters`, and `blocks.csv` each block's), without the training blocks of
the same CRS that share or touch a held-out block. Spearman correlations of each
response with each covariate are also reported.

## Fuel types (`structure_from_embeddings.experiments.fuels`, `structure_from_embeddings.lidar.fuelstrata`)

`sfe data fuels` re-reads the point clouds of a built landscape (only the 25
Portuguese landscapes have them on disk) and counts, per 40 m cell, the
returns in the strata 0–0.3, 0.3–0.6, 0.6–2, 2–4
and above 4 m (vegetation, classes 3–5, by height; ground, class 2, kept
apart), the first returns in the same strata and above 4 m, and the highest
vegetation return. Heights are above the same terrain model as the structure
targets. The strata are counted only over a terrain the landscape's ground
returns lie on: when the median height of its ground returns above or below
the terrain exceeds 0.1 m (`MAX_GROUND_OFFSET_M`), or its point clouds hold
no ground return, `sfe data fuels` stops with a data error naming the
landscape (and the median). A terrain below the ground returns lifts grass
into the shrub strata, one above them sinks low vegetation into the lowest
stratum, and the offset grows with slope, so no single shift repairs it; the
landscape is built again with its terrain gridded from its points. The check
is made when the strata are counted: `sfe evaluate fuels` reads a fuel table
as it is, so a table counted before the check (such as those of the five
Point landscapes in the documented data root) is not checked again.

> Pending rerun (R7): computed before B32 and B29 (the fuel strata of Arga, Gerês, Alvão, Montesinho and Barroso counted over the published DGT terrain, 0.18-0.36 m below their ground returns); expected the shares of this section (the 0.86 m of ground returns above the terrain, the grass shares of the three readings) to move.

The table keeps three readings of the strata, because the Portuguese surveys
classify most returns near the ground as ground (only 0.8% of the vegetation
returns lie below 0.3 m, and ground returns reach 0.86 m above the 2 m
terrain model):

| Reading | Strata counted from |
| --- | --- |
| `vegetation` (default) | vegetation returns only, as in the article |
| `all` | vegetation returns plus ground returns in 0–0.3 m |
| `first` | first returns of ground and vegetation, ground in 0–0.3 m |

Over the 25 landscapes (493,138 cells) the `all` and `first` readings call
71–74% of the cells grass, and a third of the closed forest (CHM cover ≥ 0.5,
95th percentile height ≥ 8 m) grass too, because the ground returns outnumber
everything under the crowns. The `vegetation` reading calls 13% of the cells
and 4% of the closed forest grass, and orders the types by the share of all
returns between 0.5 and 2 m as the rules intend (forest without understory
0.8%, with understory 9.5%, medium shrubs 19.5%). Its weakness is type 5: the
lowest stratum is nearly empty, so forest without understory is rare (3% of
the cells, 8% of the closed forest) and some of it is probably called 6 or 7.
The `vegetation` reading is the default; the other two stay in the table.

The Prometheus fuel type of each cell follows the LiDAR rules of
García-Cimarras, Manzanera and Valbuena (2023, *Croatian Journal of Forest
Engineering* 44(1), doi:10.5552/crojfe.2023.1689), written for 20 and 40 m
cells:

| Step | Condition | Fuel type |
| --- | --- | --- |
| 1 | More than 60% of the counted returns below 0.3 m, or none | 1 grass |
| 2 | Canopy cover (first returns above 4 m) below 50%: the most populated stratum below 4 m | 0–0.3 m: 1; 0.3–0.6 m: 2 low shrubs; 0.6–2 m: 3 medium shrubs; 2–4 m: 4 high shrubs |
| 3 | Canopy cover 50% or more: the most populated strata, in order | 0–0.3 m: 5 forest without understory; 0.3–0.6 m: 6 forest with understory; 0.6–4 m: 7 vertical continuity if the highest return is at most 12 m, else 6. A 2–4 m stratum below the canopy defers to the next stratum, where 0.6–2 m gives 7 |

`sfe evaluate fuels` predicts the fuel type in each landscape left out in turn:
a classifier on the embeddings; the six structure types predicted by the
same kind and mapped to the fuel type most common for each in the training
cells; and the most common fuel type of the training cells. Scores are the
share of cells right, the recall of each fuel type with at least 30 cells,
and their mean (balanced accuracy). The same predictions are also scored in
four classes (grass; shrubs, 2–4; forest without a fuel ladder, 5–6; forest
with one, 7) and in three (grass, shrubs, forest), and `confusion.csv`
counts the cells of each landscape by LiDAR and predicted type. Fuel types
with fewer than 20 training cells are left out of training.

## Scores and uncertainty

Continuous targets: RMSE, bias (prediction − LiDAR) and R². Structure type:
share of cells with the exact class, and within one class.

Intervals on the unseen scores are 95% percentile intervals from 500
resamples of the 1 km blocks of the test landscape. Blocks are the resampling
unit because neighbouring cells are not independent. The interval describes
one landscape; the spread between landscapes is reported separately and is
the larger uncertainty.

The unseen test also reports RMSE and bias by LiDAR height class (below 2 m,
2–5, 5–10, 10–20 and above 20 m), because one overall score hides the
under-prediction of tall stands and the over-prediction of low vegetation.

R² is reported but should not be read alone: it depends on how varied the
test landscape is. A uniform landscape can have a small error and a negative
R².

## External baselines (`structure_from_embeddings.data.baselines`, read through `catalog.sentinel2` and `catalog.height_map`)

**Sentinel-2.** For the flight year, scenes below 30% cloud are taken from the
public Earth Search catalogue (every page of the search). Each Sentinel-2
tile keeps the least cloudy scene of each date and 16 dates of its own (all
of them when it has fewer): the nearest to 16 evenly spaced times between its
first and last date, a time whose nearest date is already taken taking the
nearest unused one, so a tile that touches the edge of a landscape does not
take the dates of the tile that covers it. Where two tiles overlap, the scenes of one date are
averaged per pixel, so a datatake counts once. Pixels are kept where the
scene classification says vegetation, bare soil, water or unclassified.
Reflectance is floored at one quantum (1e-4) before the indices, since dark
pixels of the 2025 scenes fall below zero and gave indices of -11.6 to +11.9;
an index outside -1 to 1 is left out and counted in the log. The log line of
each scene names its processing baseline and whether the catalogue had already
removed the offset: `sfe data baselines` writes no other record of its
scenes. Ten bands and three indices
(NDVI, NDMI, NBR) are summarised per pixel as the 10th, 50th and 90th
percentile over the year, then averaged per cell: 39 predictors. This is a
deliberately plain summary; a tuned time-series model could do better.

**Public canopy-height map.** The ETH global canopy height for 2020 (Lang et
al. 2023, 10 m), as the mean and maximum of the 16 pixels of each cell. It is
scored two ways: read directly against LiDAR height, as a user would read it,
and as a predictor in the same tests as the embeddings. The map is for 2020
and the LiDAR for 2024 or 2025, so growth, harvest and fire in between count
against the map.

## Maps for places without LiDAR (`structure_from_embeddings.maps.predict`, `structure_from_embeddings.maps.model_file`)

`sfe map predict` trains one model per output on the built landscapes (or
loads one written by `sfe map train`),
reads the embeddings of any WGS84 box for a given year, and writes a GeoTIFF
with four bands (cover, height, shrub-layer density, structure type). Cells
without embedding coverage are NoData. The JSON sidecar records the model,
the training landscapes, the meaning of each structure type and a warning
that the map is not validated at the target location.

## The retained model in the program (`structure_from_embeddings.data.context`, `structure_from_embeddings.methods.families.temporal_net`)

`sfe map train --model temporal --inputs study` trains the model the study
retained ([RESULTS.md](RESULTS.md)) as a model folder, and its maps read the
same inputs. The inputs of a cell, built the same way for a training
landscape and for a tile of a map:

- the embeddings of the year (AlphaEarth and TESSERA, 192 values);
- the mean of the embeddings of the 8 neighbouring cells, over those with
  values; at the edge of a tile the ring across the edge is read, so a map in
  one tile and in four give the same values;
- the forest type, one of six, from the forest layer and its mapping table
  (the layer of the hazard part of the test, `--forest`);
- the fire history before the year from burned-area layers (`--burned`):
  years since the last fire (60 when none), number of fires and the largest
  share burned in the last 10 and 20 years, a cell burned in a year when at
  least half of it burned;
- elevation, slope, northness and eastness;
- the embeddings of the year and of the 8 years before it, back to 2017,
  each with a flag that says whether it has every value.

The network is the study's: a linear embedding of each year to 128 units
plus a learned embedding of its offset to the year, a two-layer transformer
encoder (4 heads, 256 feed-forward units) over the usable years, a masked
mean, and a trunk of 1024, 1024 and 512 units on the history and the other
inputs. Training as in the study: AdamW, OneCycle to 2e-3, 30 epochs,
Huber losses, closed and low cells weighted 8.

Where the program differs from the study, and why:

- **Terrain.** The study read the 2 m LiDAR terrain model of each landscape;
  a map has no LiDAR. The training cells and the mapped cells read one DEM,
  the Copernicus DEM GLO-30 by default (`--dem` gives another). The
  Copernicus DEM is a surface model from radar, which in a forest smooths
  the slope.
- **Outputs.** The study's network gave cover, height and a closed-and-low
  score; here it gives cover, height and the shrub layer, each divided by
  its spread, and the structure types of the typology, whose cross-entropy
  takes the weight of the study's closed-and-low score (0.2).
- **Training cells.** The study trained on every cell of 180 landscapes; a
  model folder caps the cells per landscape (`--max-train-cells`, 6000 by
  default) and shrinks the batch when an epoch would have fewer than 16
  steps.
- **Other places.** The burned areas are any polygon layer with a year
  field, or the folder of the ICNF layers of Portugal; the forest types are
  those of any layer through its mapping table.

The yearly embeddings of a training landscape are read once and kept in its
folder (`embeddings_10m_<year>.npz`; a year the sources lack is noted in
`missing_<year>.txt`); those of a map go through the embedding cache, one
read per year. A map of the retained model therefore reads up to nine years
of embeddings. The context blocks also go with the other families, without
the yearly block: `--inputs ctx,type,fire,terrain`.
