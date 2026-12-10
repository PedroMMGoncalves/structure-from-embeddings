# Results

Twenty-five landscapes in mainland Portugal (494,528 cells of 40 m), four
test-only landscapes in Castilla y León, Spain, and eight test-only landscapes
on La Palma and La Gomera, Canary Islands. Every score is agreement with
airborne LiDAR; there is no field validation. Read
[SCIENTIFIC_LIMITS.md](SCIENTIFIC_LIMITS.md) with these numbers and
[METHOD.md](METHOD.md) for the definitions.

## Summary

This document is the record of the experiments in the order they were run.
The model retained at the end is described and tested under
[Hazard heads: the closed and low stands (group 4)](#hazard-heads-the-closed-and-low-stands-group-4):
a network with context and a temporal head over the yearly embeddings up to
the survey year, trained on the panel, 485 random landscapes and 180 targeted
landscapes of mainland Portugal.

| Retained model, forest cells of landscapes not used in training | Group 4 found | Group 4 precision | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- |
| Confirmation: 100 held-out landscapes, 2 seeds | 0.630 (0.560–0.682) | 0.484 (0.440–0.528) | 0.908 (0.899–0.917) | 2.13 (1.98–2.28) |
| Panel: 25 landscapes, 5 folds, seed 0 | 0.616 (0.492–0.692) | 0.497 (0.386–0.566) | 0.924 (0.909–0.939) | 2.26 (1.96–2.56) |
| Panel, Sentinel-2 analogue (Sentinel-2 summary, ETH 2020 height, context) | 0.218 (0.144–0.281) | 0.260 (0.179–0.393) | 0.871 (0.848–0.894) | 3.43 (3.10–3.76) |

The sections before that one report the earlier experiments, most with the
gradient-boosted tree model on the embeddings of one year and the first
panel of 25 landscapes. A note "Pending rerun" under a heading names a
correction made after the values of that section were computed (the
corrections are listed in the [changelog](../CHANGELOG.md)); those values
have not been computed again and are kept as the record of that experiment.
The rows of the retained model were computed after the corrections.

## The first experiments

Produced on 13 and 14 November 2026 with the commands below. They are written
in the command names of 0.3.0; the runs used the flat names of the
development snapshot, with the same options ([CLI.md](CLI.md#old-command-names)).

```bash
sfe data build
sfe data baselines
sfe evaluate structure --experiments within,unseen,sources,baselines,landcover --output outputs/full25
sfe evaluate structure --experiments curve,layers --output outputs/full25_extra
sfe data build --registry configs/landscapes_spain.yaml
sfe data build --registry configs/landscapes_canarias.yaml
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_spain.yaml \
    --experiments transfer --output outputs/v2_spain
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_canarias.yaml \
    --experiments transfer --output outputs/v2_canarias
sfe data features --registry configs/landscapes.yaml --registry configs/landscapes_canarias.yaml \
    --registry configs/landscapes_spain.yaml
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_canarias.yaml \
    --registry configs/landscapes_spain.yaml --experiments features,reliability --models trees \
    --output outputs/v2_features
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_canarias.yaml \
    --registry configs/landscapes_spain.yaml --experiments classes --models trees --output outputs/v2_classes
```

The later sections were produced between 14 and 17 November with the
commands under "Reproduce" in each section, transcribed from the run scripts
kept on the development machine, outside the repository. Where no script was
kept, the section says so and gives, marked as reconstructed, the command
that runs the same experiment with the current options. The output folders
are those of the development machine; `--jobs` changes no number. Some runs
used registries that are not committed: copies of the Canary registry with
`test_only` switched off for the training landscapes ("Transfer to the
Canary Islands, and its repair") and the 17-landscape registry of "Burned
landscapes in the training set" (in the history only, at commit `615e06b`).
Committing them is an open follow-up.

The registries behind each section are listed in
[DATA.md](DATA.md#registries).

"Unseen" means the landscape was held out of training entirely and the model
was trained on the other twenty-four. "Error" is the root-mean-square error.
Unless stated, the model is the gradient-boosted tree model and the values
are means over the twenty-five landscapes. The test-only landscapes of Spain
and the Canary Islands never train; they are scored by the transfer,
features, reliability, classes and calibration experiments, with models
trained on Portugal, and by the scaling experiments, as part of the panel.

## How to read the numbers

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the six structure types (their mean heights and covers) to move, because every Portuguese height target moves.

> Pending rerun (R7): computed before B30 (ground returns binned by their height, so ground above the terrain model counted as 0.5-2 m vegetation); expected the structure types to move: the layer shares they are made from lose the ground above 0.5 m (most in Arga, Gerês, Alvão and Montesinho).

Every number compares what the model predicts from the satellite embeddings
alone with what the LiDAR measured in the same 40 m cell.

| Term | Meaning | Example |
| --- | --- | --- |
| Cell | A 40 × 40 m square; the unit of every map and score | A landscape of 5 × 5 km has about 15,000 cells |
| Cover | Share of the cell under vegetation above 2 m, 0 to 1 | 0.30 = 30% of the cell covered |
| Height | Canopy height, m | |
| Shrub layer | Density of vegetation returns between 0.5 and 2 m, under any canopy (ground returns count in the lowest layer) | |
| Structure type | One of six classes made from the LiDAR (k-means on height, cover and the layers): about 1 m and 3% cover (bare or grass); 3.5 m and 11% (dense shrub); 8 m and 28% (open woodland); 8 m and 59% (closed with understorey); 14 m and 69% (closed forest); 22 m and 81% (tall closed forest) | |
| Cover group | Three coarser classes: open (cover below 10%), sparse (10–40%), closed (above 40%). In the class and scaling tests (the headline, the Canary, reliability and Portugal–Spain scores) a cell counts in the cover group of its structure type, the group of the type's mean cover, for the LiDAR and the guess alike: a perfect type classifier scores 100%. In the update and spatial tests it is the group of the cell's own cover | |
| Cover error, height error | Typical gap between predicted and LiDAR value (root-mean-square); lower is better | Height error 2.8 m: a 12 m stand predicted at about 9 or 15 m |
| Type exact, cover groups | Share of cells in the same class as the LiDAR; higher is better. Six types guessed at random would be right 17–25% of the time | 72% = 72 of 100 cells |
| R² | Share of the variation between cells that the model reproduces; 1 is perfect, 0 is no better than the mean | Shrub R² 0.32: about a third |
| Unseen / test only | The landscape was not in training. Unseen: Portuguese landscapes left out one at a time. Test only: Spain and the Canary Islands, never trained on | |
| Changed cells | Navarra cells whose cover moved by more than 0.2 or height by more than 3 m between the 2017 and 2024 flights | |
| Lag (map age) | Years between the embeddings used and the year the map should show | Lag 3: a 2024 map made with 2021 embeddings |
| Type probability, calibration | How sure the model says it is of the type; calibrated when cells given 0.8 are right about 80% of the time | |
| 90% band | Predicted value ± half-width; should contain the LiDAR value in 90% of cells | Height 15 ± 6 m |

## Headline

> Pending rerun (R6): computed before B28 (the Sentinel-2 date budget shared between tiles, a datatake in two tiles counted twice, dates thinned by list position); expected the Sentinel-2 column slightly stronger, so the gap in favour of the embeddings slightly smaller.

> Pending rerun (R2): computed before B23 (the "+ 7 Canary" leave-one-out trained on cells within 500 m of the held-out landscape); expected the repaired Canary errors up and type exact down, by under 1 point in these means.

> Pending rerun (R2): computed before B24 (the "+ 7 Canary" types were defined with the tested Canary landscape, by another typology than "Portugal only"); the 69% and 53–58% exact will be scored against the typology of the 25 Portuguese landscapes; size and sign unknown.

In a test landscape, not used in training:

| Output per 40 m cell | Land cover + terrain | Sentinel-2 | Embeddings |
| --- | --- | --- | --- |
| Canopy cover error (0–1) | 0.24 | 0.15 | 0.11 |
| Canopy height error (m) | 5.1 | 4.2 | 3.2 |
| Structure type exactly right (six classes) | 46% | 54% | 68% |

Trained on Portugal only and tested in Spain, on another country's survey:
cover error 0.11, height error 3.7 m, structure type 68% exact.

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected every Portuguese height to move: taller targets in the 20 Area landscapes (median per cell +1.0 m in Leiria to +6.6 m in Quiaios), slightly lower in the 5 Point landscapes; the 3.2 m height error in a direction not known, the structure types and the transfers with them.

> Pending rerun (R7): computed before B30 (ground returns binned by their height, so ground above the terrain model counted as 0.5-2 m vegetation); expected the structure-type scores to move, in a direction not known; cover and height barely.

Trained on Portugal only and tested in the Canary Islands: a failure in the
forests (cover error 0.22, height error 6.0 m, 41% exact), repaired by adding
the other seven Canary landscapes to training (0.11, 3.6 m, 69%) and partly
repaired by the other island alone (53–58% exact).

With the cover groups of the structure types instead of the six types (the
cover group of the cell's structure type, so that a perfect type classifier
scores 100%), 78% of cells are right in an unseen landscape, and 91% of the
half the classifier is most confident about.

## Embeddings against the alternatives

> Pending rerun (R6): computed before B28 (the Sentinel-2 date budget shared between tiles, a datatake in two tiles counted twice, dates thinned by list position); expected the Sentinel-2 rows slightly stronger and the gap in favour of the embeddings slightly smaller; the landscape counts may move (Barroso, and Caramulo, a height exception, where Sentinel-2 gets stronger).

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the cover, height and type rows of every predictor set and the counts of landscapes where the embeddings are better to move, in a direction not known.

| Test | Predictors | Cover error | Height error (m) | Type exact | Type within one class |
| --- | --- | --- | --- | --- | --- |
| Inside a landscape | Land cover (COS 2025) | 0.20 | 4.0 | 51% | 73% |
| Inside a landscape | Land cover + terrain | 0.19 | 4.1 | 55% | 74% |
| Inside a landscape | Public height map 2020 | 0.18 | 3.6 | 52% | 75% |
| Inside a landscape | Sentinel-2 yearly summary | 0.11 | 3.2 | 67% | 85% |
| Inside a landscape | Embeddings | 0.08 | 2.5 | 74% | 88% |
| Unseen landscape | Land cover | 0.25 | 5.3 | 40% | 61% |
| Unseen landscape | Land cover + terrain | 0.24 | 5.1 | 46% | 66% |
| Unseen landscape | Public height map 2020 | 0.20 | 3.9 | 44% | 73% |
| Unseen landscape | Sentinel-2 yearly summary | 0.15 | 4.2 | 54% | 78% |
| Unseen landscape | Embeddings | 0.11 | 3.2 | 68% | 86% |
| Unseen landscape | Embeddings + Sentinel-2 | 0.11 | 3.2 | 68% | 86% |
| Unseen landscape | Embeddings + land cover + terrain | 0.11 | 3.2 | 69% | 86% |

How consistent the advantage is, landscape by landscape:

| Embeddings better than… | Test | Cover | Height | Structure type |
| --- | --- | --- | --- | --- |
| Land cover + terrain | Inside | 25 of 25 | 25 of 25 | 25 of 25 |
| Land cover + terrain | Unseen | 25 of 25 | 25 of 25 | 25 of 25 |
| Sentinel-2 | Inside | 25 of 25 | 25 of 25 | 23 of 25 |
| Sentinel-2 | Unseen | 25 of 25 | 22 of 25 | 25 of 25 |

The exceptions against Sentinel-2 are Leiria and Mértola (type, inside) and
Caramulo, Montemor and Odemira (height, unseen).

Adding Sentinel-2 or land cover to the embeddings changes nothing, so the
embeddings already hold that information.

The Sentinel-2 baseline is a plain yearly summary (percentiles of ten bands
and three indices). It is not the best that could be built from Sentinel-2.

### The public height map read directly

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the +5.3 m by which the ETH map is higher than LiDAR to shrink: the target becomes taller in 20 landscapes.

Read as published, with no model, the ETH 2020 map differs from LiDAR canopy
height by 7.1 m on average (3.3 to 10.0 m by landscape) and is higher than
LiDAR in all twenty-five landscapes, by 5.3 m on average. The map is for 2020
and the LiDAR for 2024 or 2025, and the two measure height differently, so
part of this is not map error. It does mean the map cannot be used as it
stands for the low and open vegetation that dominates these landscapes.

## Transfer to Spain

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the height biases of the transfer to go up (the training targets become taller), and the contrast between Portugal's published models and Spain's gridded points to no longer hold.

> Pending rerun (R7): computed before B31 (heights measured against the 2 m terrain pixel that holds each return, and the surface as the highest absolute first return, both about tan(slope) m too high on slopes); expected the Spanish targets to move slightly (moderate slopes).

> Pending rerun (R7): computed before #84 (pixels without a first return read as bare ground in the canopy height); expected the Spanish height targets to rise where the survey is sparse (19.8% of the pixels of a Castilla y León landscape had no first return), the Portuguese ones by 0.003 to 0.015 m.

One model trained on the twenty-five Portuguese landscapes, tested on four
landscapes in Castilla y León that trained nothing. Brackets are 95% intervals
from resampling 1 km blocks. Terrain and surface gridded from the points, with
the terrain taken as the mean ground return per 2 m pixel and gaps filled by
linear interpolation.

| Landscape (flight year) | Cover error | Height error (m) | Height bias (m) | Type exact | Type within one class |
| --- | --- | --- | --- | --- | --- |
| Sierra de Francia (2019) | 0.13 [0.12, 0.14] | 3.1 [2.9, 3.3] | −1.2 | 64% | 90% |
| Sierra de Gredos (2020) | 0.10 [0.09, 0.11] | 3.9 [3.2, 4.8] | +0.6 | 66% | 93% |
| Pinar de Valsaín (2018) | 0.09 [0.09, 0.10] | 3.9 [3.5, 4.3] | −1.8 | 76% | 98% |
| Pinares de Urbión (2021) | 0.10 [0.09, 0.11] | 3.7 [3.5, 4.0] | +0.1 | 65% | 92% |
| Mean | 0.11 | 3.7 | −0.6 | 68% | 93% |

The Spanish landscapes differ from the training data in country, survey
(second Spanish national coverage, about 9 returns/m²), flight year (2018 to
2021 against 2024 and 2025) and in how canopy height is derived: the terrain
and surface are gridded from the points here, where Portugal uses the
survey's published models. The scores are nonetheless in the same range as
for unseen Portuguese landscapes. The earlier terrain (lowest ground return,
nearest-pixel gap filling) gave nearly the same scores (height error 3.8 m,
type 69%; `outputs/spain`, with the gridding that commit `1dceda3`
replaced): these slopes are moderate.

Two cautions. The linear model does clearly worse on structure type in Spain,
mostly in Valsaín, a tall and uniform pine forest. And these are Mediterranean
and sub-Mediterranean mountain forests, close in kind to the Portuguese ones;
the result says nothing about laurel forest.

## Transfer to the Canary Islands, and its repair

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the height biases of the transfers to go up (the Portuguese training targets become taller).

> Pending rerun (R7): computed before B31 (heights measured against the 2 m terrain pixel that holds each return, and the surface as the highest absolute first return, both about tan(slope) m too high on slopes); expected the shrub, height and type targets of the steep Canary landscapes to be less inflated; the sign of the change in skill is not known, because training and test share the bias.

> Pending rerun (R2): computed before B23 (the "+ 7 Canary" leave-one-out trained on cells within 500 m of the held-out landscape: Los Tilos and Barlovento share 468 cells, the grids of Garajonay and the north slopes are 400 m apart); expected the "+ 7 Canary" errors up and type exact down, by up to about 3 points (Los Tilos) and 5 (Barlovento), under 1 point in the other rows and the mean; the Portugal-only columns do not move.

> Pending rerun (R2): computed before B24 (the "+ 7 Canary" types were fitted on all 33 landscapes, the tested one included, while "Portugal only" used the 25 Portuguese ones, so the repair mixes more training data with redefined classes; the sentence "The Portuguese scores do not change" compares two typologies); the type columns of "+ 7 Canary" will be scored with `--type-reference` set to the 25 Portuguese landscapes; cover and height do not move; size and sign unknown.

Eight landscapes on La Palma and La Gomera (third Spanish coverage, flown
2023): laurel forest, tree heath, Canary pine, farmland and dry scrub, the
closest available analogue of Madeira. Tree model; the Ridge model gives the
same picture. "+ 7 Canary": the other seven Canary landscapes in training,
each landscape held out in turn.

| Landscape | Cover error, Portugal only | Cover error, + 7 Canary | Height error (m), Portugal only | Height error (m), + 7 Canary | Type exact, Portugal only | Type exact, + 7 Canary |
| --- | --- | --- | --- | --- | --- | --- |
| La Palma – Los Tilos | 0.21 | 0.09 | 9.8 | 5.5 | 40% | 66% |
| La Palma – Cumbre Nueva | 0.16 | 0.10 | 8.1 | 5.4 | 45% | 56% |
| La Palma – Barlovento | 0.19 | 0.11 | 3.5 | 2.9 | 41% | 75% |
| La Palma – Mazo | 0.22 | 0.13 | 2.8 | 2.3 | 37% | 70% |
| La Gomera – Garajonay | 0.39 | 0.12 | 11.4 | 3.7 | 17% | 66% |
| La Gomera – north slopes | 0.32 | 0.18 | 6.5 | 4.0 | 27% | 65% |
| La Gomera – Valle Gran Rey | 0.13 | 0.06 | 3.2 | 3.0 | 71% | 76% |
| La Gomera – east | 0.13 | 0.07 | 2.5 | 2.1 | 49% | 73% |
| Mean | 0.22 | 0.11 | 6.0 | 3.6 | 41% | 69% |

Trained on Portugal alone, the model fails in the forests: it sees them as
lower and more open than they are (mean cover bias −0.09, height bias
−3.6 m; −10 m in Garajonay). In the drier, more open landscapes added later
(Valle Gran Rey, east La Gomera, Mazo, Barlovento) the height error is in the
Portuguese range already. With the other seven Canary landscapes in training
the errors fall to the Portuguese range and the biases nearly vanish (cover
−0.02, height −0.3 m). The Portuguese scores do not change (type 69%, height
error 3.2 m).

### Between islands

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the height biases of the transfers to go up (the Portuguese training targets become taller).

> Pending rerun (R2): computed before B24 (types defined by the training island as well as Portugal); the type exact will be scored against the typology of the 25 Portuguese landscapes; cover and height do not move; size and sign unknown.

The closer analogue of a new island: train on Portugal and one island, test
on the other.

| Test | Training | Cover error | Height error (m) | Height bias (m) | Type exact |
| --- | --- | --- | --- | --- | --- |
| La Palma (4) | Portugal + 4 La Gomera | 0.13 | 5.3 | +1.3 | 53% |
| La Gomera (4) | Portugal + 4 La Palma | 0.16 | 4.1 | −2.3 | 58% |

Another island recovers part of the gap (41% to 53–58% of types right), not
all of it: same-island landscapes are worth more than another island's.

Reproduce. "Portugal only" is `outputs/v2_canarias` (above). The other runs
read copies of `configs/landscapes_canarias.yaml` that are not committed:
`outputs/canarias_trained/v2_all_train.yaml` with every `test_only: true`
switched to `false`, and `outputs/islands/v2_train_<island>.yaml` with
`test_only: false` for the four landscapes whose name starts with the
training island and `true` for the other four:

```bash
sfe evaluate structure --registry configs/landscapes.yaml \
    --registry outputs/canarias_trained/v2_all_train.yaml \
    --experiments unseen --models ridge,trees --jobs 4 --output outputs/v2_canarias_trained
for train in gomera palma; do
  sfe evaluate structure --registry configs/landscapes.yaml --registry outputs/islands/v2_train_$train.yaml \
      --experiments transfer --models ridge,trees --jobs 4 --output outputs/islands/v2_train_$train
done
```

### More Canary landscapes, drawn at random

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the height biases of the transfers to go up (the Portuguese training targets become taller).

> Pending rerun (R7): computed before B31 (heights measured against the 2 m terrain pixel that holds each return, and the surface as the highest absolute first return, both about tan(slope) m too high on slopes); expected the La Palma caution to change: it understates what remains of the slope inflation.

> Pending rerun (R4): computed before B25 (the origin density of each test landscape was its own median returns per m²); the row "Portugal + Canary pools, with origin predictors" and the comparison with the Canary-only model; expected lower or equal, size unknown.

Both islands are covered whole by the 2023 survey, so the sampler draws
random training boxes from them as from the mainland
(`configs/landscapes_pool_palma.yaml`, `configs/landscapes_pool_gomera.yaml`):
23 on La Palma and 5 on La Gomera. The boxes are half the mainland size
(about 2.5 × 2.5 km) and kept 2 km from the eight test landscapes instead of
5 km, because full-size boxes found only 8 and 1 places with 95% land; that
draw was replaced before anything was built. The eight hand-picked Canary
landscapes test and never train. Tree model, three random draws per step.

| Training | Landscapes | Cover R² | Height R² | Type exact | Cover group of the type exact |
| --- | --- | --- | --- | --- | --- |
| Portugal pool only | 200 | −0.52 | −0.37 | 42% | 67% |
| Canary pools only | 6 | 0.66 | 0.41 | 61% | 84% |
| Canary pools only | 12 | 0.72 | 0.48 | 66% | 85% |
| Canary pools only | 28 | 0.78 | 0.55 | 69% | 86% |
| Portugal + Canary pools, with origin predictors | 228 | 0.68 | 0.53 | 68% | 85% |

Between islands, with more data from the other island:

| Test | Training | Cover error | Height error (m) | Type exact | Cover group of the type exact |
| --- | --- | --- | --- | --- | --- |
| La Gomera (4) | Portugal + 4 hand-picked La Palma (above) | 0.16 | 4.1 | 58% | — |
| La Gomera (4) | 23 random La Palma boxes only | 0.11 | 3.9 | 62% | 81% |
| La Gomera (4) | 23 La Palma + 5 La Gomera boxes | 0.08 | 3.4 | 71% | 84% |

- Six random local boxes (about 35 km² of LiDAR) already beat 200 Portuguese
  landscapes by 19 points of structure type. The gain slows after 12–25.
- Portuguese landscapes add nothing once local ones are in training: with the
  origin predictors the common model is a little worse than the Canary-only
  one (68% against 69%, cover R² 0.68 against 0.78).
- A new island with LiDAR from another island only: 62% of types and 81% of
  the cover groups of the cells' structure types right on La Gomera from La
  Palma boxes alone (a perfect type classifier scores 100% on both). Five
  local boxes bring it to 71%. This is the best guide for Madeira.
- Caution: the random boxes are 2 km from the test landscapes, and La Gomera's
  five boxes share its small area with the four test landscapes, so these
  scores may be optimistic by spatial closeness; the between-island row is
  free of that.

Reproduce: runs A (the Portugal pool row), K (Canary pools only, and 23 La
Palma + 5 La Gomera boxes), L (23 random La Palma boxes only) and M
(Portugal + Canary pools, with origin predictors) of the scaling runs listed
under "Random landscapes: the scaling test".

Cautions:

- **Height on La Palma is partly suspect.** The slopes are extreme (median
  34–37°, a tenth steeper than 60°). The terrain is now the mean ground return
  with linear gap filling, which removed most of the inflation on the slopes,
  but sparse ground returns under dense canopy remain; LiDAR heights reach
  47 m in laurel forest.
- **Madeira is another island again.** The between-island result is the best
  available guide: expect 55–62% of structure types right with Canary
  landscapes in training (more with more of them, see above), about 70% with
  a few local LiDAR boxes, and do not show a Portugal-only map.

## Extra predictors

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected every score of this section to move, in a direction not known.

Three additions to the cell-mean embedding, tree model, 25 Portuguese
landscapes (within: buffered blocks; unseen: leave one landscape out) and the
twelve Spanish and Canary test-only landscapes (transfer, Portugal only):

| Predictors | Within: height error (m) | Unseen: cover error | Unseen: height error (m) | Unseen: type exact | Transfer: height error (m) | Transfer: type exact |
| --- | --- | --- | --- | --- | --- | --- |
| Embeddings (cell mean) | 2.48 | 0.114 | 3.21 | 68.0% | 5.21 | 49.7% |
| + neighbouring cells | 2.50 | 0.114 | 3.21 | 67.9% | 5.45 | 48.6% |
| + within-cell spread | 2.45 | 0.114 | 3.18 | 68.1% | 5.21 | 49.7% |
| Multi-year mean (flight year ± 1) | 2.44 | 0.112 | 3.24 | 67.1% | 4.99 | 51.9% |
| Multi-year + neighbours + spread | 2.43 | 0.112 | 3.14 | 68.3% | 5.31 | 49.8% |

None changes the picture: at most 2% on unseen landscapes. The multi-year
mean helps most where training data are furthest away (transfer), which fits
the idea that it damps year-specific noise. The cell mean of one year is kept
as the default.

## Reliability: model disagreement and classifier confidence

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the disagreement, error, capture and type-probability numbers to move, in a direction not known.

Five tree models, each trained on a bootstrap sample of the training
landscapes; the spread of their predictions is a cell's disagreement.

| Region | Target | Rank correlation of spread and error | Largest 20% of errors in the most disputed 20% | Error, most / least disputed 20% |
| --- | --- | --- | --- | --- |
| Portugal (unseen) | cover | 0.27 | 34% | 2.0× |
| Portugal (unseen) | height | 0.24 | 33% | 2.0× |
| Spain (test-only) | cover | 0.23 | 31% | 1.6× |
| Spain (test-only) | height | 0.12 | 26% | 1.4× |
| Canary Islands (test-only) | cover | 0.30 | 34% | 2.2× |
| Canary Islands (test-only) | height | 0.25 | 32% | 1.6× |

Disagreement flags errors, but weakly (20% would be chance). The structure
classifier's own probability works better as a mask: on unseen Portuguese
landscapes the most confident half of the cells is 91% right with three cover
groups (the cover group of the cell's structure type: the type's mean cover
below 10%, 10–40% or above 40%, so a perfect type classifier scores 100%;
78% over all cells) and 81% with the six types (68% over all cells). On
average 53% of a landscape can be mapped at 90% accuracy with three groups;
83% in the Spanish test landscapes, 49% in the Canary ones.

## Which embedding

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected every score of this section to move, in a direction not known.

| Test | Source | Cover error | Height error (m) | Type exact |
| --- | --- | --- | --- | --- |
| Inside a landscape | AlphaEarth | 0.10 | 2.7 | 69% |
| Inside a landscape | TESSERA | 0.09 | 2.7 | 72% |
| Inside a landscape | Both | 0.08 | 2.5 | 74% |
| Unseen landscape | AlphaEarth | 0.12 | 3.4 | 65% |
| Unseen landscape | TESSERA | 0.13 | 3.4 | 64% |
| Unseen landscape | Both | 0.11 | 3.2 | 68% |

TESSERA is slightly better inside a landscape, AlphaEarth transfers slightly
better on cover, and using both is best. This is a comparison of two
products, not of sensors: AlphaEarth's inputs include spaceborne LiDAR.

## Linear model or trees

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected every score of this section to move, in a direction not known.

| Unseen landscape | Cover error | Height error (m) | Type exact |
| --- | --- | --- | --- |
| Ridge (linear) | 0.13 | 3.2 | 63% |
| Gradient-boosted trees | 0.11 | 3.2 | 68% |

In Portugal a linear model on frozen embeddings is within a few points of the
tree model, so most of the signal can be read linearly. In the Spanish
transfer the gap on structure type is larger (see above).

## More training landscapes

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the learning curve to move, in a direction not known.

Error in an unseen landscape against the number of training landscapes,
means over all test landscapes; the linear model is fitted on up to six
random training sets per step, the tree model on two, at 1, 2, 4, 8 and 24
training landscapes (`outputs/full25_extra`):

| Training landscapes | Cover error, linear | Cover error, trees | Height error (m), trees | Type exact, trees |
| --- | --- | --- | --- | --- |
| 1 | 0.20 | 0.18 | 4.2 | 47% |
| 2 | 0.17 | 0.16 | 4.0 | 52% |
| 4 | 0.16 | 0.15 | 3.8 | 57% |
| 8 | 0.14 | 0.13 | 3.5 | 62% |
| 24 | 0.13 | 0.11 | 3.2 | 67% |

![Learning curve](figures/curve.png)

Going from one training landscape to eight removes most of the error. From
eight to twenty-four the tree model still improves, slowly: cover error from
0.13 to 0.11 and structure type from 62% to 67%.

The figure is drawn by the run; `sfe figures curve --run outputs/full25_extra
--output docs/figures/curve.png` redraws it.

### Random landscapes: the scaling test

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the scores on the 25 panel landscapes to move; the random pools keep the published models until F29, so without it their training targets and the rebuilt test targets follow two definitions.

The learning curve above draws training sets from the same 25 hand-picked
landscapes it tests on. The scaling test separates the two: 200 landscapes
drawn at random over mainland Portugal (`configs/landscapes_pool.yaml`, rules
in [METHOD.md](METHOD.md)) train; the 25 Portuguese, 4 Spanish and 8 Canary
landscapes test and never train. Tree model, three random draws per step (one
at 200).

| Random training landscapes | Portugal: cover error | Portugal: height error (m) | Portugal: type exact | Spain: type exact | Spain: height error (m) | Canary: type exact |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 0.137 | 3.61 | 61% | 56% | 5.2 | 39% |
| 12 | 0.129 | 3.47 | 62% | 58% | 5.0 | 42% |
| 25 | 0.120 | 3.28 | 65% | 61% | 5.1 | 42% |
| 50 | 0.115 | 3.24 | 66% | 62% | 4.8 | 39% |
| 100 | 0.111 | 3.14 | 67% | 63% | 4.5 | 40% |
| 200 | 0.110 | 3.08 | 68% | 66% | 4.6 | 42% |
| Hand-picked (24 or 25) | 0.114 | 3.21 | 68% | 68% | 3.7 | — |

![Scaling](figures/scaling.png)

- In Portugal each doubling gains about one point of structure type and
  0.08 m of height error. There is no plateau at 200.
- 200 random landscapes only match 24 hand-picked ones in Portugal, and in
  Spain they remain worse for height (4.6 against 3.7 m). The hand-picked
  landscapes are mostly wild mountain land, like the test landscapes; a random
  landscape needs only half of its area in wild cover. That this explains the
  gap is our reading, not tested.
- The Canary Islands gain nothing from more Portuguese landscapes (39–42% at
  every size); seven Canary landscapes reach 69%, and so do 28 random Canary
  boxes alone (see "More Canary landscapes, drawn at random").

Reproduce. The table is run A below. Every scaling run is scored on the
same panel and differs only in its pools, transcribed from the scaling
script of the development machine (`outputs/iberia_scaling.sh`, with
`--jobs 2`; run H with `--jobs 1`, for memory):

```bash
PANEL="--registry configs/landscapes.yaml --registry configs/landscapes_spain.yaml --registry configs/landscapes_canarias.yaml"
sfe evaluate structure $PANEL <pools> <names> --experiments <experiment> --models trees --jobs 2 \
    --output outputs/iberia_scaling_<run>
```

| Run | `<pools>` (each a `--registry`) | Panel adds | `<experiment>` | Section |
| --- | --- | --- | --- | --- |
| A | `configs/landscapes_pool.yaml` | | `scaling` | this one; "One model for Portugal and Spain"; "More Canary landscapes, drawn at random" |
| B | `landscapes_pool.yaml` and the four Spanish pools | | `scaling` | "One model for Portugal and Spain" |
| C | the four Spanish pools: `landscapes_pool_cyl.yaml`, `_navarra.yaml`, `_catalunya.yaml`, `_euskadi.yaml` | | `scaling` | the same |
| O | `landscapes_pool.yaml` and the four Spanish pools | | `scaling-origin` | the same |
| H | the four Spanish pools | `configs/landscapes_pt_points.yaml` | `scaling` | the same ("Part of the gap is processing") |
| P | `landscapes_pool.yaml` | `configs/landscapes_pt_points.yaml` | `scaling` | the same |
| K | `landscapes_pool_palma.yaml`, `landscapes_pool_gomera.yaml` | | `scaling` | "More Canary landscapes, drawn at random" |
| L | `landscapes_pool_palma.yaml` | | `scaling` | the same |
| M | `landscapes_pool.yaml`, `landscapes_pool_palma.yaml`, `landscapes_pool_gomera.yaml` | | `scaling-origin` | the same |

`<names>` are the landscapes of these registries whose table is built (the
script listed them from the data root, so an unbuilt pool box is left out);
with every landscape built, give none. The pools are those of seed 2027;
the later draws ([DATA.md](DATA.md#registries)) are in none of these runs.

`scaling.png` was drawn by a script outside the package; `sfe figures
scaling` redraws it from run A, with the hand-picked runs as references:

```bash
sfe figures scaling --run outputs/iberia_scaling_A --region Portugal=configs/landscapes.yaml \
    --region "Castilla y León=configs/landscapes_spain.yaml" --region "Canary Islands=configs/landscapes_canarias.yaml" \
    --reference Portugal=outputs/full25 --reference "Castilla y León=outputs/v2_spain" \
    --reference "Canary Islands=outputs/v2_canarias_trained" --output docs/figures/scaling.png
```

### One model for Portugal and Spain

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the paragraph "Part of the gap is processing" to become moot: the Portuguese test landscapes are then built by the rule of their copies gridded from the points.

> Pending rerun (R4): computed before B25 (the origin density of each test landscape was its own median returns per m², which within a survey follows its structure); the origin row (68%, 3.09 m; 74%, 3.92 m; 42%) and the claim that the origin predictors remove the cost of pooling; expected lower (probably optimistic today), size unknown.

The same panel, now with random Spanish pools as well (Castilla y León,
Navarra, Catalunya and Euskadi, 237 landscapes with tables). Largest training
set of each run (`outputs/iberia_scaling_*`):

| Training pools | Portugal: type exact | Portugal: height error (m) | Spain: type exact | Spain: height error (m) | Canary: type exact |
| --- | --- | --- | --- | --- | --- |
| Portugal (200) | 68% | 3.08 | 66% | 4.58 | 42% |
| Spain (237) | 58% | 3.75 | 74% | 3.94 | 39% |
| Both (437) | 66% | — | 74% | — | — |
| Both, with survey, density and flight year as predictors | 68% | 3.09 | 74% | 3.92 | 42% |

![Local against distant pools](figures/scaling_regions.png)

- Each country's own pool is worth about ten points of structure type in
  that country: local LiDAR beats distant LiDAR.
- Pooling both countries costs Portugal two points; telling the model which
  survey, point density and flight year each cell comes from removes the cost.
  The common model then matches each regional model in its own region.
- **Part of the gap is processing.** Portugal's terrain comes from the
  survey's published models; Spain's is gridded from the points. With the
  Portuguese test landscapes rebuilt from their points the Spanish model
  scores 62% there (58% on the published terrain) and the cover groups of
  the cells' structure types 74% (70%), while the Portuguese model drops from 68% to 66%. About four of the
  ten points between the two regional models are processing, the rest is
  landscape and survey. Height errors on the rebuilt landscapes are not
  comparable: their LiDAR height itself changes (Portuguese model 4.8 m
  against 3.1 m on the published terrain).

Reproduce: runs A (Portugal), C (Spain), B (both), O (both, with origin
predictors), H and P (the Portuguese test landscapes rebuilt from their
points) of the scaling runs above. The figure:

```bash
sfe figures scaling-regions --pool "Portuguese pool=outputs/iberia_scaling_A" \
    --pool "Spanish pool=outputs/iberia_scaling_C" --pool "Canary pool=outputs/iberia_scaling_K" \
    --region Portugal=configs/landscapes.yaml --region Spain=configs/landscapes_spain.yaml \
    --region "Canary Islands=configs/landscapes_canarias.yaml" --output docs/figures/scaling_regions.png
```

## Each landscape, unseen

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected every height row to move, and the height bias of the 5 Point landscapes (Arga, Gerês, Alvão, Montesinho, Barroso; about −1.5 m against +0.4 m for the other 20) to move toward 0.

> Pending rerun (R7): computed before B30 and B31 (ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the type and shrub columns to move, most in Arga, Gerês, Alvão and Montesinho and in steep landscapes.

Tree model trained on the other twenty-four.

| Landscape | Cover error | Height error (m) | Height bias (m) | Type exact | Type within one class |
| --- | --- | --- | --- | --- | --- |
| Serra de Arga | 0.13 | 4.2 | −1.2 | 63% | 93% |
| Serra do Gerês | 0.15 | 4.9 | −2.7 | 59% | 84% |
| Barroso | 0.12 | 3.9 | −1.3 | 67% | 85% |
| Serra do Alvão | 0.10 | 3.7 | −1.3 | 72% | 92% |
| Montesinho | 0.10 | 2.8 | −1.0 | 64% | 93% |
| Serra do Caramulo | 0.13 | 5.9 | +4.6 | 59% | 82% |
| Serra da Estrela | 0.12 | 3.9 | +0.1 | 60% | 88% |
| Serra da Malcata | 0.12 | 4.2 | +2.3 | 63% | 87% |
| Dunas de Quiaios | 0.11 | 2.3 | +0.8 | 76% | 86% |
| Serra da Lousã | 0.11 | 4.6 | −0.4 | 64% | 91% |
| Pedrógão Grande | 0.14 | 3.3 | +0.9 | 61% | 78% |
| Sertã | 0.10 | 3.6 | −1.0 | 67% | 83% |
| Pinhal de Leiria | 0.10 | 1.4 | +0.4 | 87% | 94% |
| Mação | 0.11 | 2.9 | 0.0 | 67% | 82% |
| Serra de Aire | 0.12 | 1.7 | +0.5 | 68% | 81% |
| Serra de São Mamede | 0.09 | 2.5 | −0.1 | 71% | 88% |
| Serra de Sintra | 0.12 | 3.5 | +0.1 | 60% | 87% |
| Montemor-o-Novo | 0.09 | 3.0 | +1.9 | 83% | 85% |
| Serra da Arrábida | 0.16 | 2.1 | −0.1 | 65% | 83% |
| Comporta | 0.10 | 2.9 | −0.2 | 75% | 76% |
| Serra de Grândola | 0.14 | 1.7 | +0.2 | 74% | 86% |
| Odemira | 0.12 | 3.4 | −2.4 | 63% | 82% |
| Mértola | 0.08 | 1.6 | +0.6 | 77% | 88% |
| Serra de Monchique | 0.11 | 3.9 | −1.5 | 64% | 86% |
| Serra do Caldeirão | 0.08 | 2.2 | +1.4 | 73% | 86% |

Cover error is between 0.08 and 0.16 everywhere. Height error runs from 1.4
to 5.9 m; Caramulo is the worst, over-predicted by 4.6 m. The intervals
inside a landscape are narrow (about ±0.01 on cover and ±0.3 m on height);
the spread between landscapes is the larger uncertainty.

![Lousã](figures/maps_lousa.png)

And a Spanish landscape, from the model trained on Portugal only:

![Valsaín](figures/maps_valsain.png)

The maps were drawn by the runs, which did not save their per-cell
predictions, so they cannot be redrawn from the output folders; a run with
`--save-cells` can be (`sfe figures landscape-maps`). The Valsaín map comes
from the earlier Spanish run (`outputs/spain`), before the terrain gridding
described in "Transfer to Spain", and is not the run of the table there.

## Error by height class

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the height classes and their errors to move: the targets of 20 landscapes become taller, those of the 5 Point landscapes slightly lower.

Unseen Portuguese landscapes, tree model, all landscapes together:

| LiDAR canopy height | Cells | Height error (m) | Height bias (m) | Cover error |
| --- | --- | --- | --- | --- |
| Below 2 m | 124,019 | 2.2 | +1.6 | 0.09 |
| 2–5 m | 107,679 | 2.4 | +1.2 | 0.11 |
| 5–10 m | 128,370 | 2.9 | +0.3 | 0.13 |
| 10–20 m | 111,305 | 4.3 | −2.1 | 0.12 |
| Above 20 m | 23,105 | 8.7 | −7.3 | 0.11 |

Height is pulled toward the middle: low vegetation is over-predicted by about
1.5 m and stands above 20 m are under-predicted by about 7 m. Cover error does
not depend on height. The height output ranks areas; it should not be used to
measure tall stands.

In the Spanish transfer the tallest class is under-predicted by 3.9 m, less
than in Portugal. One run does not say why.

## Burned landscapes in the training set

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected every score of this section to move, in a direction not known.

With fourteen landscapes, Pinhal de Leiria (burned in 2017, now 88% under
2 m) was the clear failure. Burned landscapes were then added. Leiria, held
out:

| Leiria, unseen | 14 landscapes | 17 landscapes | 25 landscapes |
| --- | --- | --- | --- |
| Cover error | 0.20 | 0.13 | 0.10 |
| Height error (m) | 3.1 | 1.6 | 1.4 |
| Structure type exact | 58% | 86% | 87% |

This comparison was made after seeing the failure, with landscapes chosen to
address it. It shows the failure can be repaired by training data; it is not
an independent test. The 25-landscape column is `outputs/full25`; the
17-landscape column is `outputs/full17`, run with the 17-landscape
`configs/landscapes.yaml` of commit `615e06b`; the run behind the
14-landscape column was not recorded.

![Leiria](figures/maps_leiria.png)

## Below the canopy top

> Pending rerun (R7): computed before B30 (ground returns binned by their height, so ground above the terrain model counted as 0.5-2 m vegetation); expected the 0.5-2 m row and the shrub transfer remark to move, in a direction not known: mean shrub falls where ground fell in the layer (Alvão from 0.565 to about 0.20, Arga 0.688 to 0.38, Gerês 0.929 to 0.45, Montesinho 0.686 to 0.38).

> Pending rerun (R7): computed before B31 (heights measured against the 2 m terrain pixel that holds each return, and the surface as the highest absolute first return, both about tan(slope) m too high on slopes); expected the layer rows to move slightly, most in steep landscapes.

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the layer rows to move, most in the five Point landscapes, whose lowest-ground terrain lifted ground into the 0.5-2 m layer.

Inside each landscape, R² for vegetation density in each height layer, and
the R² that remains once LiDAR canopy height and cover are regressed out
(tree model, means over landscapes):

| Layer | From embeddings | Beyond height and cover: all cells | Open canopy | Closed canopy |
| --- | --- | --- | --- | --- |
| 0.5–2 m | 0.64 | 0.41 | 0.44 | 0.30 |
| 2–4 m | 0.58 | 0.27 | 0.16 | 0.26 |
| 4–8 m | 0.63 | 0.19 | 0.08 | 0.14 |
| 8–16 m | 0.68 | 0.16 | −0.01 | 0.05 |
| Above 16 m | 0.51 | 0.14 | — | 0.07 |

![Layer skill](figures/layers.png)

(`outputs/full25_extra`; `sfe figures layers --run outputs/full25_extra --output docs/figures/layers.png`
redraws the figure.)

The embeddings carry information about the shrub layer that canopy height
and cover do not explain, and that extra information fades with height. This
holds inside a landscape. In unseen landscapes shrub-layer density transfers
unevenly: R² is 0.4 or more in nine of the twenty-five landscapes and at or
below zero in five, the worst being Comporta (−1.9). It is not a dependable
output.

## Keeping an old LiDAR map current

> Pending rerun (R5): computed before F50 (#89: the five folds dealt landscapes, so 40 of the 46 tested landscapes had a landscape less than 5 km away in training); expected every strategy's scores to move with folds that deal the 13 clusters of nearby pairs; the size and direction were not measured (cluster-mates in training probably made the scores optimistic).

46 Navarra landscapes flown twice, in 2017 and 2024. The 2024 LiDAR is the
truth; the 2017 LiDAR and the yearly embeddings 2017–2024 are the inputs. Five
folds by landscape. A cell has changed when its cover moved by more than 0.2
or its height by more than 3 m (`outputs/trajectory_navarra_v2`; the update
alone on the same 46 pairs in `outputs/update_navarra46`).

| Strategy | Cover error, all | Cover error, changed | Height error (m), all | Height error (m), changed | Cover groups, changed |
| --- | --- | --- | --- | --- | --- |
| 2017 LiDAR unchanged | 0.123 | 0.272 | 1.96 | 5.10 | 70% |
| 2024 embeddings only | 0.091 | 0.120 | 3.18 | 3.95 | 87% |
| 2017 LiDAR + embeddings 2017 and 2024, trees | 0.059 | 0.124 | 1.35 | 3.16 | 85% |
| 2017 LiDAR + embeddings 2017 and 2024, network | 0.050 | 0.090 | 1.28 | **2.80** | **89%** |
| 2017 LiDAR + embeddings of all eight years, trees | 0.059 | 0.123 | 1.35 | 3.17 | 84% |
| Same, network on the stacked years | 0.053 | 0.086 | 1.37 | 2.83 | 88% |
| Same, temporal transformer | **0.048** | 0.091 | **1.22** | 2.87 | **89%** |

![Map age](figures/map_age.png)

- An old LiDAR survey plus this year's embeddings halves the cover error of
  the old map and divides the height error in changed cells by 1.6.
- The old survey reads about 0.06 less cover than the new one in stable
  cells. Part of the gain over the unchanged map is correcting that offset,
  which any model trained on paired flights learns. The offset comes from
  the first-return definition of cover: the share of first returns differs
  between the two sensors, while the cover of the canopy height model barely
  moves in the same cells ([SCIENTIFIC_LIMITS.md](SCIENTIFIC_LIMITS.md),
  item 6).
- With the embeddings of a later year the gain shrinks steadily. Using year
  Y instead of 2024 (trees), cover error in changed cells grows from 0.124
  (2024) to 0.153 (2022), 0.184 (2020) and 0.205 (2017); cover groups in
  changed cells from 85% to 79%. Embeddings have to be of the map year.
- The gain over trees is the network, not the trajectory. A network given
  only the two flight years scores as well as one given all eight years
  (cover error in changed cells 0.090 against 0.086, height 2.80 against
  2.83 m), and the transformer is not better than either. The eight years
  help a little on cover in changed cells (37 of 46 landscapes) and not on
  height (23 of 46). An update needs the embeddings of the survey year and
  of the map year, not the years between.

Reproduce (the tables of both flights and their yearly embeddings,
`sfe data yearly --years 2017-2024`, built first). The landscape counts
(37 and 23 of 46) and the 0.06 cover offset were computed afterwards from
the per-landscape rows of the run.

```bash
REGS="--registry configs/landscapes.yaml --registry configs/landscapes_pool_navarra.yaml --registry configs/landscapes_navarra_2017.yaml"
sfe evaluate update $REGS --pair-suffix _2017 --output outputs/update_navarra46
sfe evaluate trajectory $REGS --pair-suffix _2017 --years 2017-2024 --neural --output outputs/trajectory_navarra_v2
sfe figures map-age --run outputs/trajectory_navarra_v2 --output docs/figures/map_age.png
```

## Structural fire hazard

Hazard groups of Fernandes (2009) from canopy cover, stand height and the COS
2025 forest type ([HAZARD.md](HAZARD.md)). Closed from 50% cover, tall from
8 m; intervals are 95%, from 2,000 bootstrap resamples of whole landscapes.

Produced on 17 November 2026 with the commands below (run under their flat
names, with the same options, and one thread):

```bash
sfe evaluate update --registry configs/landscapes.yaml --registry configs/landscapes_pool_navarra.yaml \
    --registry configs/landscapes_navarra_2017.yaml --data-root <data-root> --pair-suffix _2017 \
    --targets cover,height --save-cells --output outputs/update_navarra_lidar_only
sfe evaluate hazard --test time --cells outputs/update_navarra_lidar_only/cells.parquet --output outputs/hazard_time
sfe evaluate hazard --data-root <data-root> --predictors embeddings --output outputs/hazard_space_embeddings
sfe evaluate hazard --data-root <data-root> --predictors alphaearth --output outputs/hazard_space_alphaearth
sfe evaluate hazard --data-root <data-root> --predictors tessera --output outputs/hazard_space_tessera
sfe evaluate hazard --data-root <data-root> --predictors sentinel2 --output outputs/hazard_space_sentinel2
```

The full run with both embeddings reproduces exactly the earlier scoring of
saved predictions (`outputs/hazard_check/space`). The four space runs score
the same cells and give identical land-cover rows. The time run keeps every
row of `outputs/hazard_check/time` unchanged and adds the strategy given the
2017 LiDAR alone.

### In space: 25 Portuguese landscapes held out in turn

> Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected group 4 (closed and low) to fall from 2.4% to about 0.4% of the forest cells, its 11% recall and the +3.4 m height bias of its cells to change, and the agreement to move.

> Pending rerun (R6): computed before B28 (the Sentinel-2 date budget shared between tiles, a datatake in two tiles counted twice, dates thinned by list position); expected the Sentinel-2 summary column (`--predictors sentinel2`) slightly stronger, so the 5.6-point gap of both embeddings over it slightly smaller.

> Pending rerun (R7): computed before F47 (#87: the land-cover column took the modal LiDAR structure of each forest type, not its modal hazard group); expected the land-cover column higher (its range over the nine threshold pairs from 45–56% to about 45–58%, equal at 50% cover and 8 m on the published targets) and the embeddings' margins and gains smaller; the embeddings column does not move.

257,067 forest cells.

| | Embeddings | Land-cover map only |
| --- | --- | --- |
| Agreement | **80.4%** (76.2–84.9) | 50.0% (40.3–58.3) |
| Cohen's kappa | **0.71** (0.64–0.77) | 0.24 (0.08–0.37) |
| Kappa, linearly weighted | 0.68 | 0.25 |
| Macro-averaged F1 | 0.65 | 0.39 |
| Mean absolute error (groups) | 0.30 | 0.69 |
| Recall, groups 1 / 2 / 3 / 4 | 76 / 80 / 87 / 11% | 60 / 40 / 53 / 0% |
| Precision, groups 1 / 2 / 3 / 4 | 79 / 82 / 81 / 33% | 69 / 48 / 41 / 0% |
| Landscapes where better | **24 of 25** | 1 of 25 |
| Agreement over the nine threshold pairs | 78–82% | 45–56% |

- The difference is 30.4 points (20.0–43.4); the median gain per landscape is
  21 points (15–34), Wilcoxon p < 0.001.
- Half of the cells the embeddings get wrong are two or more groups from
  LiDAR: one structural attribute can move a stand from group 1 to group 3
  (open and tall to open and low) or from group 4 to group 2 (closed, low pine
  to closed, tall pine). The errors are balanced in sign (51% too high).
- Group 4, closed and low maritime pine, eucalypt and *Acacia*, holds 2.4% of
  the forest cells and is the least well reproduced. In `cells.parquet` the
  embeddings overestimate the height of its cells by 3.4 m on average, which
  moves half of them to group 2.
- The land-cover map fails where a forest type lacks its usual structure:
  1% of the cells right in Pinhal de Leiria and 3% in Mértola, against 98%
  for the embeddings.

The same test with each predictor set in turn, on the same training cells
(`--predictors`; the column count is in brackets). Differences are in points
of agreement, with the two sets of a pair resampled together.

| | Both embeddings (192) | AlphaEarth (64) | TESSERA (128) | Sentinel-2 summary (39) |
| --- | --- | --- | --- | --- |
| Agreement | **80.4%** (76.2–84.9) | 79.1% (74.8–83.9) | 78.4% (73.5–83.1) | 74.8% (71.1–78.7) |
| Cohen's kappa | **0.71** (0.64–0.77) | 0.69 (0.61–0.75) | 0.67 (0.59–0.74) | 0.62 (0.56–0.67) |
| Kappa, linearly weighted | 0.68 | 0.66 | 0.65 | 0.57 |
| Macro-averaged F1 | 0.65 | 0.64 | 0.61 | 0.57 |
| Mean absolute error (groups) | 0.30 | 0.32 | 0.33 | 0.39 |
| Recall, group 4 | 11% | 11% | 4% | 1% |
| Agreement over the nine threshold pairs | 78–82% | 76–82% | 76–80% | 71–77% |
| Gain over the land-cover map | 30.4 (20.0–43.4) | 29.1 (18.8–42.4) | 28.4 (17.7–41.3) | 24.8 (15.1–36.7) |
| Landscapes better than the land-cover map | 24 of 25 | 24 of 25 | 25 of 25 | 25 of 25 |
| Both embeddings minus this set | – | 1.3 (−0.1 to 2.4) | 2.0 (0.8–3.8) | 5.6 (3.8–7.4) |
| Median gain per landscape of both embeddings | – | 1.6 (0.2–3.2) | 1.2 (0.2–2.6) | 5.6 (2.4–7.3) |
| Landscapes where both embeddings are better | – | 18 of 25 | 19 of 25 | 22 of 25 |
| Wilcoxon p, both embeddings against this set | – | 0.007 | 0.002 | < 0.001 |

- Both embeddings together are 2.0 points (0.8–3.8) above TESSERA alone.
  Against AlphaEarth alone the pooled difference, 1.3 points (−0.1 to 2.4),
  includes zero; only the per-landscape gain, 1.6 points (0.2–3.2), does
  not. AlphaEarth and TESSERA alone cannot be told apart: 0.7 points (−1.3
  to 3.7), median per landscape −0.4 points (−1.6 to 1.0), Wilcoxon
  p = 0.60, AlphaEarth better in 11 of 25.
- The yearly Sentinel-2 summary is 5.6 points below both embeddings and
  still 24.8 points above the land-cover map, in all 25 landscapes. Most of
  the gain over a map that knows only the forest type therefore comes from
  predicting structure from any of the four predictor sets; the part
  specific to the embeddings, against a plain Sentinel-2 summary, is 5.6
  points. A tuned Sentinel-2 model is not tested.
- In relative terms the sets differ most in group 4 (recall 11, 11, 4 and
  1%). The Sentinel-2 summary overestimates the height of its cells by
  5.8 m on average and puts 91% of them at 8 m or more (71% with both
  embeddings), and recalls 1% of them. In Pinhal de Leiria it gets 87% of
  the cells right, against 98% for both embeddings; in Mértola all four sets
  get 98%.

### In time: 46 Navarra landscapes flown in 2017 and 2024

> Pending rerun (R5): computed before B27 (the hybrid's embedding shift was the plain distance over both sources, which ranks the cells as TESSERA alone); the Hybrid row; expected better for the hybrid (probably pessimistic today), with the update still ahead; the other rows must come out identical.

> Pending rerun (R5): computed before F50 (#89: folds by landscape, 40 of the 46 tested landscapes with a cluster-mate within 5 km in training, and intervals resampling landscapes); expected the scores to move with the cluster folds and the intervals to resample the 13 clusters, up to about twice as wide (every interval that excluded 0 still does on the saved cells), with the Wilcoxon p of the update against the unchanged map about 0.008 instead of below 0.001.

> Pending rerun (R5): computed before F43 (#90: the hybrid's threshold was tuned on in-sample predictions of the embeddings model and searched only between the 50th and 99th percentiles of the move, so for cover it sat on the 50% bound in every fold); expected the Hybrid row to put more changed cells in their 2024 class (in the verification, with the per-source shift of B27, 17.6% with the old range and 26.2% with the range opened, against the 10.4% above), still below the 2017 LiDAR alone and the update; no other row moves.

> Pending rerun (R5): computed before R2-4 of the second review (the shifted map took the mean change of every other landscape, its cluster-mates within 5 km included); expected the row "2017 map shifted by the mean change" to move slightly, direction unknown.

Mapped classes: the groups of the diverse forests plus a class outside forest
(height below 5 m or cover below 10%). Between the flights 7.4% of the
510,227 cells changed class: 48% between forest groups, 36% into the forest
structural class and 16% out of it. Part of that change is driven by the
survey: cover is the share of first returns above 2 m, and the share of
first returns differs between the two sensors, so stable cells read more
cover in 2024 ("Keeping an old LiDAR map current").

| Strategy | Changed cells in their 2024 class | Unchanged cells kept | Change precision | Change F1 | Matthews correlation | All cells |
| --- | --- | --- | --- | --- | --- | --- |
| 2017 map unchanged | 0% | 100% | – | 0 | 0 | 92.6% |
| 2017 map shifted by the mean change | 21.5% | 98.5% | 58% | 0.37 | 0.37 | 92.8% |
| 2017 LiDAR alone | 32.4% (27.4–37.5) | 98.2% | 64% (58–69) | 0.49 (0.45–0.53) | 0.48 | 93.3% (91.7–94.8) |
| Hybrid | 10.4% | 99.1% | 55% | 0.22 | 0.25 | 92.5% |
| Embeddings 2024 alone | 48.4% | 90.1% | 35% | 0.47 | 0.44 | 87.0% |
| Old-year model | 41.4% | 89.1% | 31% | 0.41 | 0.37 | 85.5% |
| **2017 map updated** | **49.2%** (45.3–52.6) | **98.2%** | **72%** (67–76) | **0.64** (0.60–0.67) | **0.62** | **94.5%** (93.5–95.6) |

- The updated map is better than the unchanged one in 45 of 46 landscapes;
  the median gain is 1.2 points (0.7–2.0), Wilcoxon p < 0.001. Over the
  nine threshold pairs it scores 94–96% on all cells and 46–53% on changed
  cells.
- The shifted map corrects the mean difference between the surveys and
  catches 22% of the changes. The difference is not uniform: in cells whose
  class did not change, cover rose by 0.08, 0.13 and 0.07 in groups 1, 2 and
  3 and by 0.01 outside forest. Part of that rise is the first-return
  definition meeting two sensors, not growth, so part of the errors of the
  unchanged map is the survey's.
- A model given the 2017 LiDAR alone, trained on the pairs of the other
  landscapes, learns whatever the old structure predicts of the new one,
  the differences between the surveys that depend on the structure
  included. It puts 32.4% of the changed cells in their 2024 class against
  21.5% for the shifted map, and is better than the unchanged map in 36 of
  46 landscapes (median gain 0.5 points, 0.2–0.6, Wilcoxon p < 0.001) and
  better than the shifted map in 39 of 46.
- Against that control the embeddings still add to the update: 1.3 points
  (0.7–1.9) on all cells and 16.8 points (12.0–21.5) on changed cells, with
  the same share of unchanged cells kept (98.2%). The update is better in
  45 of 46 landscapes; the median gain is 0.5 points (0.4–1.3), Wilcoxon
  p < 0.001.
- The update gets 52% of the changes between forest groups right, 60% of the
  cells that moved into the forest class and 18% of those that moved out of
  it. From the cells in `outputs/update_navarra_lidar_only/cells.parquet`,
  the 2017 LiDAR alone gets 27% (21–33), 54% (48–60) and 0.5% (0.2–1.1).
  About half of the moves into the forest class are thus predictable from
  the 2017 structure, and the embeddings add most between forest groups and
  out of the forest class. Moves out of it are still where the update is
  weakest: the embeddings alone place 59% (40–71) of them, but keep only
  90.1% of the unchanged cells.

### Hazard heads: the closed and low stands (group 4)

Issues #97–#106. Group 4 (closed and low maritime pine, eucalypt and
*Acacia*) is 1,074 of the 255,828 forest cells of the panel (0.42%) and the
weakest group above. The battery of `sfe evaluate hazard-heads`
([HAZARD.md](HAZARD.md#hazard-heads-rerunning-the-tables)) trains heads on
the panel folds and on further Portuguese landscapes and keeps the hazard
rule unchanged (50% cover, 8 m, COS forest type).

- **Panel test**: the forest cells of the 25 panel landscapes, 5 folds by
  landscape. About 40 variants were compared on it, so its best rows are
  optimistic by selection.
- **Confirmation**: 100 random reserve landscapes held out of every training
  and every choice (99 with forest cells; 736,938 cells, 2,489 in group 4),
  scored once; training on the panel and the other 385 reserve landscapes.
- **Training landscapes**: 485 random reserve landscapes, those built when
  the fixed order of the reserve was drawn (1 December 2026); 15 more,
  finished later the same night, are not in these rows (`reserve_late`;
  none lies within 500 m of the panel, the reason given in earlier issue
  comments). 180 **targeted** landscapes (#104), drawn on the land-cover map
  where maritime pine, eucalypt and *Acacia* make up at least 20%, enter the
  training of the retained model only and are never held out.
- Intervals: 95%, 2,000 draws of whole landscapes; paired differences use
  the same draws. All targets are LiDAR-derived; no field validation.

**Retained model**: the network with context (forest type, mean of the 8
neighbouring embeddings, fire history before the survey, terrain) and a
**temporal head**, a two-layer transformer over the 192 embedding values of
each year from 2017 up to and including the survey year (later years masked
when the sequences are prepared and when they are read), trained with the
180 targeted landscapes (base `ct_`).

Confirmation set, mean of 2 seeds where stated:

| Head | Group 4 found | Group 4 precision | Group 4 AP | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- | --- |
| Embeddings | 0.389 (0.298–0.487) | 0.390 (0.342–0.452) | 0.337 | 0.880 (0.868–0.892) | 2.85 (2.64–3.06) |
| + context | 0.388 (0.313–0.465) | 0.412 (0.360–0.475) | 0.349 | 0.886 (0.874–0.897) | 2.66 (2.47–2.86) |
| + context + trajectory summaries up to the survey, 2 seeds | 0.449 (0.362–0.531) | 0.493 (0.427–0.552) | 0.448 | 0.899 (0.889–0.909) | 2.34 (2.17–2.51) |
| + context + temporal head, 2 seeds | 0.556 (0.473–0.633) | 0.463 (0.401–0.538) | 0.478 | 0.904 (0.895–0.913) | 2.26 (2.09–2.44) |
| **+ context + temporal head + 180 targeted (retained), 2 seeds** | **0.630** (0.560–0.682) | **0.484** (0.440–0.528) | **0.538** | **0.908** (0.899–0.917) | **2.13** (1.98–2.28) |

| Paired difference (confirmation) | Group 4 found | Group 4 precision | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- |
| Retained − embeddings | +0.241 (0.172–0.296) | +0.094 (0.059–0.117) | +0.028 (0.024–0.033) | −0.72 (−0.79 to −0.65) |
| Temporal head − summaries | +0.106 (0.068–0.136) | −0.030 (−0.073 to +0.016) | +0.005 (0.003–0.007) | −0.075 (−0.100 to −0.047) |
| Retained − temporal head without targeted | +0.074 (0.036–0.114) | +0.021 (−0.029 to +0.058) | +0.004 (0.003–0.006) | −0.13 (−0.16 to −0.10) |
| Retained − summaries | +0.180 (0.128–0.223) | −0.009 (−0.039 to +0.025) | +0.009 (0.007–0.011) | −0.21 (−0.24 to −0.18) |

Panel test, seed 0:

| Head | Group 4 found | Group 4 precision | Group 4 AP | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- | --- |
| Reference: trees on the embeddings, 150 reserve | 0.213 (0.160–0.264) | 0.254 (0.157–0.381) | – | 0.863 (0.827–0.894) | 3.68 (3.27–4.10) |
| Network, embeddings, 150 reserve | 0.264 (0.193–0.324) | 0.413 (0.288–0.520) | 0.285 | 0.895 (0.876–0.914) | 3.16 (2.80–3.51) |
| Sentinel-2 analogue: Sentinel-2 summary, its neighbour mean, ETH 2020 height, context; 485 | 0.218 (0.144–0.281) | 0.260 (0.179–0.393) | 0.181 | 0.871 (0.848–0.894) | 3.43 (3.10–3.76) |
| Network + context, 485 | 0.448 (0.312–0.534) | 0.429 (0.283–0.555) | 0.401 | 0.911 (0.893–0.930) | 2.75 (2.37–3.11) |
| Network + context + trajectory summaries up to the survey, 485 | 0.504 (0.377–0.572) | 0.474 (0.365–0.570) | 0.444 | 0.917 (0.900–0.935) | 2.47 (2.12–2.80) |
| **Retained model, 485 + 180 targeted** | **0.616** (0.492–0.692) | **0.497** (0.386–0.566) | **0.515** | **0.924** (0.909–0.939) | **2.26** (1.96–2.56) |

| Paired difference (panel) | Group 4 found | Group 4 precision | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- |
| Summaries head − Sentinel-2 analogue (same context and 485) | +0.286 (0.146–0.363) | +0.214 (0.126–0.289) | +0.046 (0.033–0.060) | −0.96 (−1.12 to −0.84) |
| Retained − Sentinel-2 analogue | +0.399 (0.248–0.515) | +0.238 (0.115–0.320) | +0.053 (0.039–0.068) | −1.17 (−1.30 to −1.04) |
| Retained − summaries head | +0.113 (0.018–0.202) | +0.023 (−0.042 to +0.066) | +0.007 (0.004–0.009) | −0.20 (−0.25 to −0.15) |

- On the held-out landscapes the retained model finds 63% of the group-4
  cells at 48% precision, against 39% at 39% for the embeddings alone.
  The temporal head gives 11 points of recall over the summaries of the
  same years and the targeted landscapes 7 more; precision does not change
  beyond its interval. Each seed alone has a precision of about 0.46; the
  mean of two, 0.48.
- The difference to the Sentinel-2 analogue combines predictors, head and
  training set; the like-for-like comparison is the summaries row (same
  context, same 485 landscapes): +29 points of group-4 recall, −0.96 m.
- Of the 412 group-4 cells the retained model misses in the panel, 309
  (75%) are predicted at 8 m or taller.
- The panel row of the retained model is one seed; its confirmation row is
  the mean of two.

What led to these rows (panel test unless stated):

| Question (issue) | Result |
| --- | --- |
| Which embedding (#60), 150 reserve | TESSERA alone above AlphaEarth alone: group 4 found 0.212 against 0.146 (difference 0.066, 0.003–0.132), height RMSE 3.50 against 3.74 m; both together (3 seeds) 0.266, 3.03 m |
| More training landscapes (#98), network + context, one seed per point | Group-4 AP 0.287, 0.326, 0.365 and 0.391 at 75, 150, 300 and 485 reserve landscapes: about +0.04 per doubling, not levelled |
| Seeds (#99) | Seed range of group 4 found 0.03–0.08; the mean prediction of the seeds beats every single seed on precision, AP, agreement and height RMSE, not on group 4 found |
| Context, trajectory and the full reserve together (#100) | Each adds; with the trajectory every measure leaves the seed range of the head without it; superseded by the temporal head |
| Losses aimed at the 8 m cut (#101) | Only the height quantile 0.40 moves anything: an operating point that trades about 0.09 of precision for 0.09 of recall (confirmation: 0.534 found, 0.382 precision); closed-and-low weights and boundary weights do nothing |
| Convolutional head on 10 m patches (#102) | Negative: group-4 precision about 0.10 below the network with context at 150 reserve, for 60 and 150 epochs and two seeds |
| Trajectory up to the survey year (#103), 3 seeds, 150 reserve | The trajectory of all years 2017–2025 let the year after a 2024 survey in; with the years up to the survey, the height (−0.27 m) and agreement (+0.007) gains over context remain and group-4 precision is 0.059 lower than with all years (0.000–0.087) |
| Temporal head (#103), 3 seeds, 150 reserve | Over the summaries: group 4 found +0.074 (−0.033 to +0.179), height RMSE −0.08 m (0.03–0.12); at 485 landscapes on the confirmation set, the table above |
| Targeted landscapes (#104), trajectory summaries, 3 seeds | 150 random + 180 targeted against 330 random (same number): group 4 found +0.089 (−0.004 to +0.177), precision +0.040 (−0.005 to +0.072), height RMSE −0.047 m (−0.084 to −0.009); the pilot with 137 gave +0.049 and +0.052 |
| Navarra landscapes in the training (#106), 3 seeds, 150 reserve | No gain: group 4 found −0.022 (−0.040 to +0.002), height RMSE +0.01 m; by the rule fixed before the run, no Spanish landscapes downloaded for training |

Corrections made on the way, all included above: the fire history of the
reserve cells let fires after the survey into two columns until 4 December
(one rule for every cell since; the rows of the two main tables were
refitted, and on the confirmation set no row moved by more than 0.02);
the trajectory of all years let one year after the survey in (every row of
the main tables uses the years up to the survey). The rows of #98, #99,
#101 and #102 in the list above, and the five-seed means of 4 December
with context on the panel, were fitted with the earlier fire columns and
not refitted: they compare heads within that state.

Transfer outside Portugal (trained in Portugal, embeddings only, structure
in all cells; `transfer.csv`): height RMSE 4.47 m in Castilla y León
(4 landscapes), 4.32 m in Navarra (50) and 5.21 m in the Canary Islands
(8), shape agreement 0.892, 0.871 and 0.824; with context and the
trajectory summaries up to the survey, 3.93, 3.98 and 4.94 m, without a
gain in shape agreement. The temporal head was not run in transfer.

**Fitted again with the package** (#97, 7–8 December 2026; code of 05cdf79,
landscapes read from the data drive, no scratch base). Every base file the
package wrote to its work folder (panel, pool, `b_`, `c_` with its trajectory,
`ct_` with its sequences) is identical to the scratch file, cell by cell,
once the 15 late reserve landscapes are left out; the package run trains
with them (about 3% more reserve cells). The held-out cells are the same.

| Retained model | G4 found | G4 precision | G4 AP | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- | --- |
| Confirmation, reported, 2 seeds | 0.630 | 0.484 | 0.538 | 0.908 | 2.13 |
| Confirmation, package, 2 seeds | 0.609 | 0.474 | 0.530 | 0.909 | 2.12 |
| Panel, reported, seed 0 | 0.616 | 0.497 | 0.515 | 0.924 | 2.26 |
| Panel, package, seed 0 | 0.636 | 0.461 | 0.523 | 0.924 | 2.27 |

- Agreement and height RMSE are reproduced within 0.001 and 0.011 m.
- Group 4 moves by up to 0.04. On the confirmation set the package finds
  0.020 less (−0.037 to −0.005, mean of two seeds), more than the 0.006
  between the two reported seeds; for each seed alone the interval
  includes zero. On the panel it finds 0.020 more (−0.044 to +0.074) at
  0.037 less precision (−0.066 to −0.005), within the seed range of
  group 4 found on the panel (0.03–0.08, #99).
- The two runs differ by the 15 landscapes and by GPU fits that are not
  repeatable bit for bit; the shift cannot be split between them. Every
  comparison above holds, since its difference is several times larger.
  The rows reported above stay those of the scratch runs.

Reproduce. The scratch runs (`pilot94`, archived in
`<project-data>/runs/hazard_heads`) wrote the predictions;
the package scored them with the commands below, on a work folder holding
copies of the prediction files, and `[hazard_heads] base_folders` pointing
to the bases (`<project-data>/bases/hazard_heads`):

```bash
sfe evaluate hazard-heads confirm --work W --table-only   # confirm.csv
sfe evaluate hazard-heads intervals --work W              # intervals_panel*.csv, intervals_confirm*.csv
sfe evaluate hazard-heads compare --work W                # compare.csv, compare_pairs.csv (#60, #103, #104, #106)
sfe evaluate hazard-heads transfer --work W --table-only  # transfer.csv
```

Fitting them anew from the landscapes with the package:

```bash
sfe --threads 1 evaluate hazard-heads prepare --work W        # panel, pool, b_, c_, ...
sfe --threads 1 evaluate hazard-heads prepare --work W --steps trajpast-full,seq-full,targeted,targeted-trajpast,targeted-seq,ct
sfe --threads 1 evaluate hazard-heads fit ct_temporal ct_temporal_s1 temporal_final_full --work W
sfe --threads 1 evaluate hazard-heads confirm --work W        # every confirmation run, then confirm.csv
```

## Network heads and spatial context

> Pending rerun (R7): computed before B30 (ground returns binned by their height, so ground above the terrain model counted as 0.5-2 m vegetation); expected the shrub R² and type columns to move, in a direction not known.

> Pending rerun (R7): computed before B29 and B31 (the Portuguese terrain and surface taken from the published DGT models, heights against the 2 m pixel that holds each return); expected the height and type columns to move, in a direction not known.

The 25 Portuguese landscapes, each held out in turn (`outputs/spatial_pt`).
The networks predict cover, height, shrub layer and type together from the
frozen embeddings; the CNN sees 15 × 15 cells (600 m) around each cell.

| Model | Cover error | Height error (m) | Shrub R² | Type exact | Cover groups |
| --- | --- | --- | --- | --- | --- |
| Trees, 6,000 cells per landscape | 0.114 | 3.19 | 0.17 | 68.0% | 75.8% |
| Trees, every cell | 0.114 | 3.21 | 0.17 | 67.9% | 75.8% |
| Small network (scikit-learn, one target at a time), 6,000 cells | **0.097** | 3.03 | 0.24 | 70.1% | – |
| Network, one cell | 0.098 | **2.83** | **0.32** | **72.1%** | **80.9%** |
| CNN, 15 × 15 cells | 0.102 | 2.98 | 0.29 | 71.7% | 80.3% |

The small network is the `mlp` model of `sfe evaluate structure` (two hidden
layers, 128 and 64, one fit per target, `outputs/mlp_pt`); the one-cell
network is trained on every cell for all targets at once.

![Model head](figures/model_heads.png)

- The one-cell network beats the trees in 23 to 24 of 25 landscapes on cover,
  height and type. It is not the larger training set: trees on every cell
  score as on 6,000.
- Most of the gain over trees is the network itself. The small network on
  6,000 cells already matches the one-cell network on cover (better in 12 of
  25 landscapes) and beats the trees in 22 of 25. Training on every cell for
  all targets together adds the rest on height (better than the small
  network in 20 of 25), type (21 of 25) and shrub layer (18 of 25).
- The `net` model kind is the one-cell network fitted on the table instead
  of the grid (`outputs/net_pt`, every cell): cover 0.098, height 2.96 m,
  type 71.6%, shrub R² 0.30. Over three seeds height runs from 2.84 to
  2.96 m and type from 71.2% to 72.2%, so the grid network's 2.83 m is
  within the spread of one seed. Training four times longer is worse
  (3.00 m).

Trained on the 25 Portuguese landscapes and tested in Spain and the Canary
Islands (`outputs/net_transfer`, against the trees of `outputs/v2_spain` and
`outputs/v2_canarias`):

| Region | Cover error, trees | Cover error, network | Height error (m), trees | Height error (m), network | Type exact, trees | Type exact, network |
| --- | --- | --- | --- | --- | --- | --- |
| Spain (4) | 0.107 | 0.106 | 3.66 | 3.87 | 67.5% | 66.2% |
| Canary Islands (8) | 0.219 | **0.168** | 5.99 | **5.26** | 40.9% | **46.3%** |

- In Spain the two are level. In the Canary Islands the network is better on
  every output, but the failure remains: height is still under-predicted by
  3 to 7 m in laurel forest and pine (Garajonay, Pinar, Tilos).
- The network is better on cover in 11 of 12 test landscapes, on type in 8
  and on height in 7.
- Spatial context adds nothing: the CNN loses to the one-cell network in
  about 17 of 25 landscapes. The embeddings already carry the neighbourhood.

Reproduce. The spatial run is transcribed from the run script; the command
lines of the MLP and `net` runs were not kept, and the lines below are
reconstructed from their output folders. The trees on every cell, the three
seeds of `net` and its longer training were run by calling the experiment
functions from a script that was not kept: `sfe evaluate spatial` has no
option for the trees' cap, and the seed and the training steps of `net` are
fixed (`structure_from_embeddings.methods.netmodel`). Network fits on a GPU
are not bit-for-bit repeatable.

```bash
sfe evaluate spatial --registry configs/landscapes.yaml --output outputs/spatial_pt
# reconstructed
sfe evaluate structure --experiments unseen --models mlp --output outputs/mlp_pt
sfe evaluate structure --experiments unseen --models net --max-train-cells 0 --output outputs/net_pt
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_spain.yaml \
    --registry configs/landscapes_canarias.yaml --experiments transfer --models net --max-train-cells 0 \
    --output outputs/net_transfer
# the figure
sfe figures model-heads --spatial outputs/spatial_pt --mlp outputs/mlp_pt --output docs/figures/model_heads.png
```

## Does the model know where it is wrong?

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the coverage and width of the bands, the calibration of the type probabilities and the reliability numbers to move, in a direction not known.

Five `net` models, each trained on a bootstrap sample of the training
landscapes. The type probability is their mean; the 90% band for cover and
height is their spread times a factor fitted on the errors in the other
landscapes, never the one being checked (`outputs/calibration_net`). The 25
Portuguese landscapes are left out in turn; the 4 Spanish and 8 Canary
landscapes are predicted by models trained on all of Portugal.

| Region | Type exact | Mean type probability | Calibration error | Cover band | Cells inside | Height band | Cells inside |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Portugal, unseen | 71.6% | 0.77 | 0.06 | ± 0.18 | 90% | ± 5.7 m | 90% |
| Spain, test only | 56.6% | 0.71 | 0.14 | ± 0.22 | 96% | ± 10.9 m | 95% |
| Canary Islands, test only | 49.8% | 0.64 | 0.14 | ± 0.31 | 94% | ± 10.4 m | 94% |

- In Portugal the type probability is close to calibrated: cells given 0.97
  are right 90% of the time, cells given 0.55 are right 53% of the time.
  Outside Portugal it is about 0.14 too high in every bin.
- The bands hold 90% of the LiDAR values on average in Portugal, but not in
  every landscape: height bands held 49% in Odemira and 60% in Caramulo,
  and 86% to 99% elsewhere.
- Outside Portugal the ensemble spreads further, so the bands widen (height
  from ± 5.7 to ± 10–11 m) and over-cover. The spread notices unfamiliar
  vegetation even where the type probability does not.
- Within a landscape the spread ranks the errors only weakly (Spearman 0.2
  to 0.4), as the reliability test found. A band is honest about the
  average uncertainty of a region more than about which cell is wrong.

Four ways of drawing the band were compared on the same predictions
(`outputs/calibration_net_v2`, and `outputs/calibration_net_v3` for the
combined band): the spread times one factor (above); the
spread times a factor fitted separately in each class of predicted value
(height below 2, 2–5, 5–10, 10–20 and above 20 m; cover below 0.1, 0.1–0.4,
above 0.4); a fixed width per class of predicted value that ignores the
spread; and that fixed width stretched by spread / usual spread wherever the
spread is above the median of its class in the training landscapes.

| Height band | Portugal: inside | Portugal: half-width | Portugal: worst landscape | Spain: inside | Canary Islands: inside | Canary Islands: worst landscape |
| --- | --- | --- | --- | --- | --- | --- |
| Spread × one factor | 90% | 5.7 m | 49% | 95% | 94% | 88% |
| Spread × factor per class | 90% | 5.8 m | 47% | 96% | 94% | 87% |
| Fixed width per class | 90% | **4.4 m** | **61%** | 89% | 75% | 54% |
| Fixed width per class, stretched by the spread | 90% | 4.7 m | 52% | 93% | 88% | 77% |

- In Portugal the fixed width per class is the better band: as honest, a
  quarter narrower, and better in the worst landscape. It grows with the
  predicted height: ± 1.6 m below 2 m, ± 3.3 m at 2–5 m, ± 4.8 m at 5–10 m,
  ± 6.7 m at 10–20 m and ± 9.9 m above 20 m, each holding 87% to 91% of
  the LiDAR values. Cover: ± 0.08 in open land, ± 0.17 to 0.20 elsewhere.
- Outside Portugal it fails (75% in the Canary Islands, 54% in the worst
  landscape), because it cannot widen for vegetation unlike the training
  data. The spread can. A factor per class adds nothing to the spread band.
- A map band therefore needs both: a width that grows with the predicted
  value, and the spread to widen it where the vegetation is unfamiliar. The
  combined band does that: in Portugal it is nearly as narrow as the fixed
  width (± 4.7 m), and outside it holds 93% in Spain and 88% in the Canary
  Islands with bands a fifth narrower than the spread band (± 8.6 and
  ± 7.8 m against ± 10.9 and ± 10.4 m). It is the band
  `sfe map train --confidence` stores.

`sfe map train --confidence 5` stores such bands with a model, and
`sfe map predict --model-file` then writes three more bands: `cover_band`,
`height_band` (half-widths of the 90% band) and `type_probability`.

Reproduce (transcribed from the run script):

```bash
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_spain.yaml \
    --registry configs/landscapes_canarias.yaml --experiments calibration --models net --max-train-cells 0 \
    --output outputs/calibration_net
```

The four bands were compared with the same command and the code of commits
`b50d8f2` (`outputs/calibration_net_v2`) and `cc94de8` (the combined band,
`outputs/calibration_net_v3`); the current code writes all four bands in
one run. The worst-landscape columns were read afterwards from the
per-landscape rows of `results.csv`.

## Fuel types from the embeddings

> Pending rerun (R7): computed before B32 and B29 (the fuel strata of Arga, Gerês, Alvão, Montesinho and Barroso counted over the published DGT terrain, 0.18-0.36 m below their ground returns); expected the 42% of the most common type to fall by about 3 points, the recall of low shrubs and grass to change, and the best landscapes (Gerês, Montesinho, Arga) plausibly to score lower.

> Pending rerun (R7): computed before B31 (heights against the 2 m pixel that holds each return); expected the fuel strata of steep landscapes, counted over the same terrain, to move slightly.

Can the embeddings give the Prometheus fuel type (seven classes: grass, three
shrub heights, three forest types by understory) of a landscape never seen?
The fuel types come from the point clouds of the 25 Portuguese landscapes by
the LiDAR rules of García-Cimarras et al. (2023), with vegetation returns only
(`sfe data fuels`; METHOD explains the choice). Each landscape is left out in
turn; 6,000 cells per training landscape; 492,681 cells in all.

| Predictor | Cells with the right type | Mean recall of the seven types |
| --- | --- | --- |
| Embeddings, `net` | 57% | **38%** |
| Embeddings, trees | **58%** | 35% |
| Six structure types (trees), mapped to the usual fuel type | 46% | 29% |
| Most common fuel type of the training cells | 42% | 16% |

- The embeddings beat both baselines: 15 points more cells right than the
  most common type, and 11 to 12 points more than going through the structure types,
  which cannot tell grass, low shrubs or the forest types without understory
  apart. The network is better on the rare types, the trees on the cells.
- By landscape, 39% to 76% (`net`): worst in the coastal dunes and pine
  (Comporta 39%, Quiaios 41%) and Caramulo; best in Caldeirão, Gerês,
  Montesinho and Arga (67% to 73%).
- Recall by type (`net` / trees): medium shrubs 65% / 71%, high shrubs
  52% / 44%, forest with vertical continuity 47% / 49%, grass 32% / 23%,
  forest with understory clear of the crowns 28% / 26%, forest without
  understory 15% / 10%, low shrubs 13% / 7%. The types decided by the lowest
  strata are the weak ones, where the Portuguese point clouds are weakest too.

Most errors fall between neighbouring types. Share of the LiDAR type (rows)
given each predicted type (columns), all 492,681 cells pooled, `net`:

| LiDAR \ predicted | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 grass | **37** | 2 | 39 | 19 | 1 | 1 | 1 |
| 2 low shrubs | 21 | **21** | 50 | 8 | 0 | 1 | 0 |
| 3 medium shrubs | 8 | 2 | **70** | 17 | 0 | 2 | 1 |
| 4 high shrubs | 7 | 0 | 32 | **55** | 1 | 1 | 4 |
| 5 forest, no understory | 4 | 0 | 6 | 19 | **30** | 17 | 24 |
| 6 forest, understory clear of crowns | 1 | 0 | 11 | 6 | 5 | **41** | 35 |
| 7 forest, vertical continuity | 1 | 0 | 7 | 13 | 4 | 17 | **58** |

The same predictions read in fewer classes (the classifier is not retrained):

| Classes | Embeddings, `net`: cells right / mean recall | Trees | Via structure types | Most common class |
| --- | --- | --- | --- | --- |
| Seven fuel types | 57% / 38% | 58% / 35% | 46% / 29% | 42% / 16% |
| Grass, shrubs, forest without ladder (5, 6), forest with ladder (7) | 75% / 52% | 76% / 50% | 72% / 41% | 68% / 28% |
| Grass, shrubs, forest | 80% / 65% | 81% / 61% | 79% / 56% | 68% / 36% |

- In four classes the map is right in three cells of four (55% to 88% by
  landscape), but shrubs are 68% of the cells, so the gain over always saying
  "shrubs" is 7 to 8 points. The gain is in the minority classes: mean
  recall 52% against 28%. Shrubs are recognised (87%), forest with a fuel
  ladder half the time (47%), forest without one and grass a third of the
  time (38%, 32%); grass is mostly taken for shrubs.
- The structure types already separate shrubs from forest nearly as well
  (79% against 80% in three classes); what the embeddings add is grass and the
  forest without a ladder, which the structure types never give.

Counted with the ground returns (`--reading all`) the same test gives 86% of
cells right with trees, against 74% for the most common type. That
reading calls three quarters of the cells grass, and the model mainly
separates grass from forest without understory; the shrub and other forest
types are almost never right (2% to 19%). The higher score reflects the
easier classes, not a better map.

Reproduce (reconstructed: the command lines of these runs were not kept;
`--laz-root` holds one folder of LAS/LAZ tiles per landscape, named as the
landscape, which only the 25 Portuguese landscapes have):

```bash
sfe data fuels --laz-root <folder of the point clouds>
sfe evaluate fuels --models net,trees
sfe evaluate fuels --models trees --reading all
```

## What explains where the model is right

> Pending rerun (R3): computed before B23 (the folds trained on 1 km blocks that touch a held-out block); expected small changes, direction unknown.

> Pending rerun (R3): computed before B3 (the distance to the training data was measured on the embeddings and the origin predictors together); the "Distance to training data" rows, its Spearman correlations and the attribution figure will measure it in the embedding space only; direction unknown.

> Pending rerun (R3): computed before B25 (the common model's origin density of each panel landscape was its own median returns per m²); every row and the attribution figure; direction unknown.

> Pending rerun (R3): computed before B26 (the run loads in single precision, which fitted the structure types in single precision and gave some cells another type than the float64 runs); the "Type right" columns; expected small changes, sign unknown.

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the errors this section explains to move with the targets of the 25 panel landscapes; the pools keep the published models until F29.

> Pending rerun (R3): computed before F50 (#89: the five folds dealt landscapes, so nearby Canary landscapes fell in different folds); expected small changes from folds that deal clusters of landscapes closer than 5 km, direction unknown.

The common model (Portuguese and Spanish pools with origin predictors)
predicted the 37 panel landscapes. Errors were averaged over 1 km blocks
(1,108 blocks of at least 200 cells) and related to five groups of
covariates: the vegetation the LiDAR measured, climate (CHELSA 1981–2010),
topsoil (SoilGrids), terrain, and distance to the training data in embedding
space. R² of a tree model on each group, folds by landscape
(`outputs/attribution`):

| Predictors | Height error, all regions | Type right, all regions | Height error, mainland | Type right, mainland |
| --- | --- | --- | --- | --- |
| Vegetation alone | 0.74 | 0.53 | 0.46 | 0.33 |
| Soil alone | 0.49 | 0.21 | 0.04 | −0.33 |
| Terrain alone | 0.27 | 0.11 | −0.51 | −0.17 |
| Climate alone | −0.04 | −0.07 | −0.21 | −0.32 |
| Distance to training data alone | −0.09 | 0.06 | −0.17 | −0.15 |
| All | 0.82 | 0.67 | 0.45 | 0.46 |
| All but vegetation | 0.63 | 0.40 | −0.10 | 0.12 |
| All but climate | 0.81 | 0.59 | 0.47 | 0.37 |

![Attribution](figures/attribution.png)

- **Vegetation explains most of it.** Errors are largest where the canopy is
  tall and dense (Spearman 0.81 between block height error and LiDAR height)
  and smallest in low open land. Part of this is scale: height errors grow
  with height.
- **Climate alone predicts nothing in a new landscape, but adds to the
  vegetation for structure type**: removing it costs 7 points of R² (all
  regions) and 9 (mainland). Its effect is conditional, not a simple
  gradient.
- Soil looks strong across all regions only because it separates the Canary
  Islands (less sandy, more organic topsoil), where the model is worst, from
  the mainland; on the mainland
  it explains nothing.
- Distance to the training data correlates with error (Spearman 0.29 to
  0.39) but adds nothing once vegetation is known.

**Relative errors** (block error divided by the block's mean LiDAR height,
floor 2 m, or cover, floor 0.1) reverse the direction but not the ranking.
These were computed after the run, from its `blocks.csv`, by a script that
was not kept; `sfe evaluate attribution` now writes the two relative
responses (`rel_err_height`, `rel_err_cover`) into `summary.txt` with the
others:

| Predictors | Relative height error, all regions | Relative cover error, all regions | Relative height error, mainland | Relative cover error, mainland |
| --- | --- | --- | --- | --- |
| Vegetation alone | 0.32 | 0.48 | 0.18 | 0.54 |
| All | 0.49 | 0.63 | 0.49 | 0.65 |
| All but vegetation | 0.10 | 0.05 | −0.34 | −0.32 |
| All but climate | 0.48 | 0.55 | 0.53 | 0.61 |
| All but soil | 0.47 | 0.62 | 0.33 | 0.64 |

- Relative errors are largest in low, open vegetation (Spearman −0.59
  with height, −0.66 with cover), where there is little to measure, and in
  the Canary Islands (0.50 of the block height, against 0.39 in Portugal and
  0.24 in Spain).
- Vegetation is still the group without which nothing is explained.
- Relative errors are higher where it is warmer and drier (Spearman 0.37
  with temperature, −0.28 with precipitation). Climate adds 8 points for
  relative cover error across all regions; soil adds 15 points for relative
  height error on the mainland. Neither predicts anything alone in a new
  landscape: both act through the vegetation.

Reproduce (transcribed from the run script; `sfe data covariates` on the 37
panel landscapes first):

```bash
sfe evaluate attribution --registry configs/landscapes.yaml --registry configs/landscapes_spain.yaml \
    --registry configs/landscapes_canarias.yaml --registry configs/landscapes_pool.yaml \
    --registry configs/landscapes_pool_cyl.yaml --registry configs/landscapes_pool_navarra.yaml \
    --registry configs/landscapes_pool_catalunya.yaml --registry configs/landscapes_pool_euskadi.yaml \
    --output outputs/attribution
sfe figures attribution --run outputs/attribution --output docs/figures/attribution.png
```

## What did not work

> Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the 46% of a model trained on one landscape to move, in a direction not known.

- **A reliability mask.** In the exploratory phase, distance to the training
  data in embedding space did not predict error. It is not in the package.
- **Training on one landscape.** Cover error 0.18 to 0.20 and structure type
  about 46% exact in an unseen landscape. Several landscapes are needed.
- **Height of tall stands.** See the height-class table.
- **Shrub layer under forest.** See above.

## A map without LiDAR

The map command was run on a 9 × 8 km box in Madeira, which has no open
LiDAR, with a model trained on the 17 Portuguese landscapes of the time
(commit `9caacba`). Both embeddings cover the island; 157 of 47,561 cells
had no value.

This shows the tool runs outside the training region. It does not show the
map is right, and the Canary Islands result says it is probably wrong: a
model trained on Portugal under-predicted cover and height badly in laurel
forest. The map was made with such a model and was withdrawn (commit
`2b8a64e`); it is not shown and should not be used. The box, year, model
and CRS of the run were not recorded.
