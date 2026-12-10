# How good the maps are

[User guide](Home.md) · previous: [The outputs](Outputs.md) · next: [Messages and their fixes](Troubleshooting.md)

## How a model is tested

A model is tested on landscapes it did not see. Each training landscape in
turn is left out; a model of the same family and settings is trained on the
others, without their cells within 500 m of the landscape left out; and the
landscape is predicted and compared with its own LiDAR. The test therefore
estimates the error in a new place that resembles the training landscapes.
It needs at least 3 landscapes; with fewer than 8 the ranges are wide.

The test gives a range over landscapes, written on the card and on every
sheet, for example "height RMSE 3.6-6.6 m". The spread between landscapes
is larger than the uncertainty within one landscape.

## How to read the scores

| Score | Meaning |
| --- | --- |
| RMSE | the typical gap between the predicted and the LiDAR value of a cell (root-mean-square error); lower is better. A height RMSE of 3 m means that a 12 m stand is typically predicted at about 9 or 15 m |
| Bias | the mean of prediction minus LiDAR; positive when the model over-predicts |
| R² | the share of the variation between cells that the model reproduces. It depends on how varied the test landscape is: a uniform landscape can have a small error and a negative R² |
| Agreement | the share of cells in the same class as the LiDAR class |
| Recall of a group | of the cells that LiDAR puts in the group, the share the map also puts there |
| Precision of a group | of the cells the map puts in the group, the share that LiDAR also puts there |

Recall and precision matter for the hazard map because the groups are not
equally common: a high overall agreement can hide a rare group that is
mostly missed.

## The documented results

The research behind the package tested the approach in mainland Portugal and
on landscapes in Spain and the Canary Islands that never trained
([RESULTS.md](../RESULTS.md#summary)). Two models matter for a reader of
this page:

- the **embeddings model**: a network on the embeddings of the survey year
  alone. It is the closest of the documented rows to what
  `sfe map train` fits;
- the **retained model** of the research: a network that also reads the
  embeddings of every year up to the survey year, the forest type, the
  neighbouring embeddings, the fire history before the survey and the
  terrain, trained with landscapes drawn where the group 4 forest types are
  common.

Both were tested on 100 landscapes held out of every training and every
choice (forest cells):

| Measure | Embeddings model | Retained model |
| --- | --- | --- |
| Cells in the hazard group their LiDAR gives (agreement) | 88.0% | 90.8% |
| Group 4 cells found (recall) | 38.9% | 63.0% |
| Cells mapped as group 4 that are group 4 (precision) | 39.0% | 48.4% |
| Canopy height error (m) | 2.85 | 2.13 |

On the 25 panel landscapes, held out by folds, the retained model places
92.4% of the forest cells in their group and finds 61.6% of the group 4
cells; a network given a Sentinel-2 summary and a global canopy height map
in place of the embeddings places 87.1% and finds 21.8%, with a height error
of 3.43 m against 2.26 m.

Group 4, the closed and low stands of maritime pine, eucalypt and *Acacia*,
is the highest hazard group, less than 1% of the forest cells, and the one
the maps reproduce least well: with the retained model about two in five of
its cells are missed and about half of the cells mapped as group 4 belong to
another group.

## The model of a map and the model of the research

`sfe map train` and tool 2.1 fit one of the model families that
`sfe map models` lists, on the embeddings of the flight year of each
landscape. The retained model of the research is fitted by the research
commands (`sfe evaluate hazard-heads`,
[HAZARD.md](../HAZARD.md#hazard-heads-rerunning-the-tables)) and is not one
of those families. Its rows above are therefore what the approach reaches,
not the test of a model trained with the toolbox.

The test that applies to a map is the unseen-landscape test of its own
model, on its card and on its sheet.

## Transfer to another region

A model applied outside the region of its training landscapes is in
transfer. Trained in Portugal on the embeddings alone, the documented model
has a height error of 4.5 m in Castilla y León (4 landscapes), 4.3 m in
Navarra (50) and 5.2 m in the Canary Islands (8), against 2.9 m in held-out
Portuguese landscapes, and places 89%, 87% and 82% of the cells in their
structure class. The error grows with the distance of the vegetation from
that of the training landscapes: least in the Iberian forests on another
survey, most in the laurel forest and pine of the Canary Islands. An earlier
experiment showed that adding local landscapes to the training removes most
of that loss
([RESULTS.md](../RESULTS.md#transfer-to-the-canary-islands-and-its-repair)).

The practical consequence is the design of the workflow: the landscapes are
proposed inside the study area, so that the model is calibrated on the
vegetation it maps. A map for vegetation unlike the training landscapes
needs local LiDAR in training.

## Limits to keep in mind

Every score is agreement with LiDAR, not accuracy in the field, and a test
on held-out landscapes is not a map accuracy from a probability sample.
Height is pulled toward the middle: low vegetation is over-predicted and
tall stands are under-predicted. The hazard map is checked nowhere at the
place it covers; the link from a group to fire behaviour rests on the
simulations of Fernandes (2009) under one weather scenario, and the hazard
rules were derived from Portuguese forest types. The forest type is held at
the forest layer, so a change of species is not tracked.

The full list, with numbers, is [SCIENTIFIC_LIMITS.md](../SCIENTIFIC_LIMITS.md).
