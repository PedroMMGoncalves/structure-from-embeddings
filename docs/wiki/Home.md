# structure-from-embeddings: user guide

Canopy structure and structural fire hazard from frozen satellite embeddings
calibrated on airborne LiDAR.

These pages describe the package `structure_from_embeddings`, its command
line `sfe` and its ArcGIS Pro toolbox, from installation to a finished map.
Each page covers one topic and links to the reference documents, which hold
the detail; where a page and a reference document differ, the reference
document and the `--help` of the command are right.

![The sheet of a structural fire hazard map](../figures/toolbox_hazard_sheet.png)

## Where to start

| To | Read |
| --- | --- |
| understand what the maps are and what they are not | this page, then [How good the maps are](Map-quality.md) |
| make a first map in ArcGIS Pro | [Requirements and installation](Installation.md), [First configuration](Configuration.md), [A first map in ArcGIS Pro](ArcGIS-Pro-route.md) |
| make a first map on the command line | [Requirements and installation](Installation.md), [First configuration](Configuration.md), [A first map on the command line](Command-line-route.md) |
| use point clouds already on disk | [LiDAR providers and own point clouds](LiDAR-providers.md) |
| read a map, its sheet and its records | [The outputs](Outputs.md) |
| find the cause of a message | [Messages and their fixes](Troubleshooting.md), [Frequent questions](Frequent-questions.md) |

## What the package does

The package maps the vegetation structure of a study area for a chosen year,
and from it the structural fire hazard, on cells of 40 m.

**Inputs.** A polygon layer of the study area and a year. For a hazard map,
also a polygon layer of forest types that covers the area (a land-cover or
forest map with a field that names the type of each polygon).

**Outputs.** A structure raster with canopy cover, canopy height, the density
of the shrub layer and six structure types; a hazard raster with the four
structural fire hazard groups of Fernandes (2009); a one-page map sheet of
each map; and the records that state how each product was made.

**The idea.** Airborne LiDAR measures canopy cover and height directly, but
only where and when it was flown. Annual satellite embeddings (AlphaEarth,
TESSERA) exist for every place and for each year from 2017 to 2025. A small
model is calibrated on LiDAR landscapes, a few square kilometres each, to
predict the LiDAR-measured cover and height from the embeddings of the
flight year. The embeddings are frozen: no encoder is trained or fine-tuned.
The calibrated model then predicts the structure of any area and year from
the embeddings alone, and the hazard groups follow from predicted cover,
predicted height and the forest type by a fixed rule. The study area needs
no LiDAR of its own; LiDAR is needed only for the landscapes the model
learns from, which the tools find, download and grid from the providers
that publish it.

**What the package does not do.** The maps are predictions and are not
validated in the field: every score is agreement with airborne LiDAR.
Structural fire hazard is the intrinsic potential of the vegetation
structure under one simulated fire scenario; it is not the probability of
fire, not fire danger and not an official map. The package is not a fuel
model and simulates no fire behaviour. A model transfers poorly to
vegetation unlike its training landscapes. Read
[SCIENTIFIC_LIMITS.md](../SCIENTIFIC_LIMITS.md) before using a number.

**Two routes.** The same workflow runs from the ArcGIS Pro toolbox ([A first map in ArcGIS Pro](ArcGIS-Pro-route.md)) and from the command line ([A first map on the command line](Command-line-route.md)). The toolbox runs the commands of
the command line and adds nothing to them. The experiments behind the
documented results (`sfe evaluate ...`) run on the command line only and are
outside the scope of these pages; see [METHOD.md](../METHOD.md) and
[RESULTS.md](../RESULTS.md).

## The pages

**Start**

- [Concepts and vocabulary](Concepts.md): the terms used in every page: study area, landscape, provider, model folder, map sheet.
- [The structural fire hazard groups](Hazard-groups.md): the four groups, the forest types and the thresholds.
- [Requirements and installation](Installation.md): what is needed and the two ways to install.
- [First configuration](Configuration.md): the workspace, the threads and the accounts of the LiDAR providers.

**Make a map**

- [A first map in ArcGIS Pro](ArcGIS-Pro-route.md): the eight tools of a first hazard map, in order.
- [A first map on the command line](Command-line-route.md): the same workflow in ten commands, with run folders, cancel and resume.
- [LiDAR providers and own point clouds](LiDAR-providers.md): the providers the package knows, local point clouds, a new provider.
- [Updating an old LiDAR map](Updating-an-old-LiDAR-map.md): bringing the LiDAR map of a landscape forward to a later year.

**Read a map**

- [The outputs](Outputs.md): the workspace, the rasters and their bands, the map sheet, the records.
- [How good the maps are](Map-quality.md): how a model is tested, how to read the scores, the documented results, transfer, limits.

**Help**

- [Messages and their fixes](Troubleshooting.md): the messages of the tools, with cause and fix.
- [Frequent questions](Frequent-questions.md): short answers to the usual questions.
- [Glossary](Glossary.md): the remaining terms.
- [Data sources, licences and citation](Data-sources-and-citation.md): the licences of the data and how to cite the package.

## Reference documents

[CLI.md](../CLI.md) (every command and option), [the toolbox guide](../../shells/arcgis/README.md),
[TOOLBOX_QUICKSTART.md](../TOOLBOX_QUICKSTART.md), [CONFIGURATION.md](../CONFIGURATION.md),
[PROVIDERS.md](../PROVIDERS.md), [LOCAL_LIDAR.md](../LOCAL_LIDAR.md), [DATA.md](../DATA.md),
[METHOD.md](../METHOD.md), [HAZARD.md](../HAZARD.md), [RESULTS.md](../RESULTS.md),
[SCIENTIFIC_LIMITS.md](../SCIENTIFIC_LIMITS.md), [PROVENANCE.md](../PROVENANCE.md),
[CREDITS.md](../CREDITS.md).
