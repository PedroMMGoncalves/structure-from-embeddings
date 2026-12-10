# The outputs

[User guide](Home.md) · previous: [Updating an old LiDAR map](Updating-an-old-LiDAR-map.md) · next: [How good the maps are](Map-quality.md)

## Where things are written

With the defaults of the toolbox, the workspace holds:

| Folder or file | Content |
| --- | --- |
| `plans/` | the plans of 1.1 (`<layer>_plan.gpkg`) |
| `proposals/` | the proposed landscapes of 1.2 (`<layer>_proposed.gpkg`) |
| `providers/` | user provider entries and the footprints of local point clouds |
| `lidar/<provider>/<survey>/` | downloaded point clouds, shared by every landscape, with `index.jsonl` |
| `landscapes.yaml` | the landscape registry of the workspace |
| `landscapes/<name>/` | one folder per built landscape |
| `models/` | model folders (`<family>_<date>.sfemodel`) |
| `mappings/` | forest-type mapping tables |
| `maps/` | structure and hazard rasters, their records and sheets |
| `cache/` | embeddings read for maps, provider indexes, the lists of the toolbox dialogs |

On the command line the same files go wherever `--output`, `--registry` and
`--data-root` say.

## A built landscape

The folder of a built landscape holds `table_40m.csv` (one row per 40 m
cell: identifiers, the LiDAR targets and the embeddings of the flight
year), `build.json` (the record of the build: provider, survey, tiles and
their sha256, year, points, cells, the gridding rule) and the kept
products: the 2 m terrain and surface (`mdt_2m.tif`, `mds_2m.tif`), rasters
of returns, intensity and 1 m height, the extraction of the 10 m cells and
the embeddings at 10 m.

The columns of the table and the kept products are described in
[DATA.md](../DATA.md). The LiDAR targets are defined in
[METHOD.md](../METHOD.md): cover is the share of first returns above 2 m, and
height is the 95th percentile of the canopy height over the cell.

## A model folder

A model folder holds `model.json`, the estimator, `typology.json`,
`test.json` (when tested), the card (`card.md`, `card.json`) and a manifest.
The card summarises the family and how it was chosen, the training
landscapes and cells, the typology, and the ranges of the test or
"untested".

## The structure raster

A GeoTIFF with 40 m cells and four named bands:

| Band | Content | Unit or range |
| --- | --- | --- |
| `cover` | canopy cover: share of the cell under vegetation above 2 m | 0 to 1 |
| `height` | canopy height | m |
| `shrub` | density of the vegetation between 0.5 and 2 m, under any canopy | dimensionless density |
| `stype` | structure type | one of the six types of the model's typology |

Beside it: `<name>_types.tif`, the types with their colours and names;
`<name>.json`, the record; and `<name>.manifest.json`. Cells outside the
study area, or without embeddings, are no data. The meaning of each
structure type (its mean height and cover) is in the record, because the
types belong to the model: two models trained with typology `own` have
different types. The shrub layer transfers unevenly to unseen landscapes
and is not a dependable output
([SCIENTIFIC_LIMITS.md](../SCIENTIFIC_LIMITS.md), item 5).

## The hazard raster

A one-band GeoTIFF with a colour table and the class names in its tags:

| Value | Class |
| ---: | --- |
| 0 | not assessed: the forest-type value of the cell is not mapped to a hazard type |
| 1 | hazard group 1 (lowest) |
| 2 | hazard group 2 |
| 3 | hazard group 3 |
| 4 | hazard group 4 (highest) |
| 255 | no data: no structure value, or no forest polygon |

Beside it: `<name>.json`, the record with the thresholds, the forest layer,
field and table, the number of cells of each class and the limits; and
`<name>.manifest.json`.

## The map sheet

![The sheet of a structural fire hazard map](../figures/toolbox_hazard_sheet.png)

The sheet is one A4 landscape page, as PDF and PNG. It is drawn from the
records of the product, so it states nothing that the records do not hold.
Its parts:

- **The map**: the hazard classes (or the structure types) with the study
  area, a scale bar and a north arrow.
- **The legend**: each class with its area in hectares and as a percentage.
- **The inputs** of the map.
- **The limits**: the numbered limits of the product. For a hazard map
  these state that the map is predicted from satellite embeddings and not
  validated in the field; that structural fire hazard is a potential under
  one fire scenario and not the probability of fire; that it is not an
  official hazard map; the unseen-landscape test of the model (the number
  of landscapes and the ranges of the height and cover RMSE), or that the
  model has no test; and where the forest types come from.
- **The sources**: the data sources with their licences, as the records
  state them.

The limits box belongs to the map: a map passed on without its sheet or
record loses the statement of what it is.

## Records and provenance

Every command that writes a model or a map also writes a manifest: the
command and its arguments, the hashes of its inputs and outputs, the seeds,
the package version and the git commit. Every map has a record
(`<name>.json`) with its inputs, its standing caveat (`warning`), what the
run found (`warnings`) and its numbered `limits`, which are repeated in the
tags of the GeoTIFF. The fields are described in
[PROVENANCE.md](../PROVENANCE.md).
