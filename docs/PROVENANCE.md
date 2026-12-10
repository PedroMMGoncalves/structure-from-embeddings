# Provenance

Every command that writes results records what it did in a machine-readable
JSON manifest, and every figure records the package and the command that drew
it in its PNG metadata.

## Which commands write a manifest

| Command | Manifest |
| --- | --- |
| `sfe evaluate structure`, `update`, `hazard`, `trajectory`, `spatial`, `attribution`, `fuels` | `manifest.json` in the output folder |
| `sfe map train`, `predict`, `train-update`, `update`, `hazard` | `<output stem>.manifest.json` beside the file the command writes (`models/trees.joblib`: `models/trees.manifest.json`; `maps/box.tif`: `maps/box.manifest.json`) |
| `sfe data download-dgt` | `manifest.json` in the download folder; none on a `--dry-run` |

The evaluate and map commands run inside
`structure_from_embeddings.base.runs.open_run`, which creates the folder,
registers and hashes every file the run writes and every input it names, and
writes the manifest when the run ends. `sfe data download-dgt` writes its
own manifest with the same fields.

The data commands (`sfe data build` and the side tables) write no manifest:
their tables are hashed as inputs by the evaluations that read them.
`sfe figures` writes no manifest either; each PNG carries its own record
(below).

## Fields

`structure_from_embeddings.base.manifest.write_manifest` writes the manifest
(`schema_version = "1"`). Required fields, checked by `validate_manifest`
(`MANIFEST_REQUIRED_FIELDS`, tested in `tests/base/test_manifest.py`):

| Field | Content |
| --- | --- |
| `schema_version`, `run_id`, `created_utc` | the schema, `<UTC time>-<8 hex digits>` and the UTC timestamp |
| `command` | the command path, for example `sfe evaluate structure` |
| `arguments` | every parsed option, as given |
| `config` | the choices of the run: landscapes, experiments, models, caps, folds, targets, years, the box and year of a map, the model file; sensitive keys (password, token, secret, credential, API key) redacted |
| `config_sha256` | SHA-256 of the redacted `config` as sorted compact JSON |
| `git_commit` | the commit of the checkout that holds the package, or `null` when it is not in one |
| `environment` | Python, the platform and the versions of numpy, pandas, scipy, scikit-learn, structure-from-embeddings, joblib, pyarrow, rasterio, geopandas, torch, geotessera and matplotlib (`null` when not installed) |
| `inputs` | SHA-256 of every input the run names: the tables an evaluation read, the main table of each landscape keyed by its name (pool landscapes included) and each side table keyed `<name>/<table>` (`baselines`, `features`, `reference`), the COS map of the land-cover branch as `cos`, and the `--cells` file of `sfe evaluate hazard` |
| `outputs` | SHA-256 of every file the run wrote, keyed by name |
| `seeds` | the random seeds the command used, read from the functions and constants that draw (folds, training samples, bootstraps, the networks, the typology), by name |
| `warnings` | for the `sfe evaluate` commands except `evaluate hazard`, `LiDAR-derived targets; no field validation`; on failure also the exception |
| `status` | `success`, `partial` (a download with failed or missing tiles) or `error` |

Optional fields that `open_run` adds to a manifest written on success:

| Field | Content |
| --- | --- |
| `package_version` | the version of structure-from-embeddings |
| `git_dirty` | whether the checkout had uncommitted changes to tracked files (`null` outside a checkout) |
| `argv` | the command line |
| `routing` | the models the run fitted: `sfe evaluate structure` records the models of each experiment and of its maps, the other commands `{"model": <kind>}` (`{"models": [...]}` for `evaluate fuels`); empty for `evaluate spatial` and for a map made from a model file |
| `parameters` | fixed design values the run used: block size and buffer, bootstrap repetitions, folds, caps, workers, single precision, the cover and height cuts of the hazard tests, the cover group of each structure type in the `classes` and `scaling` experiments (`cover_group_of_type`), the landscapes that define the structure types of `sfe evaluate structure` (`type_reference`), the clusters of nearby landscapes that the update, trajectory and hazard tests hold out or resample together (`cluster_km`, `clusters`) |
| `duration_seconds` | the wall time of the run |

`git_commit` and `git_dirty` come from `git -C <package directory>`, with a
2 s timeout.

## Errors

The arguments are checked before the run opens, so a rejected request leaves
nothing behind: an unknown experiment, `--save-cells` without a held-out
experiment, an unknown `--test` of `sfe evaluate hazard`, a malformed `--bbox`
of `sfe map predict`, hazard cuts out of range. An error found after the run
opens (pairs that are missing, a model file of an earlier format, a year
before the survey, a structure map in another CRS than the COS map) leaves an
error manifest instead: `status = "error"`, no output hashes, and the
exception type and message in `extra` and in `warnings`. The command exits 2
for a configuration error and 3 for a data error ([CLI.md](CLI.md)).

## The record beside a map

A map of `sfe map predict`, `update` or `hazard` has a sidecar,
`<stem>.json`, beside its GeoTIFF: what the map sheet, the toolbox and a
reader take the product's facts from. Its `area` names the study area:

| Key | Content |
| --- | --- |
| `area.path`, `area.layer` | the polygon file and layer the map was made from; for a map of the toolbox, the export of the features in use in the run folder (`<output stem>_run/aoi.gpkg`), which is gone once that folder is deleted |
| `area.name` | the area's name as the user wrote it, present when the file records one that differs from the layer name: the identifier of a GeoPackage layer, where the toolbox keeps the user's layer name ("Serra da Lousã" for the table `Serra_da_Lousã`); titles and sheets show it |

Two keys look alike and are not the same:

| Key | Content |
| --- | --- |
| `warning` | the standing caveat of the product's kind, the same text in every record of that kind: a structure map is predicted from embeddings and not validated where it is; a hazard map gives a structural potential under one scenario, not an observation |
| `warnings` | what this run found, if anything: thresholds outside the tested ranges, forest-type values without a mapping (class 0), no cell on a forest polygon |

The numbered `limits` are the lines of the sheet's limits box and of the
`LIMITS_<n>` tags of the GeoTIFF.

## Figures

Every figure is a PNG written at 300 dpi by
`structure_from_embeddings.figures.style.save`, with two text chunks in its
metadata: `Software` (`structure-from-embeddings <version>`) and `Source`
(the command that drew it, for example `sfe evaluate structure` or
`sfe figures curve`).

## The run log

The run log of earlier versions (`provenance.logged_run`, a decorator that
wrote one function call as `runlog_<function>_<id>.json`, and its `RunLog`)
was removed in 0.3.0: no command used it. The manifest is the one record of a
run.

## Attribution

The redaction of sensitive keys and the JSON-safe serialisation of arguments
in the manifest are adapted from the Apache-2.0
[mpm-toolbox](https://github.com/PedroMMGoncalves/mpm-toolbox). See `NOTICE` and
`docs/CREDITS.md`.
