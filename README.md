# structure-from-embeddings

[![CI](https://github.com/PedroMMGoncalves/structure-from-embeddings/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/PedroMMGoncalves/structure-from-embeddings/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/PedroMMGoncalves/structure-from-embeddings?sort=semver)](https://github.com/PedroMMGoncalves/structure-from-embeddings/releases)
[![Python 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Linux | Windows](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-555555)](.github/workflows/ci.yml)
[![ArcGIS Pro toolbox](https://img.shields.io/badge/ArcGIS%20Pro-toolbox-2C7AC3)](docs/TOOLBOX_QUICKSTART.md)
[![Licence: GPL-3.0-or-later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange)](CHANGELOG.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25070547.svg)](https://doi.org/10.5281/zenodo.25070547)

**Canopy structure and structural fire hazard maps of any study area and year, from frozen satellite
embeddings and a model calibrated on airborne LiDAR.**

Given a polygon and a year, the package maps canopy cover, canopy height, the shrub layer and six
structure types on 40 m cells, and from them the structural fire hazard groups of Fernandes (2009).
Each map comes with a one-page sheet that states its inputs, the test of its model on landscapes the
model never saw, its limits and its sources. The study area needs no LiDAR of its own: LiDAR is needed
only for the landscapes the model learns from, which the package finds with the providers that
publish it, downloads and grids.

![Structural fire hazard of Serra do Caramulo, a landscape not used in training: (A) predicted from satellite embeddings, (B) derived from airborne LiDAR, (C) their differences](docs/figures/map_sheet_caramulo.png)

*Serra do Caramulo, a landscape the model never saw: structural fire hazard predicted from the embeddings (A),
derived from airborne LiDAR (B), and the cells where they differ (C).*

> [!IMPORTANT]
> The maps are predictions. There is **no field validation**: every score is agreement with airborne
> LiDAR. Structural fire hazard is the intrinsic potential of the vegetation structure under one fire
> scenario; it is not the probability of fire, not fire danger and not an official map. Read
> [docs/SCIENTIFIC_LIMITS.md](docs/SCIENTIFIC_LIMITS.md) before using a number.

## How it works

```mermaid
flowchart LR
    L["Airborne LiDAR<br/>training landscapes"] --> T["Targets per 40 m cell<br/>cover, height, layers"]
    E["Satellite embeddings<br/>AlphaEarth (64), TESSERA (128)<br/>yearly, 2017 to 2025"] --> M["Model<br/>trained on the targets"]
    T --> M
    M --> U["Unseen-landscape test<br/>recorded with the model"]
    M --> S["Structure map<br/>of the study area and year"]
    F["Forest types<br/>any polygon layer"] --> H["Structural fire hazard<br/>groups 1 to 4"]
    S --> H
    H --> P["One-page sheet<br/>inputs, test, limits, sources"]
```

1. **Targets.** Point clouds of the training landscapes are gridded into 40 m cells: canopy cover (share
   of the 2 m canopy-height pixels above 2 m), height (their 95th percentile) and the returns in six
   height layers.
2. **Predictors.** The annual embeddings of AlphaEarth Foundations and TESSERA (2017 to 2025), averaged
   over each cell; the package processes no satellite image itself.
3. **Model.** One of a registry of model families (ridge, gradient-boosted trees, neural networks, ...),
   chosen by the user or automatically.
4. **Test.** Each model is scored on whole landscapes left out of its training, and the scores travel
   with the model to every map it makes.
5. **Hazard.** The groups of Fernandes (2009) from the predicted cover and height and the forest type of
   each cell, through a table from the forest types of the user's layer to the hazard types.

The method is described in [docs/METHOD.md](docs/METHOD.md) and the hazard in
[docs/HAZARD.md](docs/HAZARD.md).

## Install

Two ways in, with the same commands underneath:

- **ArcGIS Pro.** The toolbox `shells/arcgis/structure-from-embeddings.pyt` holds fourteen numbered
  tools, in the order of a first map. `scripts\install.ps1` makes the package's own environment (Python
  3.13, with torch) under `%LOCALAPPDATA%\structure-from-embeddings`. Start with
  [docs/TOOLBOX_QUICKSTART.md](docs/TOOLBOX_QUICKSTART.md); every tool is described in
  [shells/arcgis/README.md](shells/arcgis/README.md).
- **Command line.** `sfe`, on Python 3.11 or newer:

  ```bash
  git clone https://github.com/PedroMMGoncalves/structure-from-embeddings.git
  cd structure-from-embeddings
  python -m pip install -e ".[all]"
  ```

  Each [release](https://github.com/PedroMMGoncalves/structure-from-embeddings/releases) also carries a wheel, installed with
  `python -m pip install "<wheel file>[all]"`.

<details>
<summary>Optional extras</summary>

The core install (`python -m pip install -e .`) holds numpy, pandas, scipy, scikit-learn, PyYAML,
Typer, pyarrow, joblib and shapely, and runs the experiments and the map commands on tables that
already exist. The extras add what the other steps need:

| Extra | Packages | Needed for |
| --- | --- | --- |
| `geo` | rasterio, geopandas, pyproj, pyogrio | rasters and vectors: building tables, GeoTIFF maps, `sfe map hazard` |
| `lidar` | laspy, lazrs | reading point clouds in `sfe data build` and `sfe data fuels` |
| `dgt` | requests | every download (LiDAR providers, Sentinel-2, the ETH height map, tile lists) |
| `figures` | matplotlib | map sheets and every figure |
| `alphaearth` | `geo` and gcsfs | AlphaEarth embeddings |
| `tessera` | geotessera | TESSERA embeddings (Python 3.12 or newer; on 3.11 the extra installs nothing) |
| `nn` | torch | the network models; install the CUDA build from download.pytorch.org for a GPU |
| `xgboost`, `lightgbm`, `tabm` | xgboost, lightgbm, tabm | the model families of the same names |
| `all` | `geo`, `lidar`, `dgt`, `figures`, `alphaearth`, `tessera` | the full pipeline |
| `dev` | pytest, ruff, mypy and stubs | the tests and checks |

A command that needs a missing package stops with exit code 2 and names the extra to install. The
[installation page](docs/wiki/Installation.md) of the user guide has the details.

</details>

## A first map

The path of the toolbox, as commands; [the command-line route](docs/wiki/Command-line-route.md)
explains each step.

```bash
sfe config set --workspace D:/sfe-workspace          # where landscapes, models and caches go
sfe data plan --aoi area.gpkg --output plan.gpkg     # which providers serve the area with LiDAR, and the years
sfe data propose --aoi area.gpkg --n 12 --output proposals.gpkg
sfe data add --aoi proposals.gpkg --registry D:/sfe-workspace/landscapes.yaml
sfe data build --registry D:/sfe-workspace/landscapes.yaml --data-root D:/sfe-workspace/landscapes
sfe map train --registry D:/sfe-workspace/landscapes.yaml --data-root D:/sfe-workspace/landscapes \
    --model auto --output D:/sfe-workspace/models/first.sfemodel
sfe map predict --aoi area.gpkg --year 2024 --model-file D:/sfe-workspace/models/first.sfemodel \
    --output maps/area_2024_structure.tif
sfe map forest-table --forest forest.gpkg --forest-field TYPE --output forest_types.csv   # then fill it
sfe map hazard --structure maps/area_2024_structure.tif --forest forest.gpkg --forest-field TYPE \
    --forest-table forest_types.csv --output maps/area_2024_hazard.tif
sfe figures map-sheet --map maps/area_2024_hazard.tif
```

**LiDAR providers.** The providers the package knows are entries of a registry
([docs/PROVIDERS.md](docs/PROVIDERS.md)). Automatic download is supported for mainland Portugal (the
national survey of the DGT); the entries of four Spanish regional surveys are experimental. Elsewhere,
point clouds on disk are registered as a local provider ([docs/LOCAL_LIDAR.md](docs/LOCAL_LIDAR.md)),
a survey published online is added as one YAML file, or a provider is requested in an issue. A
provider that needs an account takes it once, encrypted for the user, with `sfe config accounts set`
([docs/CONFIGURATION.md](docs/CONFIGURATION.md)); no credential is ever stored in the repository.

## Commands

| Group | Products (what the toolbox runs) | Research |
| --- | --- | --- |
| `sfe data` | `plan`, `propose`, `add`, `build`, `landscapes`, `years`, `providers` | `baselines`, `sample`, `features`, `yearly`, `covariates`, `fuels`, `reference`, `burned`, `download-dgt` |
| `sfe map` | `train`, `test`, `models`, `predict`, `forest-table`, `hazard`, `update` (with `train-update`) | |
| `sfe figures` | `map-sheet` | the figures of the results (`curve`, `layers`, `prediction`, ...) |
| `sfe evaluate` | | `structure`, `update`, `hazard`, `hazard-heads`, `trajectory`, `attribution`, `spatial`, `fuels` |
| `sfe config` | `set`, `check`, `accounts`, `init`, `show` | |

Every command, option, default and exit code is in [docs/CLI.md](docs/CLI.md), generated from the
command line itself.

## Results of the study

The package was built to answer one question: can a small model on frozen annual embeddings predict
LiDAR-measured canopy structure in a landscape it never saw, and does it beat the official land-cover
map? The study trained on landscapes of mainland Portugal; its results are one example of the use of
the package, not a model that ships with it.

| Retained model, forest cells of landscapes not used in training | Group 4 found | Group 4 precision | Agreement | Height RMSE (m) |
| --- | --- | --- | --- | --- |
| Confirmation: 100 landscapes not used in training or in any modelling choice, mean of 2 training runs | 0.630 (0.560–0.682) | 0.484 (0.440–0.528) | 0.908 (0.899–0.917) | 2.13 (1.98–2.28) |
| Panel: 25 landscapes in 5 groups, each predicted by a model trained without it, 1 training run | 0.616 (0.492–0.692) | 0.497 (0.386–0.566) | 0.924 (0.909–0.939) | 2.26 (1.96–2.56) |
| Panel, Sentinel-2 analogue (Sentinel-2 summary, ETH 2020 height, context) | 0.218 (0.144–0.281) | 0.260 (0.179–0.393) | 0.871 (0.848–0.894) | 3.43 (3.10–3.76) |

Group 4 is the highest structural hazard group (closed, low stands): "found" is the share of its
LiDAR cells predicted as group 4, and precision the share of the cells predicted as group 4 that are
group 4 in LiDAR. Agreement is the share of forest cells predicted in their LiDAR group. Brackets are
95% intervals from 2,000 bootstrap draws of whole landscapes. The map at the top is one landscape of the
panel.

The full record, in the order the experiments were run, is in [docs/RESULTS.md](docs/RESULTS.md); the
commands that reproduce each section are given under it.

## Documentation

| To | Read |
| --- | --- |
| make a first map, step by step | the [user guide](docs/wiki/Home.md) |
| use the ArcGIS Pro toolbox | [docs/TOOLBOX_QUICKSTART.md](docs/TOOLBOX_QUICKSTART.md), [shells/arcgis/README.md](shells/arcgis/README.md) |
| look up a command or an option | [docs/CLI.md](docs/CLI.md) |
| set the workspace, threads and accounts | [docs/CONFIGURATION.md](docs/CONFIGURATION.md) |
| add a LiDAR provider or own point clouds | [docs/PROVIDERS.md](docs/PROVIDERS.md), [docs/LOCAL_LIDAR.md](docs/LOCAL_LIDAR.md) |
| understand the method and the hazard groups | [docs/METHOD.md](docs/METHOD.md), [docs/HAZARD.md](docs/HAZARD.md) |
| read the data layout and the tables | [docs/DATA.md](docs/DATA.md) |
| trace a result to its inputs | [docs/PROVENANCE.md](docs/PROVENANCE.md) |
| know what the numbers do not say | [docs/SCIENTIFIC_LIMITS.md](docs/SCIENTIFIC_LIMITS.md) |
| credit the data sources | [docs/CREDITS.md](docs/CREDITS.md) |
| contribute | [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) |

Every command that writes results also writes a manifest (command, arguments, hashes of inputs and
outputs, seeds, package version and git commit), and every map a record of its inputs, limits and
sources, from which its sheet is drawn.

## Development

```bash
python -m pip install -e ".[all,dev]"
python -m pytest -q -m "not integration"
python -m ruff check src tests scripts
python -m mypy
```

The tests use synthetic data and need no network; tests that need an optional package are skipped
when it is not installed. CI runs them on Linux and Windows with Python 3.11 to 3.13 and the latest
release of every dependency, on every pull request and weekly. `requirements-lock.txt` lists the exact
package versions the results of the study were computed with.

## Questions and contributions

Problems, questions and requests for a new LiDAR provider go to the
[issues](https://github.com/PedroMMGoncalves/structure-from-embeddings/issues). How the code is laid out, the checks a change must pass and the
form of an issue are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use the package, cite release 0.4.0, archived on Zenodo as
[doi:10.5281/zenodo.25077326](https://doi.org/10.5281/zenodo.25077326), with the metadata in [CITATION.cff](CITATION.cff) (on GitHub:
"Cite this repository"), and cite the data sources a map lists on its sheet ([docs/CREDITS.md](docs/CREDITS.md)).

## Licence and attribution

structure-from-embeddings is free software under the GNU General Public License, version 3 or later
(GPL-3.0-or-later); see [LICENSE](LICENSE) and [NOTICE](NOTICE).

AlphaEarth access and part of the validation design are adapted from
[Soil@Int](https://github.com/PedroMMGoncalves/soil-int) (Apache-2.0). The DGT downloader is ported
from [lidar-terrain-arcgis-tools](https://github.com/PedroMMGoncalves/lidar-terrain-arcgis-tools)
(Tool 01, Copyright 2026 Pedro Gonçalves, GPL-3.0-or-later, DOI 10.5281/zenodo.20694266) and is
distributed under the same licence.

The package ships no point clouds, rasters or embeddings. The data it reads, their licences and the
attributions they require are listed in [docs/CREDITS.md](docs/CREDITS.md).
