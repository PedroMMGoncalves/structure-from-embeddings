# Landscapes from other LiDAR surveys

`sfe data build` downloads the Portuguese national survey by itself. Two
further sources let it use any other survey:

| `source` | Use it for | What you provide |
| --- | --- | --- |
| `index` | A portal that publishes direct links to its tiles | The URL of the link list and the CRS of the tiles |
| `local` | Files you downloaded yourself | A folder of LAS/LAZ files and their CRS |

The toolbox and `sfe data plan` know the same sources as entries of the
provider registry: the Portuguese national survey, the Spanish regional
surveys below, and folders of your own point clouds registered with
`sfe data providers add-local` (toolbox tool 1.3). See
[PROVIDERS.md](PROVIDERS.md).

## Spain

### Castilla y León: scripted

The regional portal publishes the second national coverage (PNOA, flown
2017–2021, CC BY) as a plain list of direct links, with no login or challenge:
<https://open.scayle.es/dataset/lidar-pnoa>. Tiles are 2 × 2 km in ETRS89 /
UTM zone 30N (`EPSG:25830`), with the corner coordinates and the flight year
in the file name. At the time of writing the SE, SW and NE quadrants are
served; links to the CE and NW quadrants are listed but refused.

`configs/landscapes_spain.yaml` registers four landscapes there:

```bash
sfe data build --registry configs/landscapes_spain.yaml
sfe evaluate structure --registry configs/landscapes.yaml --registry configs/landscapes_spain.yaml \
    --experiments transfer --output outputs/spain
```

The Spanish landscapes are flagged `test_only` in their registry. The
`transfer` experiment trains on every landscape that is not test-only (here
all of Portugal) and predicts each test-only landscape; `features`,
`reliability`, `classes`, `calibration` and `scaling` score them too
([METHOD.md](METHOD.md)).
Test-only landscapes never train anything, and they do not change the
structure types or any score of the other landscapes.

A landscape is about 12 tiles of 300 MB. They are deleted after a successful
build unless `--keep-point-clouds` is given.

### The national download centre: by hand

The national centre (centrodedescargas.cnig.es) holds the third coverage
(2022–2025), including the Canary Islands, which matter because Madeira has
no open LiDAR. It authorises each file through a reCAPTCHA check. That is a
deliberate barrier to scripted access, so this package does not script it.
To use those tiles:

1. Choose a box of about 5 × 5 km.
2. In the download centre open *LiDAR 3ª cobertura*, select the 1 × 1 km
   tiles covering the box and download them into one folder.
3. Find the CRS of the files. In the Canary Islands it is REGCAN95 / UTM
   zone 28N, `EPSG:4083`.
4. Register the landscape, from the command line, the ArcGIS tool 1.3 Add
   Local Point Clouds, or by hand in the registry:

   ```bash
   sfe data add gomera --year 2023 --laz-dir D:/lidar/gomera --test-only
   ```

   The box and the CRS are read from the files; give `--crs` when the files do
   not record it. The registry entry it writes looks like this:

   ```yaml
   gomera: {label: La Gomera, year: 2023, bbox: [-17.28, 28.10, -17.23, 28.145],
            source: local, laz_dir: D:/lidar/gomera, crs: "EPSG:4083", test_only: true}
   ```

5. `sfe data build gomera`. The files in `laz_dir` are never modified.

### Other regions with scripted access

Checked in November 2026; only the national centre needs a browser.

| Region | Survey | Density | Tiles | Access | Tile list |
| --- | --- | --- | --- | --- | --- |
| Navarra | Regional, 2024 | about 10 points/m² | 1 km, `EPSG:25830`, ellipsoidal heights | Open HTTP folder, CC BY 4.0 | `configs/indexes/navarra_2024.txt` |
| Catalunya (ICGC) | Regional v3, 2021–2023 | about 20 points/m² | 1 km, `EPSG:25831`, named by the lower-left corner | Open HTTP folders, CC BY 4.0 | `configs/indexes/catalunya_2021_2023.txt` |
| País Vasco (geoEuskadi) | Regional, 2017 | about 3 points/m² | 500 m, named in hectometres | Anonymous FTP | `configs/indexes/euskadi_2017.txt` |

The ICGC names give the campaign (2021–2023), not the flight year. The
sampler reads the year of each box from the GPS time of its centre tile and
writes it to the registry. Heights above ground do not depend on whether the
survey's heights are ellipsoidal or orthometric. The Comunitat Valenciana
also lists its tiles (2015–2017), but at 0.5 to 1 point/m² they are too
sparse for the shrub layer. Andalucía (REDIAM) offers its tiles through a web
interface only.

These tile lists feed the random pool of the scaling test:

```bash
sfe data sample --region navarra --n 50 --output configs/landscapes_pool_navarra.yaml \
    --registry configs/landscapes.yaml --registry configs/landscapes_pool.yaml
```

A registry that exists is never overwritten without `--force`: a pool is a
fixed draw, and a new draw depends on live services, so it would not
reproduce the old one. The pools and their seeds are listed in
[DATA.md](DATA.md#registries).

## Registry fields

| Field | Meaning |
| --- | --- |
| `source` | `dgt` (default), `index` or `local` |
| `laz_index` | URL or path of the link list, for `index` |
| `tile_km` | Side of the tiles in that list, default 2 |
| `laz_dir` | Folder of LAS/LAZ files, for `local` |
| `crs` | Projected CRS of the point cloud, in metres. The analysis grid uses it. |
| `year` | Flight year; the embeddings are read for that year |
| `min_returns` | Returns a cell needs to be scored. Default 2000; lower it for sparse surveys. |
| `test_only` | `true` for a landscape that must never train a model |
| `pool` | `true` for a randomly drawn landscape that trains the scaling test only |

## What differs from the Portuguese path

- **The grid is that of the box.** Terrain and surface are gridded from the
  points by the rule of the Portuguese path: terrain is the mean ground
  return per 2 m pixel, with gaps filled by linear interpolation across them,
  and the surface is the terrain plus the highest first return above the
  terrain interpolated bilinearly between pixel centres. The Portuguese path grids
  them on the grid of the survey's published models (whole tiles), whose
  values it does not use. A single high return (a bird, a power line
  classified as vegetation) raises the gridded surface where a filtered model
  would have removed it.

  > Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the explanation of the surface gap between the two paths to change: the documented Portuguese heights still come from the published surface.

- **Classification conventions differ between surveys.** Only classes 2 to 5
  (ground and vegetation) are used. A survey that leaves vegetation
  unclassified, or files it elsewhere, will give wrong cover and heights.
  Check the class counts of one tile before trusting a build.
- **Point density differs.** Cover, from the first-return counts, is robust
  to this. Canopy height is less so: the highest first return of a 2 m pixel
  sits lower below the canopy top when pulses are sparse (thinning real tiles
  to 0.5 to 1 pulse per m² lowered forest height by 1.2 to 2.6 m), and the
  share of pixels with a first return (`first_return_fraction`) falls. Layer
  densities are not robust, so the shrub layer should not be compared between
  surveys.
- **The embedding year differs.** A 2018 flight is matched with 2018
  embeddings; the Portuguese landscapes use 2024 or 2025.
- **The land-cover experiment does not apply.** COS covers mainland Portugal
  only.

A transfer score to another survey therefore mixes two things: how well the
model transfers, and how comparably the two surveys measure the target. A
poor score does not by itself say which.
