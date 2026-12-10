# DGT CDD download

`sfe data download-dgt` downloads DGT LiDAR/terrain tiles from the public DGT
Data Center (CDD). It is a Python port of **Tool 01, Download DGT Data** from
`lidar-terrain-arcgis-tools` (Copyright 2026 Pedro Gonçalves, GPL-3.0-or-later,
DOI 10.5281/zenodo.20694266). The port is distributed under the same licence as part of
structure-from-embeddings. See `NOTICE` and `docs/CREDITS.md`.

## Credentials

Credentials are looked up in layers, the first that holds a username and a
password wins, when the download logs in:

1. environment variables `DGT_CDD_USERNAME` / `DGT_CDD_PASSWORD`;
2. `<project>/config/local/credentials.toml` (gitignored);
3. user `%APPDATA%\structure-from-embeddings\credentials.toml` (Windows) or
   `$XDG_CONFIG_HOME/structure-from-embeddings/credentials.toml`.

[CONFIGURATION.md](CONFIGURATION.md) describes the folders and the names read
from before 0.3.0.

Create the templates with:

```powershell
sfe config init                 # user profile (recommended)
sfe config init --scope local   # project-local, gitignored
sfe config show                 # redacted source and paths
```

Fill only the `[dgt]` username/password in the credentials file. No credential
file is included in the repository.

## Command

```powershell
# Bounding box (WGS84) and two elevation products
sfe data download-dgt `
  --bbox -8.5,40.0,-8.4,40.1 `
  --collections MDT-2m,MDS-2m `
  --output dgt_data
```

```powershell
# AOI vector (GeoJSON/GPKG/shapefile); requires structure-from-embeddings[geo]
sfe data download-dgt --aoi data/aoi.gpkg --collections LAZ,MDT-2m,MDS-2m --output dgt_data
```

Use `--dry-run` first to list the tiles without downloading. `--flat` writes all
products into one folder; the default creates one subfolder per product
(`MDT-2m/`, `MDS-2m/`, `LAZ/`). `--force` re-downloads existing files (it was
`--overwrite` before 0.3.0). `--output` defaults to `dgt_data` in the working
directory. Each run writes `manifest.json` in the output folder, except a dry
run (see [PROVENANCE.md](PROVENANCE.md)); missing credentials or a bad option
exit 2; a refused login or a failed download exits 3.

## Behaviour

- Keycloak login using the CDD login form;
- STAC search by WGS84 bbox, split above ~200 km²;
- latest `_vNN` tile revision kept by default;
- streamed download with GeoTIFF/LAS/LAZ signature checks;
- a `.part` file is used and atomically renamed; a transfer that drops is
  retried, and a tile that still fails leaves neither the tile nor the
  `.part` file;
- a refused request (401, 403) or a login page in place of a tile logs in
  again once per tile;
- a tile the catalogue lists but the storage does not hold (`NoSuchKey`) is
  reported in the failed-tile list with the storage error and its object key;
- downloads run one at a time. The point clouds of `sfe data build` are
  fetched by the provider registry instead (`catalog.fetch`), which resumes
  `.part` files and runs a bounded number of transfers per provider;
- per-product ordering: MDT-50cm, MDS-50cm, MDT-2m, MDS-2m, LAZ;
- `<area>_download.txt` manifest and, when needed, `<area>_failed.txt`.

## Required extra

```bash
python -m pip install -e ".[dgt]"
```

`requests` is imported lazily. `--aoi` additionally needs `structure-from-embeddings[geo]`
(geopandas/pyogrio).

## Not ported

- VRT building, GeoTIFF recompression, ArcGIS UI, "list collections only";
- the credential storage of the original toolbox (the layered lookup above
  replaces it);
- any automatic retry policy beyond the standard search/download retries.

## Tests

`tests/test_dgt_client.py` covers the credential repr, bbox splitting, asset
naming, login-form parsing, latest-version selection, signature rejection,
downloads, a new login after a 401, a transfer that drops and NoSuchKey
handling. It uses fake sessions; no network or credentials are required.
`tests/integration/test_live_dgt.py` logs in and runs one STAC search of a
small box, without downloading (`SFE_RUN_LIVE=1`).
