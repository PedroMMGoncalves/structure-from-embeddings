# LiDAR providers

A provider entry says who serves airborne LiDAR point clouds where, and how
to read them. The tools use the entries to tell who covers a study area
(`sfe data plan`, toolbox tool 1.1), to choose the grid CRS of a map, and to
build landscapes from point clouds. Nothing in the code names a country: a
new provider is a new file, which says even how its tiles are named
(`tile.naming`, below).

| Where | What | Loaded |
| --- | --- | --- |
| `src/structure_from_embeddings/providers/` | the shipped entries, their coverage files (`coverage/`) and the tile lists they read (`indexes/`) | always |
| `<workspace>/providers/` | your own entries, among them your local point clouds (`local-NAME.yaml`) | when a workspace is set (`sfe config set --workspace`) |
| `docs/examples/providers/` | worked examples (France, the Netherlands), `example: true` | never |

```bash
sfe data providers list                 # every entry, highest priority first
sfe data providers show es-navarra      # one entry: surveys, index, access, CRS, classes, licence
sfe data providers add-local my-clouds --folder D:/lidar/my-clouds --recursive
sfe data plan --aoi area.gpkg --years 2024 --output plan.gpkg
sfe data providers fetch es-navarra --bbox -1.65,42.81,-1.64,42.82 --dry-run   # the tiles of a box
sfe config accounts set pt-dgt --user you@example.org   # the providers that need an account (tool 0.2)
```

## Shipped entries

Automatic download is supported for mainland Portugal (`pt-dgt`). The
Spanish entries ship as the study used them; they are experimental and are
not maintained as the portals change. Other surveys come in as local point
clouds ([Local point clouds](#local-point-clouds)), as an entry of your own
([The entry](#the-entry)) or by a request in an issue of the repository,
naming the survey, its portal and its licence.

Every shipped entry has `verified: false`: its endpoints and formats are
stated from what the package already reads (the licences were read on the
providers' pages, [CREDITS.md](CREDITS.md)), and an entry holds
the date of a check in `verified` once they have been confirmed online with
its provider. In an entry of your own, a licence marked `[tbv]` reads "to be
confirmed with the provider" on a sheet and in `sfe data providers show`.

| Id | Survey | Years | Index | Grid CRS | Priority |
| --- | --- | --- | --- | --- | ---: |
| `pt-dgt` | Portugal (mainland), DGT national LiDAR, behind a login | 2024-2025 | STAC search of the DGT Data Center | EPSG:3763 | 10 |
| `es-castilla-leon` | PNOA second coverage as the regional portal lists it | 2017-2021 | the portal's dated tile list (a request) | EPSG:25830 | 20 |
| `es-catalunya` | ICGC territorial LiDAR v3 | 2021-2023 | shipped tile list | EPSG:25831 | 20 |
| `es-euskadi` | geoEuskadi LiDAR, anonymous FTP | 2017 | shipped tile list | EPSG:25830 | 20 |
| `es-navarra` | Navarra regional surveys | 2017, 2024 | shipped tile lists | EPSG:25830 | 20 |

The Spanish entries are those of `data/regions.INDEX_REGIONS` with a tile
list; `tests/catalog/test_providers.py` checks that each follows it (CRS,
tile size, returns per cell, the same tile list). The island folders of
`INDEX_REGIONS` (La Palma, La Gomera) are files on one machine: register
them with `add-local`.

Coverage files are one polygon in EPSG:4326 each, made with
`scripts/provider_coverage.py`: for mainland Portugal the land polygons of
COS 2025 (every class but water), for each region the union of its listed
tiles (less mainland Portugal for Castilla y León); each is buffered by
500 m and simplified by 500 m, so that it holds the territory and overshoots
it by 1 km at most. A coverage only decides who serves a place; the tiles of
the index decide which cells have point clouds.

## The entry

One YAML file per provider, schema 1. Every key is checked when the entry
is read; an unknown key is refused.

| Key | Content |
| --- | --- |
| `schema`, `id`, `name` | 1; lower-case letters, digits and `-`; a name |
| `country`, `region` | ISO 3166-1 and 3166-2 codes (a local entry may leave `country` out) |
| `priority` | an integer; the higher wins where coverages overlap (regional 20 over national 10; local 100) |
| `verified` | `false`, or the date of the last online check |
| `coverage` | a GeoJSON file relative to the entry, or `from-index` (the footprints of the index) |
| `access` | `type` (`account`, `direct` or `local`), `account`, `signup`, `test` (`login-search`, `index-query`, `head` or `folder`); `login`, the login method (`dgt-cdd`), needed with `login-search`; `legacy`, the table of the old `credentials.toml` the account imports once (`dgt`) |
| `crs`, `vertical`, `grid_crs` | EPSG of the point clouds; vertical datum (information); EPSG of the 40 m lattice of the areas the provider serves |
| `format`, `tile` | `las`, `laz` or `copc.laz`; `size_m` (width and height in metres) and `naming`: where a tile's file name puts the tile, a mapping that an entry with a `file` index must give (below), else free text; a local entry may leave `tile` out |
| `classification` | `ground` and `exclude` class lists; `vegetation`, the classes that hold the vegetation (the ASPRS 3, 4 and 5 when left out; a survey that leaves its vegetation unclassified says `[1]`); no class in two lists; `withheld: drop` |
| `year_from` | `index`, `gps-time`, `survey` or `header`: where the flight year of a tile comes from. A plan reads it from a tile's name only with `index`; otherwise a tile takes the survey's year when the survey has one, and none when it spans several (known once the points are read) |
| `surveys` | a list of `id`, `years: [first, last]` and `index` |
| `index.kind` | `stac` (`url`, `collection`; `page_limit`; `fields` for the item's `name`, `url` (`assets.<laz>.href`: the LAS/LAZ asset) and `date`; `latest_only` keeps the highest `_vNN` revision of a tile), `file` (`url`: a tile list shipped beside the entry or a URL), `folder` (`path`, `tiles`); `wfs` and `template` are named by the examples and get a reader with the first verified entry that needs one |
| `limits` | `parallel`, `retries`, `timeout_s` |
| `points_per_m2`, `bytes_per_km2` | nominal density; the download estimate (`"[measure]"` until measured), best set high (a 90th percentile of measured tiles) so that the download budget errs on the safe side |
| `min_returns` | returns a 40 m cell needs to be scored, for a sparse survey (scaled by area at another cell size: METHOD) |
| `licence`, `notes` | `name`, `url` and `attribution`; free text |
| `replaces`, `example` | a user entry that takes the place of a shipped id; `true` for a worked example |

### Tile names (`tile.naming`)

A tile list (`index.kind: file`) gives one URL per tile and no footprint, so
the entry says where a file name puts its tile; nothing in the code knows a
portal's naming. An entry with a tile list whose `tile.naming` is not such a
mapping, or whose pattern cannot be read, is refused when it is loaded (exit
2), and a list of which no line matches the pattern is refused naming its
first line. A line that does not match is left out.

```yaml
tile:
  size_m: [1000, 1000]
  naming: {pattern: "TILE_{x}_{y}.laz", unit_m: 1000, corner: lower-left}
```

| Key | Content |
| --- | --- |
| `pattern` | the whole file name as a glob pattern, case ignored: `*` any text, `?` one character, `[..]` one of a set, `[!..]` one not in it; `{x}` and `{y}` stand for the digits of the corner's easting and northing (`{x:3}`: exactly three digits); `{year}` for the four digits of the flight year (optional) |
| `unit_m` | metres per unit of `{x}` and `{y}`: 1000 for kilometres, 100 for hectometres, 1 for metres |
| `corner` | `lower-left` or `upper-left`: the corner the numbers give |
| `offset_m` | `[east, north]` in metres added to the corner, for names that leave out a constant part (default `[0, 0]`) |

The pattern matches a file name as the list gives it: for a list that leaves
out the extension, write the pattern without it (the tile is still fetched
as a file of the entry's `format`). The tile is `size_m` from that corner, in
the entry's `crs`. With `year_from: index` a tile's year is its `{year}`, read
on the name as listed; without one, the first four-digit year (19xx or 20xx)
between separators in its file name, then in its folder. The shipped namings:

| Entry | Example | Naming |
| --- | --- | --- |
| `es-castilla-leon` | `PNOA_2019_CYL_SW_200-4622_ORT_CLR_RGBI.laz` | `*[-_]{x:3}[-_]{y:4}[-_]*`, km, upper-left |
| `es-catalunya` | `lidar-territorial-v3r1-full1km259514-2021-2023.laz` | `*full1km{x:3}{y:3}*`, km, lower-left, `offset_m: [0, 4000000]` (the thousands of the northing are left out) |
| `es-euskadi` | `4850-47995.laz` | `{x:4}-{y:5}.la[sz]`, hectometres, lower-left |
| `es-navarra` | `las_cam_536-4713_2024_NAV_EPSG25830.laz` | `*[-_]{x:3}[-_]{y:4}[-_]*`, km, upper-left |

### Shipped ids

A user entry with the id of a shipped one is refused unless it says
`replaces: <id>`; the shipped entry is then left out. An entry marked
`example: true` in the workspace is refused: check its endpoints, then
remove the line.

## Who serves a study area

`sfe data plan` and `sfe map predict --aoi` follow one rule:

1. the study area goes to EPSG:4326 for the lookup;
2. providers are taken by priority; at equal priority the one with the
   newest survey goes first, then by id. Each part is the area in a
   provider's coverage served by one of its surveys, less the parts already
   assigned; a part smaller than both 1 km² and 1% of the area goes to the
   uncovered rest;
3. a part uses the latest survey whose tiles cover it: what the tiles of a
   provider's latest survey miss goes to its older surveys, newest first
   (the north of Navarra, with 2017 tiles and no 2024 tile, goes to
   `es-navarra` 2017). A provider may so have one part per survey. A survey
   named with `--survey` is the only one tried;
4. where the index is read, a part is only where the survey's tiles are: the
   area that no survey of a provider has a tile for is offered to the
   providers that follow, so that at a border between regions of the same
   priority a place goes to a provider that has a tile there. What none of
   them has a tile for is uncovered, as "no tile of" the first provider
   whose coverage held it. A provider whose index needs a request (`pt-dgt`,
   `es-castilla-leon` in this version) serves its whole coverage;
5. shares are areas in the grid CRS and sum to 1 with the uncovered share;
6. a landscape that crosses parts becomes `<name>_<provider>` pieces
   (`<name>_<provider>_<survey>` where it crosses surveys of one provider),
   each on its provider's grid CRS, so a landscape never mixes surveys; a
   piece under 0.25 km² is dropped;
7. the grid CRS is the one given (`--crs`), else the `grid_crs` of the
   provider with the largest share (its parts summed), else the WGS 84 UTM
   zone of the centre.

A plan and the lookup make no request: they list the footprints of local
folders and the shipped tile lists. The DGT STAC index and the Castilla y
León list are read by the downloads below; a plan estimates their download
from `bytes_per_km2`.

## Downloads

`sfe data providers fetch ID --bbox W,S,E,N` and `sfe data build` fetch the
tiles of a provider that meet a box by these rules:

| Step | Rule |
| --- | --- |
| Index | folders and shipped lists are read in place; a list given by URL is downloaded once and a STAC search is made per box, both kept in `<workspace>/cache/index/<id>/` for 30 days (a box inside an earlier one makes no request) |
| Store | `<workspace>/lidar/<provider>/<survey>/<file>`, shared by every landscape; `index.jsonl` there records each file (name, url, bytes, sha256, date) and each failure |
| Skip | a file whose record gives its size and sha256 is kept; a file without a record is checked as a download is |
| Fetch | into `<file>.part`; a transfer that stopped resumes with `Range` (and `If-Range` on the ETag) when the server announced `Accept-Ranges: bytes`, in the same run or the next; otherwise it starts again. An address that is refused (401, 403, 407) is asked of an index read online once more, past its cache, before a new login: the DGT search gives download addresses that work once |
| Verify | the size of `Content-Length` and of the index; the sha256 of the index when it gives one; a header laspy reads, with points; a whole file (a LAS holds its last point, a LAZ its chunk table); header bounds that meet the tile; the VLR of a COPC file. A file that fails is fetched again from the start |
| Retry | up to `limits.retries` times, after 2, 4 and 8 s plus a jitter; `Retry-After` on 429 and 503; a 404 or 410 fails the tile at once and is recorded; a 401 or 403 logs in again once |
| Concurrency | at most `limits.parallel` transfers per provider |
| Accounts | one login per provider and run, with the account of [CONFIGURATION.md](CONFIGURATION.md#provider-accounts-sfe-config-accounts) |
| Budget | before the first byte, the bytes still to fetch (from the index, else `bytes_per_km2`) must fit in the free disk above the reserve of `sfe config set` and under `--max-download-gb` (20 GB unless `--allow-above-budget`): exit 4 with the numbers; each file claims its room again, and a shortfall part way stops the run, which resumes later |
| Local entries | read in place; nothing is fetched, written or deleted |

`--dry-run` lists the tiles and their size. Tiles that failed are named
(exit 3) and tried again at the next run. A cancel (`--run-dir`) is checked
before each request and at least every 5 s of a transfer or of a wait for a
retry (a `Retry-After` may ask for 10 minutes), in the index read as in the
downloads; it keeps the `.part` file for the rerun to resume.

## Local point clouds

`sfe data providers add-local NAME --folder D` (toolbox tool 1.3) reads the
header of every `.las`, `.laz` and `.copc.laz` file (`--recursive` for
subfolders), and one small chunk of points to date a file when `--year` is
not given, and writes `<workspace>/providers/local-NAME.yaml` and
`local-NAME_index.gpkg` (one footprint per file). The files are read in
place and never changed, moved or deleted. The entry has `access.type:
local`, a `folder` index, `coverage: from-index`, priority 100 and
`licence: {name: user data}`, so it serves its footprints before any other
provider.

| Refused (exit 2) | Give |
| --- | --- |
| No LAS/LAZ file in the folder | another folder, or `--recursive` |
| Files have no coordinate system | `--crs EPSG:n` |
| A file is geographic | point clouds projected in metres |
| Files with several coordinate systems | one folder per CRS |
| GPS time is week time (or absent) | `--year` |
| A provider `local-NAME` exists | another name, or `--force` to replace it |

Footprints that overlap by more than 10% are a warning ("duplicate
flights?").

## Landscapes from polygons

`sfe data propose` (toolbox tool 1.2) proposes landscapes inside a study
area, and `sfe data add --aoi` and `sfe data build` (tool 1.4) build any
polygon layer of landscapes from the point clouds of the providers.

```bash
sfe data propose --aoi area.gpkg --n 12 --size-km 2 --seed 2027 --output proposed.gpkg
sfe data add --aoi proposed.gpkg --registry ws/landscapes.yaml --json-out run/add.json
sfe data build --registry ws/landscapes.yaml --data-root ws/landscapes --names-from run/add.json
sfe data build --registry configs/landscapes.yaml --data-root other --from-providers lousa   # a box landscape
```

| Step | Rule |
| --- | --- |
| Propose | squares on the 40 m lattice of the area's grid CRS, drawn at random with the seed, each wholly inside the area and inside one survey's part (where its tiles are, when its index is on disk), at least 1 km apart; with `--forest`, `--forest-field` and `--forest-table`, at least `--min-forest` of their cells in a forest type (the dominant value of a cell, as `map hazard --forest` reads it). The layer `landscapes` gives name, provider, survey, year, forest share and estimated MB |
| Add | one landscape per feature (`--name-field`, `name` by default) or the whole layer as NAME; a feature of 0.25-25 km² is split where it crosses providers or surveys (`<name>_<provider>`, `<name>_<provider>_<survey>`) and a piece under 0.25 km² is dropped; names hold letters, digits, `_` and `-`. The registry line has `source: provider`, the provider, the survey, the polygon as WKT in the grid CRS (`shape`) and the year: `--year`, else the majority year of its tiles where the index gives one, else its survey's (`year_from`). Adding the same layer again changes nothing; another polygon under a registered name, or one that overlaps another landscape, is refused |
| Tiles | the provider's index within the polygon (read online when it needs a request, kept 30 days); a provider with an account logs in once per run |
| Budget | before the first byte: the total download under `--max-download-gb` (20 unless `--allow-above-budget`), and the disk above the reserve for the two largest downloads (one is gridded while the next is fetched; all of them when the point clouds are kept) plus the tables and the kept products, 23,200 bytes a 40 m cell (13,000 and 13,600 measured on arga and palma_tilos) |
| Grid | 1 km blocks on the 1 km lines of the grid CRS, each read with a 20 m buffer from the files it touches (only the chunks of a file that meet it). Withheld points and the excluded classes are dropped; the classes kept are the entry's ground and vegetation classes (3, 4 and 5 unless it names others). A landscape that kept no vegetation return but dropped classes the entry names in no list is built with a warning that names them: its canopy height and cover are 0 in every cell. Terrain: the mean of the ground returns per 2 m pixel, gaps filled by linear interpolation; surface: the highest first return; the 40 m targets as every other build (cover, height, return counts by layer). Cells whose centre lies outside the polygon are left out; cells with fewer returns than the landscape's `min_returns` (the entry's, else 2000) are dropped when the targets are derived |
| Year | the majority year of the points' GPS time (adjusted standard), unless the year was given; else the index or the survey. A year outside the embedding years skips the landscape with a warning; the year found is written back to the registry line |
| Outputs | `<data root>/<name>/table_40m.csv` (the columns of every build), `build.json` (provider, survey, tiles and their sha256, year and months, points read, withheld, excluded and kept, the returns read by class, the lower and upper bounds of the kept returns whose first return was dropped (`lost_first`: `lower`, `upper` and their counts; a record of before holds `bound`, the upper one), the share of the cells kept with a first return in fewer than half of their pixels (`sparse_first`, a warning above 5%), cells, classes, `grid_rule: mean-ground/highest-first-above-bilinear-terrain/first-returns-only/no-overlap/count-5`, the rule of the terrain and surface (`lidar.surfaces.SURFACE_RULE`) and the number of the counting rule (`lidar.layers.COUNT_RULES`), warnings, package version), the kept products, written and read back before the table whether the point clouds are kept or released, and also for a landscape skipped for its year (before issue #93 the rasters were written only when they were kept): the 2 m `mdt_2m.tif` and `mds_2m.tif`, the pixel rasters, the extraction of the 10 m cells `targets/points_10m.npz` and the embeddings at 10 m `embeddings_10m.npz` ([DATA.md](DATA.md), kept products), and `<data root>/landscapes.gpkg` with the status of every provider landscape of the registry |
| Resume | every gridded block is kept (`targets/blocks/`) with a stamp of the rule and its files; a rerun grids only what is missing and fetches only what is not in the store; a built landscape is kept unless `--force` or its `build.json` records another `grid_rule` or none (then it is listed, fetched and gridded again like a new landscape, the log says why, and its earlier table is kept as `table_40m_legacy.csv` with its `build.json` in `table_40m_legacy.rules.json`; so is a table replaced with `--force` that an earlier rule built, and one that no point build wrote, with the `targets/rules.json` of the build that wrote it; that build's records (`targets/rules.json`, `targets/returns.json`, `dgt_tiles/terrain_products.json`) are removed when the new table is written, so they never vouch for it), and so is a landscape skipped for the year of its points (`build.json` with status `skipped`), without listing or fetching a tile, while its provider and survey are the same and its year is still outside the embedding years. A landscape whose table is gone, or whose year is now an embedding year, while its `build.json` and kept products follow the rules on its grid, gets its table from its kept products and embeddings in the plan, without listing or fetching a tile. `--force` grids a landscape again: it removes only its blocks, just before it is gridded; its table, rasters, products and record stay until the new ones are written, so a batch refused by the download cap or the disk loses nothing |
| Retention | downloads are deleted once their landscape is gridded, unless `--keep-point-clouds` (the setting of `sfe config set` by default) or a later landscape of the run needs them; local files are never written or deleted |

Published terrain and surface models are never used on this path. A box
landscape of the project's registries keeps its own path (the Portuguese
landscapes from the published DGT models, P10) unless `--from-providers`
is given. Over the 25 Portuguese landscapes, whose targets were also gridded
from their points (`configs/landscapes_pt_points.yaml`), the point rule
moves cover by 0.004 on average (RMSD 0.011), canopy height by +2.6 m
(RMSD 3.4 m) and shrub density by -0.08 (RMSD 0.11) against the published
models: changing the project's documented numbers is a research decision,
and the research commands keep their builds.
