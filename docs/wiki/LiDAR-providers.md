# LiDAR providers and own point clouds

[User guide](Home.md) · previous: [A first map on the command line](Command-line-route.md) · next: [Updating an old LiDAR map](Updating-an-old-LiDAR-map.md)

## Which providers are known

```bash
sfe data providers list
sfe data providers show es-navarra
```

Automatic download is supported for mainland Portugal, from the national
survey of the DGT (`pt-dgt`, with an account of its data portal). The
entries of four Spanish regional surveys also ship, as the study used them;
they are experimental and are not maintained as the portals change. The
table, with years and coordinate systems, is in
[PROVIDERS.md](../PROVIDERS.md#shipped-entries). Where coverages overlap, the
provider with the higher priority serves the place; the rule is in
[PROVIDERS.md](../PROVIDERS.md#who-serves-a-study-area).

Anywhere else, there are three ways to bring LiDAR in:

- point clouds already on disk are registered as a local provider
  ([Local point clouds](#local-point-clouds));
- a survey published online is described in one YAML file of the workspace
  ([A new provider](#a-new-provider));
- a provider can be requested with an issue in the repository, naming the
  survey, its portal and its licence.

## Local point clouds

A folder of `.las`, `.laz` or `.copc.laz` files becomes a provider of the
workspace (tool 1.3 in the toolbox):

```bash
sfe data providers add-local my-clouds --folder D:/lidar/my-clouds --recursive
```

The command reads the header of every file, writes the entry
`<workspace>/providers/local-my-clouds.yaml` and one footprint per file. The
files are read in place and never changed, moved or deleted. A local
provider serves its footprints before any other provider, so landscapes
proposed or drawn over them are built from these files with the same
commands as in [A first map on the command line](Command-line-route.md).

Files without a coordinate system, geographic files, files of several
coordinate systems and GPS week time without a year are refused with what
to give (`--crs`, `--year`, one folder per coordinate system); the table is
in [PROVIDERS.md](../PROVIDERS.md#local-point-clouds).

The point clouds must be classified: the ground classes (`--ground`, 2 by
default) and the vegetation classes are counted, and the classes of
`--exclude` (7 and 18 by default) are left out. A survey that leaves its
vegetation unclassified gives wrong cover and heights. Point density also
matters: canopy height reads lower in sparse surveys, and the shrub layer
should not be compared between surveys
([LOCAL_LIDAR.md](../LOCAL_LIDAR.md#what-differs-from-the-portuguese-path)).

## A new provider

A provider that publishes its tiles online is added as one YAML file in
`<workspace>/providers/`; no code names a country or a portal. The entry
states the coverage, the access, the coordinate systems, the format and
tile naming, the classification, the surveys with their index and the
licence. The keys are described in [PROVIDERS.md](../PROVIDERS.md#the-entry),
and two worked examples (marked `example: true`, never loaded) are in
`docs/examples/providers/`. An entry is checked when it is read; an unknown
key is refused. Before a build, the tiles of a small box can be listed
without a download:

```bash
sfe data providers fetch es-navarra --bbox -1.65,42.81,-1.64,42.82 --dry-run
```

A portal that authorises each file through a browser check is not scripted;
its tiles are downloaded by hand and registered as local point clouds.
