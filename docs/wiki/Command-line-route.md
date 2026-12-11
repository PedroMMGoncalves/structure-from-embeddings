# A first map on the command line

[User guide](Home.md) · previous: [A first map in ArcGIS Pro](ArcGIS-Pro-route.md) · next: [LiDAR providers and own point clouds](LiDAR-providers.md)

The commands below are the ones the toolbox runs. Every command takes
`--help`, and every option and default is in the [CLI reference](../CLI.md).
The example uses placeholder paths: a workspace `D:/sfe-workspace`, a study
area `area.gpkg`, a forest layer `forest.gpkg` with a field `TYPE`, and the
year 2024.

## Commands of the workflow

| Step | Command | Toolbox tool |
| --- | --- | --- |
| Settings and check | `sfe config set`, `sfe config check` | 0.1 |
| Accounts | `sfe config accounts set`, `test`, `list`, `remove` | 0.2 |
| Plan the study area | `sfe data plan` | 1.1 |
| Propose landscapes | `sfe data propose` | 1.2 |
| Register local point clouds | `sfe data providers add-local` | 1.3 |
| Register and build landscapes | `sfe data add`, `sfe data build` | 1.4 |
| Train a model | `sfe map train` | 2.1 |
| Test a model | `sfe map test` | 2.2 |
| Structure map | `sfe map predict` | 3.1 |
| Forest-type mapping table | `sfe map forest-table` | 3.2 |
| Hazard map | `sfe map hazard` | 3.3, 3.4 |
| Map sheet | `sfe figures map-sheet` | 3.5 |
| Update an old LiDAR map | `sfe map train-update`, `sfe map update` | 3.6 |

## A worked example

1. **Set the workspace and check the machine** ([First configuration](Configuration.md)).

   ```bash
   sfe config set --workspace D:/sfe-workspace --threads 1
   sfe config check
   ```

2. **Plan the study area.** The plan says which providers serve the area,
   with what share and years, and what LiDAR a download would take. Nothing
   is downloaded and no request is made.

   ```bash
   sfe data plan --aoi area.gpkg --years 2024 --output D:/sfe-workspace/plans/area_plan.gpkg
   ```

   The output is a GeoPackage with the layers `parts`, `tiles` and
   `uncovered`. A part that no provider covers does not prevent a map: maps
   need no LiDAR inside the area. It only limits where landscapes can be
   proposed.

3. **Propose landscapes.** Squares on the 40 m grid are drawn at random with
   a seed, each wholly inside the area and inside one provider's survey, at
   least 1 km apart.

   ```bash
   sfe data propose --aoi area.gpkg --n 12 --size-km 2 \
       --output D:/sfe-workspace/proposals/area_proposed.gpkg
   ```

   The output is a polygon layer (`landscapes`) that can be edited in a GIS
   before the build. With `--forest`, `--forest-field` and `--forest-table`,
   only squares with at least `--min-forest` (0.5) of their cells in a
   forest type are kept.

4. **Register the landscapes.** Each feature becomes one landscape of the
   workspace registry, with its polygon, provider, survey and year. A
   feature that crosses providers or surveys is split into one landscape
   per piece.

   ```bash
   sfe data add --aoi D:/sfe-workspace/proposals/area_proposed.gpkg \
       --registry D:/sfe-workspace/landscapes.yaml
   ```

5. **Build the landscapes.** The tiles of each landscape are listed,
   fetched into `<workspace>/lidar`, verified and gridded in blocks of 1 km;
   the embeddings of the flight year are read; the table of each landscape
   is written. A provider that requires an account needs the account saved
   in [First configuration](Configuration.md).

   ```bash
   sfe data build --registry D:/sfe-workspace/landscapes.yaml \
       --data-root D:/sfe-workspace/landscapes --cell-sizes 40
   ```

   `--cell-sizes 40` builds the 40 m tables alone, as the toolbox does; the
   default also makes tables of 20 and 10 m cells. The total download is
   checked before the first byte against `--max-download-gb` (20) and the
   free disk above the reserve. `sfe data landscapes` with the same
   `--registry` and `--data-root` lists the landscapes and whether each is
   built. A build that stops is run again with the same command and resumes.

6. **Train a model.** An output named `.sfemodel` is a model folder with
   its unseen-landscape test.

   ```bash
   sfe map train --registry D:/sfe-workspace/landscapes.yaml \
       --data-root D:/sfe-workspace/landscapes \
       --model auto --output D:/sfe-workspace/models/first.sfemodel
   ```

   `sfe map models` lists the model families, what each needs and which one
   `auto` picks, and the trained model folders of the workspace. The test
   informs and never blocks: with fewer than 3 landscapes the model is
   trained but untested. `sfe map test --model-file <folder>`, with the same
   `--registry` and `--data-root`, runs the test again.

   The model the study retained reads more than the embeddings of the
   year: the 8 cells around, the forest type, the fire history, the terrain
   and the embeddings of the 8 years before. Train it with

   ```bash
   sfe map train --registry D:/sfe-workspace/landscapes.yaml \
       --data-root D:/sfe-workspace/landscapes --model temporal --inputs study \
       --forest cos.gpkg --burned D:/data/icnf_burned \
       --output D:/sfe-workspace/models/retained.sfemodel
   ```

   Its maps (`sfe map predict --aoi`) and its test (`sfe map test`) read
   the same inputs: give them `--forest` and `--burned` again, since a model
   folder names its sources without the folders of the computer that trained
   it. The terrain comes from the Copernicus DEM GLO-30, read online, unless
   `--dem` names a raster, which is then given again too.

7. **Write and fill the forest-type mapping table.**

   ```bash
   sfe map forest-table --forest forest.gpkg --forest-field TYPE --aoi area.gpkg \
       --output D:/sfe-workspace/mappings/forest_types.csv
   ```

   The CSV has one row per value of the field, largest area first, with the
   columns `value`, `area_ha`, `hazard_type` and `label`. For each value,
   write in `hazard_type` one of the hazard types listed in the comments at
   the top of the file, or `none` for a value that is not forest. Save the
   file as "CSV UTF-8". The hazard types are those of the table of [The structural fire hazard groups](Hazard-groups.md): diverse forests, cork oak, deciduous oaks, maritime pine, eucalypt and
   *Acacia*. Written again over an existing table, the command keeps the
   types already filled.

8. **Make the structure map.**

   ```bash
   sfe map predict --aoi area.gpkg --year 2024 \
       --model-file D:/sfe-workspace/models/first.sfemodel \
       --output D:/sfe-workspace/maps/area_2024_structure.tif
   ```

   The cells whose centre lies inside the polygons are mapped, in tiles of
   10 km. The memory and the disk the map needs are checked before anything
   is read. The embeddings read are kept in `<workspace>/cache/embeddings`,
   so a later map of the same cells and year reads none of them again.

9. **Classify the hazard.**

   ```bash
   sfe map hazard --structure D:/sfe-workspace/maps/area_2024_structure.tif \
       --forest forest.gpkg --forest-field TYPE \
       --forest-table D:/sfe-workspace/mappings/forest_types.csv \
       --output D:/sfe-workspace/maps/area_2024_hazard.tif
   ```

   Each cell takes the forest type that covers most of it. The thresholds
   are `--cover-cut` (0.5) and `--height-cut` (8 m). Without `--forest`, the
   command reads the COS 2025 land-cover map of mainland Portugal, given
   with `--cos` or placed at `<workspace>/raw/cos/cos2025v1.gpkg`, and the
   structure map must then be in the coordinate system of that map
   ([HAZARD.md](../HAZARD.md#hazard-maps)).

10. **Draw the map sheet.**

    ```bash
    sfe figures map-sheet --map D:/sfe-workspace/maps/area_2024_hazard.tif
    ```

    The sheet is written beside the raster as `<name>_sheet.pdf` with a PNG.
    `--title` gives another title (at most 80 characters).

## Run folders, cancel and resume

The root option `--run-dir` gives a command a folder in which it records its
progress, so that the same command run again with the same values keeps what
is finished. It goes before the group:

```bash
sfe --run-dir D:/sfe-workspace/runs/area_2024 map predict --aoi area.gpkg --year 2024 \
    --model-file D:/sfe-workspace/models/first.sfemodel \
    --output D:/sfe-workspace/maps/area_2024_structure.tif
```

A map that stopped resumes at the tiles it had not done. Other values in the
same run folder are refused while a finished unit exists; `--force` starts
again. A file named `cancel.request` in the run folder stops the command at
its next safe point with exit code 5. The details are in
[CONFIGURATION.md](../CONFIGURATION.md#run-folders---run-dir---progress---threads).

The exit codes (0 success, 2 a configuration or usage error, 3 a data
error, 4 not enough disk or memory, 5 cancelled) are listed in the
[CLI reference](../CLI.md#exit-codes).
