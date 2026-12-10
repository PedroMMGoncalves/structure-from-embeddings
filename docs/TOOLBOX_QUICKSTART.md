# Quick start: a first hazard map in ArcGIS Pro

This page takes you from nothing to a structural fire hazard map of your own
study area, with the toolbox `shells\arcgis\structure-from-embeddings.pyt`.
It follows the tools in the order of their numbers; each step says what to
give, what to expect and how long it takes. Every parameter has a help text
in the dialog (rest the pointer on the information icon beside it), and
every tool is described in [shells/arcgis/README.md](../shells/arcgis/README.md).

What you need:

- ArcGIS Pro 3.x on Windows, and a project with a map;
- a polygon layer of your study area, with a coordinate system;
- a polygon layer of forest types that covers it (a land-cover or forest
  map with a field that names each polygon's type);
- room on a drive outside a synced folder such as OneDrive: a few GB for
  the environment, and for the workspace 0.3 to 1 GB per LiDAR landscape
  of 1 km² while it is built (the point-cloud tiles it touches, deleted once
  gridded unless you keep them), about 8.5 MB per km² of each built landscape
  (its table and what was extracted from its point clouds, always kept: the
  2 m terrain and surface, the rasters of returns, intensity and 1 m height,
  the height histograms of its 10 m cells and its embeddings at 10 m) and
  about 0.5 MB per km² of maps.

The study area needs no LiDAR of its own: a model learns from LiDAR
landscapes, a few square kilometres each, which the tools propose where a
provider publishes LiDAR, download and grid; the map is then predicted from
satellite embeddings for any area and year.

## 1. Install the environment (once)

Outside ArcGIS Pro, in PowerShell, from the repository folder (needs
[uv](https://docs.astral.sh/uv/)):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1            # add -Device cuda for an NVIDIA GPU
```

It makes the package's own environment in
`%LOCALAPPDATA%\structure-from-embeddings\venv` (Python 3.13, with torch),
checks that the package starts and prints its `python.exe`. ArcGIS Pro's own
Python is never changed. Then, in ArcGIS Pro: Catalog pane, Toolboxes, Add
Toolbox, and choose `shells\arcgis\structure-from-embeddings.pyt`. Keep the
folder together: the toolbox imports the files beside it. ArcGIS Pro 3.8
asks "Allow this toolbox code to run?" when a tool is first opened: answer
Yes. Until then the toolbox shows a red mark; if the question was
dismissed, right-click the toolbox and choose Refresh Python Toolbox Access
Permission.

## 2. 0.1 Check Settings

Give the Python environment (found by itself in the default place), a
**workspace** folder (where landscapes, models, plans, maps and caches go)
and leave Threads at 1 on a shared machine. Run.

Expect every row of the machine check (OK, or a warning or an error with its
fix) and "The other tools now run with this environment (...toolbox.json)".
Seconds. Until 0.1 has run, every other tool says "Run 0.1 Check Settings
first." Run it again after an install or an update, and when a dialog says
that a list is more than 7 days old.

## 3. 0.2 Manage Accounts (only for a provider that needs one)

The Portuguese national survey (`pt-dgt`) needs an account of its data
portal; the Spanish regional surveys need none. Action **Save and test**,
the provider, your user name and password. Expect "accepted (login and one
search)". About a second; nothing is downloaded. The password is encrypted
for your Windows user and never shown, logged or written to the project.

## 4. 1.1 Plan a Study Area

Give your study area (a selection limits it to the features in use) and the
years to map. Expect "1 of n features used", a summary with the area, its
cells, the providers that serve it with their shares and years, the LiDAR a
download would take and the disk of a structure map, and the layers
"<layer> LiDAR providers" and "<layer> LiDAR tiles". About a second;
nothing is downloaded. A share with no provider is only a warning.

## 5. 1.2 Propose LiDAR Landscapes

The same study area, the number of landscapes (12 by default: 3 at least to
test a model, 8 or more for a test with useful ranges) and their side (1 or
2 km). Under Forest filter, give the forest layer, its field and a mapping
table, all three or none, to keep only squares with enough forest (see step
8 for the table; only 3.3 and 3.4 find a ready-made table when the field and
the table are left empty). Expect the layer "<layer> proposed landscapes",
named after your layer (`<layer>_01`, ...), each 1 km from the other
squares and from the landscapes already in the workspace. About a second.
Look at the squares, move or delete some if you wish.

## 6. 1.4 Build LiDAR Landscapes

Give the proposed layer (or polygons of your own); select a few squares for
a first try. Run: the progressor shows the download, then the blocks being
gridded. Expect about 2 to 4 minutes per landscape of 1 km² on one thread, a
large part of it the download (a tile of 1 km² of the Portuguese survey is
about 220 MB on average and up to 500 MB in dense forest; the estimate uses
340 MB, so that it errs high), and the layer "LiDAR landscapes" with the status of each. A
build above 20 GB of download stops before it starts unless you tick Allow
downloads above 20 GB. Cancel stops within about 15 seconds; run the tool
again to resume: built landscapes are kept and a stopped download resumes (a
landscape built under an earlier gridding rule is built again; the messages
say why).

## 7. 2.1 Train a Model

The built landscapes are all ticked by default; leave Model family at auto
and the output at its default (`<workspace>\models\<family>_<date>.sfemodel`).
Expect the card summary: the family and how it was chosen, the landscapes
and cells, and the unseen-landscape test ("height RMSE 3.6-6.6 m" and so on),
in which each landscape is predicted by a model trained on the others; with
fewer than 3 landscapes the model is trained but untested. Seconds to a few
minutes.

## 8. 3.2 Make Forest-Type Mapping Table

Give the forest layer and the field that names its types (and the study area,
to list only the types found there). Expect a CSV in `<workspace>\mappings`
with one row per value, largest area first, and a message on how to fill it.
Seconds. Open it in a spreadsheet or a text editor, write in `hazard_type`
one of the hazard types listed at its top (or `none`) for each forest type,
and save it as "CSV UTF-8". A forest layer that has a ready-made table in the
package (COS 2025 in Portugal) needs no table: leave Forest field and Mapping
table empty in step 9.

## 9. 3.3 Make Structural Fire Hazard Map

Give the study area, the year, the model (the newest by default), the forest
layer with its field and the filled table; leave the output at its default
(`<workspace>\maps\<layer>_<year>_hazard.tif`) and Map sheet ticked. Run.

Expect the tile line ("1 tile(s) of 10 km: 1 read ..."), the summary, the
limits of the map, and three layers: "<layer> <year> structural fire hazard"
with its five named classes (not assessed, groups 1 to 4), and the cover and
height of the structure map, hidden. The sheet, a one-page A4 PDF and PNG,
is written beside the raster:

![The sheet of a structural fire hazard map of 443 km² (Serra da Lousã, 2024)](figures/toolbox_hazard_sheet.png)

Time: a study area of 10 km² takes about 2 minutes; one of 500 km² about half
an hour, mostly the reading of the embeddings over the network, in tiles of
10 km, each needing about 2.3 GB of memory. A cancel stops at the next tile
and a rerun with the same values resumes; the embeddings read are kept in the
workspace, so a later map of the same cells and year reads none of them
again. Once the map is finished, the dialog's default output moves to the
next free name (`..._hazard_2.tif`); to make the same map again in its place,
allow geoprocessing to overwrite outputs.

## What the map is, and is not

Structural fire hazard is the intrinsic potential of the vegetation
structure under one fire scenario (Fernandes 2009), predicted from satellite
embeddings with a model calibrated on airborne LiDAR: not the probability of
fire, not fire danger, not an official map, and not validated in the field.
The sheet's limits box says so with the model's test; keep it with the map.
See [SCIENTIFIC_LIMITS.md](SCIENTIFIC_LIMITS.md) and [HAZARD.md](HAZARD.md).

## Next

- 3.1 Make Structure Map: the structure map alone (cover, height, shrub
  layer and six structure types); 3.4 Classify Hazard from Structure Raster
  makes its hazard map later, with another forest layer or thresholds.
- 3.5 Draw Map Sheet: the sheet again, with another title.
- 1.3 Add Local Point Clouds: your own LAS or LAZ files as a provider, for
  landscapes no provider covers.
- 2.2 Test a Model on Unseen Landscapes: the test again, with the hazard test.
