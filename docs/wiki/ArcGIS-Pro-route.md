# A first map in ArcGIS Pro

[User guide](Home.md) · previous: [First configuration](Configuration.md) · next: [A first map on the command line](Command-line-route.md)

The toolbox holds fourteen numbered tools in four toolsets. The path of a
first hazard map is 0.1, (0.2), 1.1, 1.2, 1.4, 2.1, 3.2 and 3.3. This
page gives the path in brief; the [quick start](../TOOLBOX_QUICKSTART.md)
gives each step with what to expect and how long it takes, and the
[toolbox guide](../../shells/arcgis/README.md) describes every tool.

![The fourteen tools of the toolbox in the Geoprocessing pane](../figures/toolbox_tools.png)

ArcGIS Pro asks "Allow this toolbox code to run?" the first time: answer Yes.

## How the tools behave

- Each tool runs the package's commands in the environment chosen in 0.1,
  shows their messages as they come and closes with a short summary, the
  warnings and the limits of the product.
- A tool uses the features in use of a layer (its selection and definition
  query) and says "1 of n features used".
- Outputs are files in folders of the workspace (`.gpkg`, `.tif`, `.csv`,
  `.pdf`), not geodatabases. A default output takes the next free name
  (`_2`, `_3`).
- Cancel stops a command at its next safe point, within about 15 seconds.
  Running the tool again with the same values resumes it.
- Beside each output, the folder `<output>_run` holds the request, the log
  and the command lines, which reproduce the run in a terminal.

## The path of a first hazard map

1. **0.1 Check Settings.** Give the Python environment (found by itself in
   the default place) and a workspace folder; leave Threads at 1 on a shared
   machine. Until 0.1 has run, every other tool says "Run 0.1 Check
   Settings first."

   ![The dialog of 0.1 Check Settings](../figures/toolbox_01_check_settings.png)

2. **0.2 Manage Accounts**, only for a provider that needs an account:
   action Save and test, the provider, the user name and the password.
3. **1.1 Plan a Study Area.** Give the study area and the years to map. The
   summary states the area, its cells, the providers that serve it with
   their shares and years, and the LiDAR a download would take. Nothing is
   downloaded. A share that no provider covers is a warning only.
4. **1.2 Propose LiDAR Landscapes.** Give the study area, the number of
   landscapes (12 by default; at least 3 to test a model, 8 or more for a
   test with useful ranges) and their side. The squares of the layer
   "<layer> proposed landscapes" can be moved or deleted before the build.

   ![The dialog of 1.2 Propose LiDAR Landscapes](../figures/toolbox_12_propose.png)

5. **1.4 Build LiDAR Landscapes.** Give the proposed layer; select a few
   squares for a first try. The tool downloads the point clouds and grids
   them. A build above 20 GB of download stops before it starts unless
   Allow downloads above 20 GB is ticked.

   ![The dialog of 1.4 Build LiDAR Landscapes](../figures/toolbox_14_build.png)

6. **2.1 Train a Model.** Leave the landscapes ticked and Model family at
   auto. The card summary gives the family, the landscapes and cells, and
   the ranges of the unseen-landscape test.

   ![The dialog of 2.1 Train a Model](../figures/toolbox_21_train.png)

   For the model the study retained, choose the family temporal and, under
   Context inputs, study; give the forest layer (Forest layer group) and
   the burned areas. 3.1 and 3.3 read the same inputs for the map: give
   them the same forest layer and burned areas, since a model folder names
   its sources without the folders of the computer that trained it.

7. **3.2 Make Forest-Type Mapping Table.** Give the forest layer and the
   field that names its types, then fill the column `hazard_type` of the
   CSV (step 7 of [A first map on the command line](Command-line-route.md)). A forest layer with a ready-made table in the
   package (COS 2025 in Portugal) needs no table.
8. **3.3 Make Structural Fire Hazard Map.** Give the study area, the year,
   the model (the newest by default), the forest layer with its field and
   the filled table, and leave Map sheet ticked. The hazard map is added
   with its five named classes, and the sheet is written beside the raster.

   ![The dialog of 3.3 Make Structural Fire Hazard Map](../figures/toolbox_33_hazard_map.png)

## The other tools

- **3.1 Make Structure Map** makes the structure map alone; **3.4 Classify
  Hazard from Structure Raster** makes its hazard map later, with another
  forest layer or other thresholds.
- **3.5 Draw Map Sheet** draws the sheet of a map again, with another title.
- **1.3 Add Local Point Clouds** registers a folder of LAS or LAZ files as a
  provider ([LiDAR providers and own point clouds](LiDAR-providers.md)).
- **2.2 Test a Model on Unseen Landscapes** runs the test of a model again,
  optionally with the hazard part.
- **3.6 Update an Old LiDAR Map (Advanced)** brings the LiDAR map of a built
  landscape forward to a later year. It needs an update model that only the command line makes ([Updating an old LiDAR map](Updating-an-old-LiDAR-map.md)).
