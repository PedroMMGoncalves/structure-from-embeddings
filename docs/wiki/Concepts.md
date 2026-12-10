# Concepts and vocabulary

[User guide](Home.md) · previous: [User guide](Home.md) · next: [The structural fire hazard groups](Hazard-groups.md)

| Term | Meaning |
| --- | --- |
| Study area | The polygon layer to be mapped. It needs a coordinate system and no LiDAR. |
| Cell | A square of 40 m, the unit of every map and score. |
| Landscape | A small area with airborne LiDAR (0.25 to 25 km², typically a square of 1 or 2 km) from which a model learns. A built landscape has a table with the LiDAR targets and the embeddings of its flight year for every cell. |
| Provider | An organisation that publishes airborne LiDAR point clouds, described by one entry: where it serves, how its tiles are listed and read, whether it needs an account. A folder of local point clouds is also a provider. |
| Survey | One LiDAR campaign of a provider, with its years. |
| Registry | A file that lists entries. The provider registry holds the provider entries; a landscape registry (`landscapes.yaml`) lists landscapes with their polygon, provider, survey and year. |
| Workspace | One folder that holds everything the tools make: downloads, landscapes, models, plans, maps and caches. |
| Embeddings | Annual vectors per 10 m pixel computed from satellite imagery by a pretrained model. Two sources are read: AlphaEarth (64 dimensions) and TESSERA (128 dimensions). Each cell takes the mean of its 16 pixels. |
| Embedding year | A year for which embeddings exist; `sfe data years` lists them. A map can be made for these years only, and a landscape is paired with the embeddings of its flight year. |
| Model family | The kind of model fitted on the embeddings (for example gradient-boosted trees or a small network). `auto` picks one for the machine. |
| Model folder | The trained model, a folder named `<name>.sfemodel` with the estimator, its structure types, its test and its card. |
| Typology | The six structure types of a model, a clustering of the LiDAR metrics of its training landscapes. |
| Unseen-landscape test | The test of a model: each training landscape is predicted by a model trained on the other landscapes. [How good the maps are](Map-quality.md) explains it. |
| Structure map | The raster of predicted cover, height, shrub layer and structure type. |
| Hazard group | One of the four structural fire hazard groups of Fernandes (2009), 1 (lowest) to 4 (highest), decided by forest type, canopy cover (open or closed) and stand height (low or tall). |
| Forest-type mapping table | A CSV that maps each value of the forest layer's field to one of the hazard types of the classification, or to `none`. |
| Map sheet | A one-page A4 document (PDF and PNG) of a map, with its legend, inputs, limits and sources. |
| Record | The JSON file beside a product that states its inputs, model, limits and sources. |
