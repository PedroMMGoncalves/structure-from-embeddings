# Glossary

[User guide](Home.md) · previous: [Frequent questions](Frequent-questions.md) · next: [Data sources, licences and citation](Data-sources-and-citation.md)

The terms of the workflow are defined in [Concepts and vocabulary](Concepts.md). The table adds the terms
used in the other pages.

| Term | Meaning |
| --- | --- |
| Agreement | share of cells whose predicted class equals the LiDAR class |
| AlphaEarth, TESSERA | the two sources of annual satellite embeddings the package reads |
| Canopy cover | share of first LiDAR returns above 2 m; on a map, the predicted share, 0 to 1 |
| Canopy height | 95th percentile of the canopy height in the cell, m |
| Card | the summary of a model in its folder: family, landscapes, typology and test |
| COS 2025 | the land-cover map of mainland Portugal, for which the package holds a ready-made forest-type table |
| Frozen embeddings | embeddings used as published; no encoder is trained |
| Grid CRS | the projected coordinate system of the 40 m grid of a map or landscape |
| Manifest | the JSON record of a run: command, arguments, hashes, seeds, versions |
| RMSE | root-mean-square error |
| Run folder | the folder in which a command keeps its progress, for cancel and resume |
| Shrub layer | density of the vegetation between 0.5 and 2 m |
| Transfer | the use of a model in a region other than that of its training landscapes |
