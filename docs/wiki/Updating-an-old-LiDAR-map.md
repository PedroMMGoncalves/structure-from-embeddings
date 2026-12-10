# Updating an old LiDAR map

[User guide](Home.md) · previous: [LiDAR providers and own point clouds](LiDAR-providers.md) · next: [The outputs](Outputs.md)

A landscape with LiDAR of an earlier year can be brought forward to a later
year with the embeddings of both years. The update model learns the change
from landscapes flown twice, registered as pairs in which the old flight of
landscape X is named X followed by a suffix.

1. Train the update model on the pairs:

   ```bash
   sfe map train-update --pair-suffix _2017 --test unseen \
       --registry D:/sfe-workspace/landscapes.yaml --data-root D:/sfe-workspace/landscapes \
       --output D:/sfe-workspace/models/update.joblib
   ```

   With `--test unseen` the model file also holds its unseen-pair test,
   which needs 3 pairs in more than one cluster; otherwise the model is
   saved untested, with the reason.

2. Update a built landscape (here a placeholder name, `NAME`):

   ```bash
   sfe map update NAME --year 2024 --model-file D:/sfe-workspace/models/update.joblib \
       --registry D:/sfe-workspace/landscapes.yaml --data-root D:/sfe-workspace/landscapes \
       --output D:/sfe-workspace/maps/NAME_2024.tif
   ```

The result has the bands `cover`, `height` and `shrub` on the landscape's
grid and no structure types. Its record states the years it bridges, the
pairs the model learnt from and whether the interval lies outside theirs (an
extrapolation). `sfe map hazard --structure` classifies it like any
structure map. The change test behind this function covers one region and
one interval ([SCIENTIFIC_LIMITS.md](../SCIENTIFIC_LIMITS.md), item 6).
