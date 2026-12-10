# Scientific limits

This package measures how well frozen Earth-observation embeddings agree with
airborne LiDAR. It is not a fuel model.

1. **No field validation.** Every target is derived from LiDAR. Every score is
   agreement with LiDAR, not accuracy against measurements on the ground.
2. **Predictive validation is not map accuracy.** Buffered blocks and held-out
   landscapes estimate transfer error under a chosen design. They do not
   replace a probability sample and design-based inference.
3. **Fuel types, but no fuel loads.** The Prometheus fuel types of
   `sfe data fuels` come from LiDAR rules (García-Cimarras et al. 2023), not from
   field plots, and depend on how the strata are counted: the Portuguese
   surveys class most returns near the ground as ground, so with vegetation
   returns only (the default) forest without understory is rare and probably
   undercounted, and with ground returns counted a third of the closed forest
   becomes grass. No reading has been checked in the field. Canopy base height,
   canopy bulk density, fuel load and fire behaviour remain out of scope.
4. **Structure types are a clustering, not a classification standard.** They
   come from k-means on the LiDAR metrics of the landscapes in the run. Adding
   or removing landscapes changes the classes, unless
   `sfe evaluate structure --type-reference` fixes the landscapes that
   define them.
5. **The layers under the canopy top are only partly visible.** Inside a
   landscape the embeddings add information about the shrub layer beyond
   canopy height and cover, and less with each layer above it. In unseen
   landscapes shrub-layer density transfers in some and fails in others, so
   it is not a dependable output.

   > Pending rerun (R7): computed before B30 (ground returns binned by their height, so ground above the terrain model counted as 0.5-2 m vegetation); expected the shrub-layer scores of this item to move, in a direction not known.

   **Height is pulled toward the middle.** Low vegetation is over-predicted
   by about 1.5 m and stands above 20 m under-predicted by about 7 m.

   > Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the 1.5 and 7 m to move: the targets of 20 landscapes become taller.

   **The Spanish transfer is one region.** Four landscapes in Castilla y
   León, Mediterranean mountain forest much like the training data, with
   canopy height derived differently from the Portuguese one.
6. **Change is tested in one region and one interval.** Only the Navarra
   landscapes flown in 2017 and 2024 have two epochs. The 2017 survey reads
   about 0.06 less cover than the 2024 one in stable cells, so part of the
   gain over the old map is a survey offset, not change. The offset comes
   from the first-return definition of cover: the share of first returns
   differs between the two sensors, while the cover of the canopy height
   model barely moves in the same cells. Part of the class change between
   the flights and of the errors of the unchanged map is therefore driven by
   the survey. First-return cover stays the target, because the 50% cover
   threshold is calibrated to crown cover. `sfe map update`
   carries that offset into every map: its maps are on the scale of the
   training pairs' later survey, and their sidecar warning says so. Changed
   cells are defined by thresholds (cover change above 0.2 or height change
   above 3 m), not observed disturbance. TESSERA has no 2017 value for 17% of the
   Navarra cells (up to 90% in some landscapes); those cells are not in the
   test, nor mapped by `sfe map update`. Elsewhere one LiDAR epoch per landscape.
   In the 2017 survey 4.2 to 9.3% of the kept returns belong to pulses whose
   first return is high noise (classes 18 and 28, a median 22 to 35 m above
   the terrain) and was dropped, so those pulses have no first return among the
   kept ones: in bare cells 0.886 of the returns are first returns in 2017
   against 0.992 in 2024. If the noise is independent of what the pulse hits,
   first-return cover changes by +0.0002 to +0.0014; the extreme bounds are
   +0.06 and -0.07. Every build records two bounds of that share for its
   landscape and warns when the lower one exceeds 2%: at least the kept later
   returns that the kept first returns cannot own, at most those that the
   dropped first returns could own. Noise first returns give both alike. A
   second flight line dropped whole by its class (class 12 in La Palma, every
   return of its pulses) drops the later returns of its pulses too and raises
   only the upper bound: the upper bound alone read 15.8% in the pilot
   landscape `palma_tilos`, where 0.19% of the pulses lost their first.
7. **Flights differ.** Return density runs from about 14 to 36 per m² between
   landscapes. Height and cover are
   robust to this; layer densities are less so.
   **Flight lines overlap.** Where two flight lines cover a cell, its
   95th-percentile height is 0.08 to 0.56 m higher than from one line (more
   pulses per pixel reach nearer the canopy top) and first-return cover moves by
   at most 0.013. Such cells are 31% (Gerês) to 81% (Lousã) of a Portuguese
   landscape, so the targets carry a swath pattern of that size. Points flagged
   as overlap (the LAS 1.4 bit) are dropped, but no survey on disk sets it: the
   Canary survey marks the second line as class 12 (dropped), Navarra 2017 in
   part as class 10, and the Portuguese survey marks nothing. Where one survey
   of a pair flags overlap and the other does not, up to 0.2 to 0.6 m of the
   height change between them is this. Keeping one flight line per cell would
   make cells consistent but lower heights by 0.1 to 0.4 m; it is not done.
8. **Unfamiliar vegetation fails.** A large, uniform, regenerating stand
   (Pinhal de Leiria after the 2017 fire) was predicted badly until burned
   landscapes were added to the training set. Any map for vegetation unlike
   the training landscapes, including the Madeira demonstration, carries
   this risk and has not been checked.
9. **Confidence is calibrated on average, not cell by cell.** Distance to the
   training data in embedding space correlates weakly with error (Spearman
   0.3 to 0.4 over 1 km blocks) but adds nothing once the vegetation is
   known. The 90% band that `sfe map train --confidence` stores (a width per
   class of predicted value, stretched by the ensemble spread) held 90% of
   LiDAR heights on average in unseen Portuguese landscapes but 52% in the
   worst one, and the ensemble spread ranks cells by error only weakly. Type
   probabilities are about 0.14 too high in Spain and the Canary Islands.

   > Pending rerun (R7): computed before B29, B30 and B31 (the Portuguese terrain and surface taken from the published DGT models, ground returns binned as vegetation, heights against the 2 m pixel that holds each return); expected the 90% and 52% of the band and the 0.14 of the type probabilities to move.
10. **Embeddings are not physical measurements.** A good score is predictive
    skill, not evidence that an embedding encodes a physical quantity.
11. **The two embeddings are not a controlled comparison.** AlphaEarth
    assimilates several sources, including spaceborne LiDAR; TESSERA uses
    Sentinel-1 and Sentinel-2.
12. **Twenty-five landscapes are a small sample of Portugal.** They were chosen by
    hand for contrast, not drawn at random.
13. **Baselines are plain.** The Sentinel-2 baseline is a yearly percentile
    summary and the public height map is for 2020. A tuned Sentinel-2 model
    or a newer height map could narrow the gap. The land-cover baseline of
    the hazard test gives each forest type its modal hazard group. Against it,
    both embeddings gain 30.4 points of agreement in the space test and the
    Sentinel-2 summary 24.8; the embeddings are 5.6 points above the
    summary.

    > Pending rerun (R6): computed before B28 (the Sentinel-2 date budget shared between tiles, a datatake in two tiles counted twice, dates thinned by list position); expected the Sentinel-2 summary slightly stronger, so the 5.6 points slightly fewer.

    > Pending rerun (R7): computed before F47 (#87: the baseline took the modal structure of each forest type, not its modal hazard group); expected the baseline stronger, so the 30.4 and 24.8 points fewer (on the point-built targets at 50% cover and 8 m the margin of the embeddings fell from 31.1 to 28.6 points in the verification); the 5.6 points do not depend on the baseline.
14. **Transfer fails across vegetation zones.** Trained on Portugal, the model
    under-predicts cover and height badly in Canary laurel forest and pine. A
    few local landscapes in training repair it. A map for a region unlike the
    training landscapes, such as Madeira, needs local LiDAR in training.
15. **The attribution is correlational.** Vegetation, climate, soil and
    terrain are correlated with each other across Iberia; R² of a group alone
    and the loss when it is removed are both reported, and neither is a
    causal effect. Climate is at about 1 km and soil at 250 m, coarser than
    the 40 m cells. Absolute height errors grow with height, so the
    vegetation effect is reported for absolute and relative errors.
16. **Processing differs between countries.** Portuguese canopy height uses
    the survey's published terrain; Spanish height is gridded from the
    points. Rebuilding the Portuguese test landscapes from their points
    closes about four of the ten points between the two regional models, so
    part of any cross-border gap is processing.

    > Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the item to be rewritten: the code now grids the Portuguese terrain and surface from the points too, and the Portuguese pools and the index-source landscapes keep the definition they were built with.
17. **The network results come from one design.** The network heads were
    compared on the 25 Portuguese landscapes, with fixed settings and one
    seed per fold. The seed alone moves height error by about 0.1 m and
    type by about one point, as much as some of the differences between
    heads. In transfer the network matches the trees in Spain and is better,
    but still poor, in the Canary Islands.
18. **The hazard groups are a structural classification, not fire behaviour.**
    `sfe evaluate hazard` checks agreement with groups derived from LiDAR. The
    link between a group and fire behaviour rests on the simulations of
    Fernandes (2009) under one weather scenario; the package neither
    simulates fire nor compares the groups with observed fires. The paper
    gives class means, not thresholds, so 50% cover and 8 m are a choice
    bounded by the nine threshold pairs; the 95th percentile of the canopy
    height model is likely to read taller than inventory stand height. The
    highest group, closed and low pine, eucalypt and *Acacia*, is rare in the
    25 landscapes (2.4% of forest cells at the default thresholds, against
    18% of the Portuguese forest area in the inventory estimate of the
    paper) and is recalled in 11% of its cells with both embeddings, 4%
    with TESSERA alone and 1% with the Sentinel-2 summary. The forest type
    is held at the 2025 land-cover map, so a change of species is not
    tracked. The time test uses only the diverse-forest groups, one region
    and one interval, and an annual embedding mixes the months before and
    after a disturbance. `sfe map hazard` classifies predicted structure maps
    by the same rule; a hazard map is checked nowhere at the place it covers,
    and outside mainland Portugal (no COS map) it needs a forest-type layer
    given by the user, whose classes the tests did not cover.

    > Pending rerun (R7): computed before B29 (the Portuguese terrain and surface taken from the published DGT models, not gridded from the point clouds as for every other source); expected the 2.4% of group 4 to fall to about 0.4% and its recalls (11%, 4%, 1%) to change.

    > Pending rerun (R6): computed before B28 (the Sentinel-2 date budget shared between tiles, a datatake in two tiles counted twice, dates thinned by list position); expected the group-4 recall of the Sentinel-2 summary (1%) to move, direction unknown.
