"""What explains where the model is right: vegetation, climate, soil, terrain or novelty?

The common Iberian model (Portuguese and Spanish pools, with origin
predictors, as in the ``scaling-origin`` run) predicts every panel landscape,
none of which it trained on. Its cell errors are then related to five groups
of covariates:

- ``vegetation``: what the LiDAR measured there (structure-type shares, mean
  height and cover). This is what the model had to predict, so it describes
  the vegetation, not the model's inputs;
- ``climate``: CHELSA v2.1 1981-2010 mean temperature, annual precipitation,
  precipitation seasonality and aridity index (about 1 km);
- ``soil``: SoilGrids 2.0 topsoil (0-5 cm) clay, sand, organic carbon and
  coarse fragments (250 m);
- ``terrain``: elevation, slope, northness and eastness from the LiDAR terrain;
- ``novelty``: the mean distance, in embedding space (the AlphaEarth and
  TESSERA columns only, not the origin predictors), from a cell to its ten
  nearest training cells.

Errors and covariates are averaged over 1 km blocks (cells are not
independent). For each error measure a tree model is fitted on each group
alone, on all groups, and on all groups but one, scored by R^2 in
leave-landscape-out folds, without the training blocks that touch a
held-out block: a group's own R^2 says how much it explains, its drop says
how much only it explains. Climate and vegetation are correlated
across Iberia, so the two readings differ and both are reported.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..data.covariates import COVARIATE_TABLE
from ..data.embeddings import EMBEDDING_PREFIXES, embedding_columns
from ..data.landscapes import Landscape, choose
from ..data.loading import load_landscapes
from ..data.regions import REGION_OF_CRS
from ..data.subsample import cap_per_landscape
from ..methods.predictors import origin_features
from ..methods.validation import (
    BUFFER_M,
    CLUSTER_GAP_KM,
    FOLD_SEED,
    cluster_folds,
    cluster_record,
    crs_identities,
    drop_near,
    landscape_clusters,
    to_crs,
)

if TYPE_CHECKING:
    from ..base.runs import Run

BLOCK_M = 1000.0
REL_FLOOR_HEIGHT = 2.0  # m: below this a block's mean height is too low to divide by
REL_FLOOR_COVER = 0.1
RESPONSES = ("err_height", "err_cover", "type_right")
RELATIVE_RESPONSES = ("rel_err_height", "rel_err_cover")
MIN_BLOCK_CELLS = 200  # fewest cells of a 1 km block for its errors to be scored


def common_model_predictions(
    data: pd.DataFrame, features: Sequence[str], *, pool: Sequence[str], panel: Sequence[str],
    max_train_cells: int | None = 3000, seed: int = 1977, buffer_m: float = BUFFER_M,
    crs_of: Mapping[str, str] | None = None, log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Cover, height, shrub and type of every panel cell, from a model trained on the pool only.

    Training uses at most ``max_train_cells`` cells per pool landscape, every cell with None, after the
    pool cells within ``buffer_m`` of a panel cell on the ground are left out (``crs_of``: the CRS of
    each landscape; one CRS without it), as in the scaling test. The model takes every column of
    ``features``; ``novelty`` measures distance on its embedding columns only.
    """
    from ..methods.models import make_classifier, make_regressor  # noqa: PLC0415

    test = data[data["landscape"].isin(panel)].copy()
    train = drop_near(data[data["landscape"].isin(pool)], test, buffer_m, crs_of)
    train = cap_per_landscape(train, max_train_cells, seed=seed)
    x_train, x_test = train[list(features)].to_numpy(), test[list(features)].to_numpy()
    for target in ("cover", "height", "shrub"):
        test[f"pred_{target}"] = make_regressor("trees").fit(x_train, train[target]).predict(x_test)
        if log:
            log(f"attribution: {target} predicted")
    test["pred_stype"] = make_classifier("trees").fit(x_train, train["stype"]).predict(x_test)
    embeddings = [c for c in features if c.startswith(EMBEDDING_PREFIXES)]
    test["novelty"] = _novelty(train[embeddings].to_numpy(), test[embeddings].to_numpy(), seed)
    return test


def _novelty(train: np.ndarray, test: np.ndarray, seed: int, sample: int = 20000, k: int = 10) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    pick = train[rng.choice(len(train), min(sample, len(train)), replace=False)]
    mean, std = pick.mean(0), pick.std(0) + 1e-9
    knn = NearestNeighbors(n_neighbors=k).fit((pick - mean) / std)
    distances, _ = knn.kneighbors((test - mean) / std)
    return np.asarray(distances.mean(1))


def block_table(cells: pd.DataFrame, covariates: Sequence[str], n_types: int = 6) -> pd.DataFrame:
    """Errors and covariates averaged over 1 km blocks of each landscape.

    With a ``crs`` or ``cluster`` column in ``cells`` (the CRS or the cluster of nearby landscapes of each
    cell's landscape) every block keeps it, so that the folds of ``partition`` can be fitted again from the
    blocks alone.
    """
    frame = cells.copy()
    frame["block"] = (frame["landscape"] + ":" + (frame["x_center"] // BLOCK_M).astype(int).astype(str)
                      + ":" + (frame["y_center"] // BLOCK_M).astype(int).astype(str))
    frame["err_height"] = (frame["pred_height"] - frame["height"]).abs()
    frame["err_cover"] = (frame["pred_cover"] - frame["cover"]).abs()
    frame["type_right"] = (frame["pred_stype"] == frame["stype"]).astype(float)
    for t in range(n_types):
        frame[f"veg_type_{t}"] = (frame["stype"] == t).astype(float)
    frame = frame.rename(columns={"height": "veg_height", "cover": "veg_cover"})
    columns = ["err_height", "err_cover", "type_right", "veg_height", "veg_cover",
               *(f"veg_type_{t}" for t in range(n_types)), *covariates, "novelty"]
    keys = ["landscape", "region", *(column for column in ("crs", "cluster") if column in frame), "block"]
    blocks = frame.groupby(keys)[columns].mean()
    blocks["cells"] = frame.groupby(keys).size()
    # errors relative to the block's own vegetation, so that tall or dense blocks do not
    # look worse only because their values are larger
    blocks["rel_err_height"] = blocks["err_height"] / blocks["veg_height"].clip(lower=REL_FLOOR_HEIGHT)
    blocks["rel_err_cover"] = blocks["err_cover"] / blocks["veg_cover"].clip(lower=REL_FLOOR_COVER)
    return blocks[blocks["cells"] >= MIN_BLOCK_CELLS].reset_index()


def covariate_groups(blocks: pd.DataFrame) -> dict[str, list[str]]:
    return {
        "vegetation": [c for c in blocks.columns if c.startswith("veg_")],
        "climate": [c for c in blocks.columns if c.startswith("clim_")],
        "soil": [c for c in blocks.columns if c.startswith("soil_")],
        "terrain": [c for c in blocks.columns if c.startswith("ter_")],
        "novelty": ["novelty"],
    }


def _near_blocks(blocks: pd.DataFrame, held: np.ndarray, buffer_m: float,
                 crs_of: Mapping[str, str] | None) -> np.ndarray:
    """Blocks whose square lies within ``buffer_m`` of a held-out block's square on the ground.

    Blocks are the 1 km squares ``<landscape>:<column>:<row>`` of ``block_table``, in
    their landscape's CRS (``crs_of``; one CRS without it). In one CRS, with ``buffer_m``
    below ``BLOCK_M``, the rule keeps out every block that shares or touches a held-out
    square; a held-out square of another CRS is carried into the block's CRS first
    (``methods.validation.to_crs``).
    """
    names = blocks["landscape"].to_numpy()
    given = [crs_of[n] for n in names] if crs_of is not None else [""] * len(names)
    identity = crs_identities(given)
    crs = np.array([identity[c] for c in given], dtype=object)
    keys = blocks["block"].str.rsplit(":", n=2, expand=True)
    ij = np.column_stack([keys[1].astype(int).to_numpy(), keys[2].astype(int).to_numpy()])
    near = np.zeros(len(blocks), dtype=bool)
    for target in dict.fromkeys(crs):
        rows = np.flatnonzero(crs == target)
        for source in dict.fromkeys(crs[held]):
            mine = ij[held & (crs == source)]
            if source == target:
                gap = np.maximum(np.abs(ij[rows][:, None, :] - mine[None, :, :]) - 1, 0) * BLOCK_M
                near[rows] |= (np.hypot(gap[..., 0], gap[..., 1]) < buffer_m).any(axis=1)
            else:
                near[rows] |= _near_across(ij[rows], mine, source, target, buffer_m)
    return np.asarray(near & ~held)


def _near_across(train: np.ndarray, held: np.ndarray, source: str, target: str, buffer_m: float) -> np.ndarray:
    """Squares ``train`` (block indices in ``target``) within ``buffer_m`` of the squares ``held`` of ``source``."""
    import shapely  # noqa: PLC0415

    corners = np.stack([held, held + [1, 0], held + [1, 1], held + [0, 1]], axis=1).reshape(-1, 2) * BLOCK_M
    moved = to_crs(corners.astype(float), source, target).reshape(-1, 4, 2)
    moved = moved[np.isfinite(moved).all(axis=(1, 2))]
    if not len(moved):
        return np.zeros(len(train), dtype=bool)
    ground = shapely.union_all(shapely.polygons(moved))
    squares = shapely.box(train[:, 0] * BLOCK_M, train[:, 1] * BLOCK_M, (train[:, 0] + 1) * BLOCK_M,
                          (train[:, 1] + 1) * BLOCK_M)
    return np.asarray(shapely.distance(squares, ground) < buffer_m)


def partition(blocks: pd.DataFrame, responses: Sequence[str] = ("err_height", "err_cover", "type_right"),
              folds: int = 5, seed: int = FOLD_SEED, buffer_m: float = BUFFER_M,
              crs_of: Mapping[str, str] | None = None, clusters: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Leave-landscape-out R^2 of each covariate group alone, all together and all but one.

    The folds deal whole clusters of nearby landscapes (``clusters``: the
    cluster of each landscape, ``methods.validation.landscape_clusters``;
    every landscape its own without it). The training blocks of a fold leave
    out every block that lies within ``buffer_m`` of a held-out block on the
    ground (``crs_of``: the CRS of each landscape; one CRS without it), so
    that a held-out block is never predicted from the ground next to it.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: PLC0415
    from sklearn.metrics import r2_score  # noqa: PLC0415

    groups = covariate_groups(blocks)
    names = blocks["landscape"].unique()
    fold_of = cluster_folds(list(names), folds, seed, clusters)
    fold = blocks["landscape"].map(fold_of).to_numpy()
    training = [(fold != f) & ~_near_blocks(blocks, fold == f, buffer_m, crs_of) for f in range(folds)]
    empty = [f for f in range(folds) if (fold == f).any() and not training[f].any()]
    if empty:
        raise DataError(f"fold(s) {empty}: every training block lies within {buffer_m:g} m of a held-out block")
    sets: dict[str, list[str]] = {f"{g} alone": c for g, c in groups.items()}
    every = [c for cols in groups.values() for c in cols]
    sets["all"] = every
    sets |= {f"all but {g}": [c for c in every if c not in cols] for g, cols in groups.items()}
    rows: list[dict[str, Any]] = []
    for response in responses:
        y = blocks[response].to_numpy()
        for label, columns in sets.items():
            predicted = np.empty_like(y)
            for f in range(folds):
                train, test = training[f], fold == f
                model = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                                                      random_state=0)
                model.fit(blocks.loc[train, columns].to_numpy(), y[train])
                predicted[test] = model.predict(blocks.loc[test, columns].to_numpy())
            rows.append({"response": response, "predictors": label, "r2": float(r2_score(y, predicted))})
    return pd.DataFrame(rows)


def correlations(blocks: pd.DataFrame, responses: Sequence[str] = ("err_height", "err_cover", "type_right")
                 ) -> pd.DataFrame:
    """Spearman correlation of each block error with each covariate."""
    columns = [c for cols in covariate_groups(blocks).values() for c in cols]
    return pd.DataFrame({r: [blocks[r].corr(blocks[c], method="spearman") for c in columns]
                         for r in responses}, index=columns)


def run_attribution(
    registry: dict[str, Landscape],
    data_root: str | Path,
    run: Run,
    *,
    max_train_cells: int | None,
    log: Callable[[str], None],
) -> pd.DataFrame:
    """``sfe evaluate attribution``: cells, blocks and the summary, written to the run's folder; returns the blocks.

    The blocks' ``attrs["clusters"]`` holds the clusters the folds deal
    (``cluster_record``), for the manifest.
    """
    chosen = choose(registry, None, data_root, built=True)
    panel = choose(registry, None, data_root, built=True, pool=False, tables=("covariates",))
    pool = choose(registry, None, data_root, built=True, pool=True)
    if not panel or not pool:
        raise DataError("needs pool landscapes and panel landscapes with covariates")
    reference = [ls.name for ls in panel if not ls.test_only] or None
    data = load_landscapes([*panel, *pool], data_root, reference=reference, pool_max_cells=max_train_cells,
                           float32=True)
    by_name = {ls.name: ls for ls in chosen}
    data, origin = origin_features(data, by_name)
    features = [*embedding_columns(data), *origin]
    log(f"{len(pool)} pool and {len(panel)} panel landscape(s), {len(data)} cells")
    cells = common_model_predictions(data, features, pool=[ls.name for ls in pool],
                                     panel=[ls.name for ls in panel], max_train_cells=max_train_cells,
                                     crs_of={name: ls.crs for name, ls in by_name.items()}, log=log)
    covariates = pd.concat([pd.read_parquet(ls.directory(data_root) / COVARIATE_TABLE).assign(landscape=ls.name)
                            for ls in panel], ignore_index=True)
    cells = cells.merge(covariates, on=["landscape", "cell_id"], how="left")
    cells["region"] = cells["landscape"].map(lambda n: REGION_OF_CRS.get(by_name[n].crs, by_name[n].crs))
    cells["crs"] = cells["landscape"].map(lambda n: by_name[n].crs)  # into blocks.csv, for the figure's refit
    clusters = landscape_clusters(panel, CLUSTER_GAP_KM)  # the folds deal them; into blocks.csv too
    cells["cluster"] = cells["landscape"].map(clusters)
    names = [c for c in covariates.columns if c not in ("cell_id", "landscape")]
    keep = ["landscape", "region", "cell_id", "x_center", "y_center", "cover", "height", "shrub", "stype",
            "pred_cover", "pred_height", "pred_shrub", "pred_stype", "novelty", *names]
    cells[keep].to_parquet(run.path("cells.parquet"), index=False)
    blocks = block_table(cells, names)
    blocks.to_csv(run.path("blocks.csv"), index=False)
    responses = (*RESPONSES, *RELATIVE_RESPONSES)
    lines = []
    crs_of = {ls.name: ls.crs for ls in panel}
    for label, part in (("all regions", blocks), ("mainland only", blocks[blocks["region"] != "Canary Islands"])):
        table = partition(part, responses=responses, crs_of=crs_of, clusters=clusters).pivot(
            index="predictors", columns="response", values="r2")
        lines += [f"Leave-landscape-out R2 of block errors, {label} ({len(part)} blocks)",
                  table.round(3).to_string(), ""]
    lines += ["Spearman correlation of block errors with covariates (all regions)",
              correlations(blocks, responses=responses).round(2).to_string()]
    run.path("summary.txt").write_text("\n".join(lines), encoding="utf-8")
    log("\n".join(lines))
    blocks.attrs["clusters"] = cluster_record(clusters, CLUSTER_GAP_KM)
    return blocks


__all__ = [
    "MIN_BLOCK_CELLS",
    "RELATIVE_RESPONSES",
    "RESPONSES",
    "block_table",
    "common_model_predictions",
    "correlations",
    "covariate_groups",
    "partition",
    "run_attribution",
]
