"""Golden cases: the core numbers of every experiment, pinned on synthetic data.

Each ``GoldenCase`` builds one table from the synthetic landscapes of
``tests/conftest.py`` (three landscapes of 3,600 cells), from small
deterministic tables built here, or from a temporary data root that this
module writes. ``test_golden.py`` compares each table with
``expected/<name>.csv``; ``scripts/refresh_golden.py`` writes those files.

The package imports are all in the one block below, so that a step that
moves code edits only that block.
"""

from __future__ import annotations

import atexit
import io
import shutil
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partialmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --- package imports: the only lines a step that moves code edits ----------------------
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.loading import load_landscapes
from structure_from_embeddings.data.pairs import STRUCTURE_COLUMNS as STRUCTURE
from structure_from_embeddings.data.pairs import paired_table
from structure_from_embeddings.data.subsample import cap_per_landscape
from structure_from_embeddings.data.targets import VEGETATION_LAYERS, type_summary
from structure_from_embeddings.data.yearly import YEARLY_BANDS as BANDS
from structure_from_embeddings.data.yearly import year_columns
from structure_from_embeddings.experiments.attribution import (
    block_table,
    common_model_predictions,
    partition,
)
from structure_from_embeddings.experiments.fuels import fuel_test
from structure_from_embeddings.experiments.hazard import score_space, score_time, space_predictions
from structure_from_embeddings.experiments.structure.calibration import calibration
from structure_from_embeddings.experiments.structure.classes import coarse_classes
from structure_from_embeddings.experiments.structure.curve import learning_curve
from structure_from_embeddings.experiments.structure.heldout import (
    compare_predictors,
    direct_height_map,
    transfer,
    unseen_landscape,
    within_landscape,
)
from structure_from_embeddings.experiments.structure.layers import layer_skill
from structure_from_embeddings.experiments.structure.reliability import _member_args, reliability
from structure_from_embeddings.experiments.structure.scaling import scaling
from structure_from_embeddings.experiments.trajectory import trajectory_test
from structure_from_embeddings.experiments.update import update_test
from structure_from_embeddings.maps.model_file import train_model
from structure_from_embeddings.maps.update import train_update_model, updated_structure
from structure_from_embeddings.methods.confidence import class_labels, fit_bands
from structure_from_embeddings.methods.models import fit_predict
from structure_from_embeddings.methods.models import predict_outputs as apply
from structure_from_embeddings.methods.netmodel import MultiTaskNet
from structure_from_embeddings.methods.validation import landscape_folds, spatial_block_folds

# ------------------------------------------------------------------------------------------
from ..conftest import synthetic_table

EXPECTED = Path(__file__).resolve().parent / "expected"
RTOL = 1e-6
# predictions computed in float32 (the precision of the embeddings) differ between BLAS builds by about one
# float32 step at 1 (6e-8), which near 0 is far above RTOL
ATOL = 1e-6


@dataclass(frozen=True)
class GoldenCase:
    """One pinned table: ``build()`` returns it; ``needs`` names optional modules it requires."""

    name: str
    build: Callable[[], pd.DataFrame]
    needs: tuple[str, ...] = ()

    @property
    def expected(self) -> Path:
        return EXPECTED / f"{self.name}.csv"


# ------------------------------------------------------------------------------ CSV files


def csv_text(frame: pd.DataFrame) -> str:
    """The table as its expected file holds it: CSV without the index, floats at full precision."""
    return frame.to_csv(index=False, lineterminator="\n")


def read_csv_text(text: str) -> pd.DataFrame:
    """Read a table written by ``csv_text``; only empty fields are missing values."""
    return pd.read_csv(io.StringIO(text), keep_default_na=False, na_values=[""])


def _kind(column: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(column):
        return "label"
    if pd.api.types.is_integer_dtype(column):
        return "integer"
    if pd.api.types.is_float_dtype(column):
        return "float"
    return "label"


def differences(expected: pd.DataFrame, actual: pd.DataFrame) -> list[str]:
    """What differs between two tables read with ``read_csv_text``; empty when they match.

    Same columns in the same order and the same number of rows; label and
    integer columns exactly; float columns within ``RTOL`` and ``ATOL``, NaN
    equal to NaN.
    """
    if list(expected.columns) != list(actual.columns):
        return [f"columns differ: expected {list(expected.columns)}, got {list(actual.columns)}"]
    if len(expected) != len(actual):
        return [f"rows differ: expected {len(expected)}, got {len(actual)}"]
    problems = []
    for column in expected.columns:
        e, a = expected[column], actual[column]
        kind = _kind(e)
        if _kind(a) != kind:
            problems.append(f"{column}: expected a {kind} column, got {a.dtype}")
            continue
        if kind == "float":
            same = np.isclose(a.to_numpy(float), e.to_numpy(float), rtol=RTOL, atol=ATOL, equal_nan=True)
        elif kind == "integer":
            same = a.to_numpy() == e.to_numpy()
        else:
            same = ((e.isna() & a.isna()) | (e.astype(str) == a.astype(str))).to_numpy()
        if not same.all():
            row = int(np.flatnonzero(~same)[0])
            problems.append(f"{column}: {int((~same).sum())} row(s) differ, first row {row}: "
                            f"expected {e.iloc[row]!r}, got {a.iloc[row]!r}")
    return problems


def _tables(**frames: pd.DataFrame) -> pd.DataFrame:
    """Several tables of one case in one file, told apart by the first column ``table``."""
    return pd.concat([frame.assign(table=name)[["table", *frame.columns]] for name, frame in frames.items()],
                     ignore_index=True)


def _quiet(_message: str) -> None:
    return None


# ------------------------------------------------------------------------------ inputs

LANDSCAPES = (  # the landscapes of the conftest fixture, 50 km apart
    Landscape("north", "North", 2024, (-8.1, 41.0, -8.0, 41.1)),
    Landscape("centre", "Centre", 2024, (-8.1, 40.0, -8.0, 40.1)),
    Landscape("south", "South", 2024, (-8.1, 38.0, -8.0, 38.1)),
)
POOL = tuple(
    Landscape(f"pool{i}", f"Pool {i}", 2024, (-7.1, 39.0 + 0.2 * i, -7.0, 39.1 + 0.2 * i), pool=True)
    for i in range(3)
)
NAMES = [ls.name for ls in LANDSCAPES]
FOREST_CODES = {0: "5.1.2.1", 4: "5.1.1.6"}  # maritime pine and eucalypt; every other block is not forest
OTHER_CODES = ("2.1.1.1", "3.1.1.1", "6.1.1.1", "", "1.1.1.1", "4.1.1.1")


def _reference(table: pd.DataFrame) -> pd.DataFrame:
    """A COS level-4 class per cell in blocks of 6 x 6 cells; a quarter of the blocks are forest."""
    block = ((table["row"] // 6) + (table["col"] // 6)).to_numpy() % 8
    codes = [FOREST_CODES.get(int(b), OTHER_CODES[int(b) % len(OTHER_CODES)]) for b in block]
    return pd.DataFrame({"cell_id": table["cell_id"], "cos_n4": codes})


@cache
def _root() -> Path:
    """A data root with the tables of the conftest landscapes, three pool landscapes and the COS classes."""
    root = Path(tempfile.mkdtemp(prefix="sfe-golden-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    for i, landscape in enumerate(LANDSCAPES):  # as the conftest fixture ``data_root``
        folder = landscape.directory(root)
        folder.mkdir()
        table = synthetic_table(landscape.name, seed=i, offset_m=50_000.0 * i)
        table.to_csv(folder / "table_40m.csv", index=False)
        _reference(table).to_parquet(folder / "reference_40m.parquet", index=False)
    for i, landscape in enumerate(POOL):
        folder = landscape.directory(root)
        folder.mkdir()
        synthetic_table(landscape.name, seed=10 + i, offset_m=200_000.0 + 50_000.0 * i).to_csv(
            folder / "table_40m.csv", index=False
        )
    return root


@cache
def _loaded() -> pd.DataFrame:
    return load_landscapes(list(LANDSCAPES), _root(), n_types=3)  # the conftest fixture ``data``


def _data() -> pd.DataFrame:
    return _loaded().copy()


def _features(data: pd.DataFrame, prefixes: tuple[str, ...] = ("ae_", "te_")) -> list[str]:
    return embedding_columns(data, prefixes)


def _cell_ids(rule: str, frame: pd.DataFrame, cell_id: Sequence[str] | None = None) -> pd.DataFrame:
    ids = frame["cell_id"].to_numpy() if cell_id is None else np.asarray(cell_id)
    return pd.DataFrame({"rule": rule, "position": np.arange(len(ids)), "cell_id": ids})


# ------------------------------------------------------------------------------ folds and caps


def folds_within() -> pd.DataFrame:
    """Test fold of every cell of one landscape, and which cells train each fold after the buffer."""
    north = _data().query("landscape == 'north'").reset_index(drop=True)
    folds = spatial_block_folds(north[["x_center", "y_center"]].to_numpy(), block_size_m=1000.0, buffer_m=500.0,
                                seed=1977)
    out = pd.DataFrame({"cell_id": north["cell_id"], "test_fold": -1})
    for fold, (train, test) in enumerate(folds):
        out.loc[test, "test_fold"] = fold
        out[f"train_{fold}"] = np.isin(np.arange(len(north)), train).astype(int)
    return out


def caps() -> pd.DataFrame:
    """Cell ids, in order, after each training-cap rule."""
    data = pd.concat([part.head(120) for _, part in _data().groupby("landscape", sort=False)])
    features = _features(data)
    parts = {name: data[data["landscape"] == name].reset_index(drop=True) for name in NAMES}
    member = _member_args("ridge", parts, ["centre", "south", "centre"], parts["north"], 50, features,
                          ("cover", "height"), 1977 + 1000 * 1)["train"]
    member_ids = [parts[name].loc[index, "cell_id"] for name, index in zip(member["landscape"], member.index,
                                                                             strict=True)]
    return pd.concat([
        _cell_ids("per landscape, cap 50, seed 0", cap_per_landscape(data, 50, seed=0)),
        _cell_ids("per landscape, cap 50, seed 1977", cap_per_landscape(data, 50, seed=1977)),
        _cell_ids("per landscape, cap 500 (above the size), seed 0", cap_per_landscape(data, 500, seed=0)),
        _cell_ids("update pairs, cap 50, seed 1977", cap_per_landscape(data, 50, seed=1977)),
        _cell_ids("reliability member 1, draws centre south centre, cap 50", member, member_ids),
    ], ignore_index=True)


def folds_landscapes() -> pd.DataFrame:
    """The fold of each of five paired landscapes with three folds and seed 1977 (update and trajectory tests)."""
    names = ["p1", "p2", "p3", "p4", "p5"]
    folds = landscape_folds(names, 3, 1977)
    return pd.DataFrame({"landscape": names, "fold": [int(folds[name]) for name in names]})


def pool_read_cap() -> pd.DataFrame:
    """The cells a pool landscape keeps when it is read with a cap, in order."""
    data = load_landscapes([LANDSCAPES[0], POOL[0]], _root(), n_types=3, pool_max_cells=1000)
    return _cell_ids("pool read, cap 1000", data[data["landscape"] == POOL[0].name])


def typology() -> pd.DataFrame:
    """Structure types: cells and means per landscape and type, and ``type_summary`` (landscape ``all``)."""
    data = _data()
    per = data.groupby(["landscape", "stype"]).agg(
        cells=("height", "size"), height=("height", "mean"), cover=("cover", "mean"), shrub=("shrub", "mean"),
    ).reset_index()
    summary = type_summary(data).reset_index().assign(landscape="all")
    return pd.concat([per, summary[list(per.columns)]], ignore_index=True)


# ------------------------------------------------------------------------------ cap sites


def hazard_space_predictions_ridge() -> pd.DataFrame:
    return space_predictions(list(LANDSCAPES), _root(), kind="ridge", max_train_cells=300, predictors="alphaearth",
                             log=_quiet)


def train_predict_ridge() -> pd.DataFrame:
    model = train_model(list(LANDSCAPES[:2]), _root(), kind="ridge", max_train_cells=300, log=_quiet)
    table = pd.read_csv(LANDSCAPES[2].table_path(_root()))
    predicted = apply(model.models, table, model.features)
    types = pd.DataFrame.from_dict(model.types, orient="index").rename_axis("stype").reset_index()
    about = pd.DataFrame({"training_cells": [model.cells], "features": [",".join(model.features)],
                          "landscapes": [",".join(model.landscapes)]})
    return _tables(cells=pd.concat([table[["cell_id"]], predicted], axis=1), types=types, model=about)


def attribution_common_model() -> pd.DataFrame:
    data = _data()
    cells = common_model_predictions(data, _features(data), pool=NAMES[:2], panel=NAMES[2:], max_train_cells=200)
    return cells[["landscape", "cell_id", "pred_cover", "pred_height", "pred_shrub", "pred_stype", "novelty"]]


MAP_BANDS = ["ae_00", "ae_01", "te_00"]


def _map_structure(frame: pd.DataFrame, prefix: str, cover: np.ndarray) -> None:
    frame[f"{prefix}cover"] = cover
    frame[f"{prefix}height"] = 20.0 * cover
    frame[f"{prefix}shrub"] = 0.5 * (1 - cover)
    for layer in VEGETATION_LAYERS:
        frame[f"{prefix}dens_{layer}"] = cover


def _map_pair(seed: int, n: int = 400) -> pd.DataFrame:
    """A paired table where a fifth of the cells burned between the flights (as ``tests/maps/test_update.py``)."""
    rng = np.random.default_rng(seed)
    cover = rng.uniform(0.3, 0.9, n)
    new_cover = np.where(rng.random(n) < 0.2, 0.02, cover)
    table = pd.DataFrame({"landscape": [f"l{seed}"] * n})
    _map_structure(table, "old_", cover)
    _map_structure(table, "new_", new_cover)
    for b in MAP_BANDS:
        table[f"old_{b}"] = cover + rng.normal(0, 0.02, n)
        table[f"new_{b}"] = new_cover + rng.normal(0, 0.02, n)
    return table


def update_model_ridge() -> pd.DataFrame:
    model = train_update_model([_map_pair(s) for s in range(4)], kind="ridge", max_train_cells=300, log=_quiet)
    test = _map_pair(9)
    old = test[[f"old_{c}" for c in [*STRUCTURE, *MAP_BANDS]]].set_axis([*STRUCTURE, *MAP_BANDS], axis=1)
    new = test[[f"new_{b}" for b in MAP_BANDS]].set_axis(MAP_BANDS, axis=1)
    about = pd.DataFrame({"training_cells": [model.cells], "pairs": [",".join(model.pairs)]})
    return _tables(cells=updated_structure(model, old, new), model=about)


# ------------------------------------------------------------------------------ structure experiments


def within_ridge() -> pd.DataFrame:
    data = _data()
    return within_landscape(data, _features(data), ("ridge",))


def unseen_ridge() -> pd.DataFrame:
    data = _data()
    return unseen_landscape(data, _features(data), ("ridge",), n_boot=100, strata=True)[0]


def unseen_trees() -> pd.DataFrame:
    data = _data()
    return unseen_landscape(data, _features(data), ("trees",), max_train_cells=300, n_boot=0)[0]


def transfer_ridge() -> pd.DataFrame:
    data = _data()
    return transfer(data, _features(data), ["south"], ("ridge",), n_boot=50)[0]


def curve_ridge() -> pd.DataFrame:
    data = _data()
    return learning_curve(data, _features(data), ("ridge",), subsets=2)


def sources_ridge() -> pd.DataFrame:
    data = _data()
    sets = {"AlphaEarth": _features(data, ("ae_",)), "TESSERA": _features(data, ("te_",)), "both": _features(data)}
    return compare_predictors(data, sets, kind="ridge")


def layers_ridge() -> pd.DataFrame:
    data = _data()
    return layer_skill(data, _features(data), "ridge", seeds=(1977,))


def reliability_ridge() -> pd.DataFrame:
    data = _data()
    return reliability(data, _features(data), kind="ridge", members=2, max_train_cells=300)


def classes_trees() -> pd.DataFrame:
    data = _data()
    return coarse_classes(data, _features(data), kind="trees", max_train_cells=300)


def calibration_trees() -> pd.DataFrame:
    data = _data()
    return calibration(data, _features(data), kind="trees", members=2, max_train_cells=100)


def scaling_ridge() -> pd.DataFrame:
    data = load_landscapes([*LANDSCAPES, *POOL], _root(), n_types=3, reference=NAMES)
    return scaling(data, _features(data), pool=[ls.name for ls in POOL], panel=NAMES, steps=(1, 2), repeats=2,
                   kind="ridge")


def direct_height_map_case() -> pd.DataFrame:
    """A height map that is LiDAR height rescaled, with gaps; the third landscape has too few values."""
    data = _data()
    gap = ((data["row"] * 7 + data["col"]) % 9 == 0) | ((data["landscape"] == "south") & (data["row"] * 60
                                                                                          + data["col"] >= 20))
    data["chm2020_mean"] = np.where(gap, np.nan, 0.8 * data["height"] + 1.5)
    return direct_height_map(data, "chm2020_mean")


# ------------------------------------------------------------------------------ update and trajectory

UPDATE_EMB = [f"ae_{i:02d}" for i in range(4)] + [f"te_{i:02d}" for i in range(4)]


def _flight(rng: np.random.Generator, n: int, cover: np.ndarray, emb: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"row": np.arange(n) // 20, "col": np.arange(n) % 20})
    frame["cover"] = cover
    frame["height"] = 20.0 * cover
    frame["shrub"] = 0.5 * (1 - cover)
    for layer in VEGETATION_LAYERS:
        frame[f"dens_{layer}"] = cover * rng.uniform(0.5, 1.0, n)
    for i, column in enumerate(UPDATE_EMB):
        frame[column] = emb[:, i]
    return frame


def _update_pair(seed: int, n: int = 400, burned: float = 0.15) -> pd.DataFrame:
    """Two flights of one landscape; a share of the cells burned between them (as ``tests/test_update.py``)."""
    rng = np.random.default_rng(seed)
    cover = rng.uniform(0.3, 0.9, n)
    emb_old = np.column_stack([cover + rng.normal(0, 0.02, n) for _ in UPDATE_EMB])
    fire = rng.random(n) < burned
    new_cover = np.where(fire, 0.02, cover)
    emb_new = np.column_stack([new_cover + rng.normal(0, 0.02, n) for _ in UPDATE_EMB])
    table = paired_table(_flight(rng, n, cover, emb_old), _flight(rng, n, new_cover, emb_new))
    table["landscape"] = f"l{seed}"
    return table


def update_ridge() -> pd.DataFrame:
    return update_test([_update_pair(seed) for seed in range(6)], kind="ridge", folds=3, max_train_cells=300)


YEARS = (2017, 2018, 2019)


def _trajectory_pair(seed: int, n: int = 300) -> pd.DataFrame:
    """A landscape flown in 2017 and 2019; a share of cells burned in 2018 (as ``tests/test_trajectory.py``)."""
    rng = np.random.default_rng(seed)
    cover = rng.uniform(0.3, 0.9, n)
    fire = rng.random(n) < 0.2
    new_cover = np.where(fire, 0.02, cover)
    table = pd.DataFrame({"landscape": f"l{seed}", "new_cell_id": np.arange(n)})
    for when, value in (("old", cover), ("new", new_cover)):
        table[f"{when}_cover"] = value
        table[f"{when}_height"] = 20.0 * value
        table[f"{when}_shrub"] = 0.5 * (1 - value)
        for layer in VEGETATION_LAYERS:
            table[f"{when}_dens_{layer}"] = value
    for year in YEARS:
        state = cover if year == 2017 else new_cover
        values = state[:, None] + rng.normal(0, 0.02, (n, len(BANDS)))
        table = pd.concat([table, pd.DataFrame(values, columns=year_columns(year))], axis=1)
    return table


def trajectory_ridge() -> pd.DataFrame:
    return trajectory_test([_trajectory_pair(seed) for seed in range(6)], YEARS, kind="ridge", folds=3,
                           max_train_cells=200)


# ------------------------------------------------------------------------------ hazard, fuels, attribution

FOREST_TYPES = ("maritime_pine", "eucalypt", "cork_oak", "diverse")


def _space_cells(landscapes: int = 5, n: int = 80) -> pd.DataFrame:
    """Forest cells of five landscapes with predictions that err more in some landscapes than in others."""
    rng = np.random.default_rng(5)
    parts = []
    for i in range(landscapes):
        cover = rng.uniform(0.2, 0.9, n)
        height = rng.uniform(2.0, 20.0, n)
        noise = 0.05 + 0.04 * i
        parts.append(pd.DataFrame({
            "landscape": f"h{i}", "cell_id": [f"h{i}:r{j}:c0" for j in range(n)],
            "forest_type": [FOREST_TYPES[(i + j) % len(FOREST_TYPES)] for j in range(n)],
            "cover": cover, "height": height,
            "pred_cover": np.clip(cover + rng.normal(0, noise, n), 0.0, 1.0),
            "pred_height": np.clip(height + rng.normal(0, 40 * noise, n), 0.0, None),
        }))
    return pd.concat(parts, ignore_index=True)


def hazard_space_scores() -> pd.DataFrame:
    return _tables(**score_space(_space_cells(), reps=50))


def _time_cells(landscapes: int = 5, n: int = 60) -> pd.DataFrame:
    """Two flights of five landscapes: some stands grow or burn; each strategy guesses the new flight."""
    rng = np.random.default_rng(7)
    parts = []
    for i in range(landscapes):
        old_cover = rng.uniform(0.05, 0.9, n)
        old_height = rng.uniform(2.0, 15.0, n)
        grow = rng.random(n) < 0.25
        burn = rng.random(n) < 0.1
        new_height = np.where(burn, 0.5, old_height + np.where(grow, 4.0, 0.0))
        new_cover = np.where(burn, 0.02, old_cover)
        miss = rng.random(n) < 0.1 + 0.05 * i  # the update misses some changes
        parts.append(pd.DataFrame({
            "landscape": f"t{i}", "old_cover": old_cover, "new_cover": new_cover,
            "old_height": old_height, "new_height": new_height,
            "persistence cover": old_cover, "persistence height": old_height,
            "lidar only cover": old_cover, "lidar only height": old_height + 1.0,
            "embeddings cover": np.clip(new_cover + rng.normal(0, 0.15, n), 0.0, 1.0),
            "embeddings height": np.clip(new_height + rng.normal(0, 3.0, n), 0.0, None),
            "update cover": np.where(miss, old_cover, new_cover),
            "update height": np.where(miss, old_height, new_height),
        }))
    return pd.concat(parts, ignore_index=True)


def hazard_time_scores() -> pd.DataFrame:
    return _tables(**score_time(_time_cells(), reps=50))


def fuels_ridge() -> pd.DataFrame:
    """Fuel types by fixed rules on LiDAR cover, height and shrub layer."""
    data = _data()
    cover, height, shrub = (data[c].to_numpy() for c in ("cover", "height", "shrub"))
    data["fuel_type"] = np.select(
        [cover < 0.3, cover < 0.45, height < 12.0, shrub > np.median(shrub)], [1, 3, 4, 6], 5
    )
    return fuel_test(data, _features(data), ("ridge",))


def _attribution_cells(landscapes: int = 8, n: int = 4000) -> pd.DataFrame:
    """Height error grows with aridity; nothing else matters (as ``tests/test_attribution.py``, smaller)."""
    rng = np.random.default_rng(0)
    parts = []
    for i in range(landscapes):
        aridity = rng.uniform(0.3, 2.0)
        x, y = 10_000.0 * i + rng.uniform(0, 3000, n), rng.uniform(0, 3000, n)  # 10 km apart
        height = rng.uniform(0, 20, n)
        frame = pd.DataFrame({
            "landscape": f"l{i}", "region": "r", "x_center": x, "y_center": y,
            "height": height, "cover": rng.uniform(0, 1, n), "stype": rng.integers(0, 6, n),
            "clim_aridity_index": aridity + rng.normal(0, 0.01, n),
            "soil_clay_pct": rng.uniform(5, 40, n), "ter_slope": rng.uniform(0, 30, n),
            "novelty": rng.uniform(1, 2, n),
        })
        frame["pred_height"] = height + rng.normal(0, 1, n) * 4 / aridity
        frame["pred_cover"] = frame["cover"] + rng.normal(0, 0.1, n)
        frame["pred_stype"] = frame["stype"]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def attribution_partition() -> pd.DataFrame:
    blocks = block_table(_attribution_cells(), ["clim_aridity_index", "soil_clay_pct", "ter_slope"])
    return partition(blocks, responses=("err_height",))


def bands_ridge() -> pd.DataFrame:
    data = _data()
    features = _features(data)
    bands = fit_bands(data, features, "ridge", members=2)
    widths = bands.half_widths(data[features].to_numpy()[:50])
    cells = pd.DataFrame({"cell_id": data["cell_id"].to_numpy()[:50], **widths})
    classes = pd.concat([
        pd.DataFrame({"target": target, "class": class_labels(target), "factor": bands.factors[target],
                      "width": bands.class_widths[target], "usual_spread": bands.usual_spread[target]})
        for target in bands.targets
    ], ignore_index=True)
    return _tables(cells=cells, classes=classes)


# ------------------------------------------------------------------------------ the net model


@contextmanager
def _small_net_on_cpu() -> Iterator[None]:
    """The net with 40 steps of 512 rows, on the CPU and one thread (GPU results differ in the last digits)."""
    import torch  # noqa: PLC0415

    init: Any = MultiTaskNet.__init__
    available, threads = torch.cuda.is_available, torch.get_num_threads()
    MultiTaskNet.__init__ = partialmethod(init, steps=40, batch=512)
    torch.cuda.is_available = lambda: False
    torch.set_num_threads(1)
    try:
        yield
    finally:
        MultiTaskNet.__init__ = init
        torch.cuda.is_available = available
        torch.set_num_threads(threads)


def net() -> pd.DataFrame:
    data = _data()
    features = _features(data)
    train, test = data[data["landscape"] != "south"], data[data["landscape"] == "south"]
    with _small_net_on_cpu():
        predicted = fit_predict("net", train, test, features)
    return pd.DataFrame({"cell_id": test["cell_id"].to_numpy(), **predicted})


CASES = (
    GoldenCase("folds_within", folds_within),
    GoldenCase("caps", caps),
    GoldenCase("hazard_space_predictions_ridge", hazard_space_predictions_ridge),
    GoldenCase("train_predict_ridge", train_predict_ridge),
    GoldenCase("attribution_common_model", attribution_common_model),
    GoldenCase("update_model_ridge", update_model_ridge),
    GoldenCase("folds_landscapes", folds_landscapes),
    GoldenCase("pool_read_cap", pool_read_cap),
    GoldenCase("typology", typology),
    GoldenCase("within_ridge", within_ridge),
    GoldenCase("unseen_ridge", unseen_ridge),
    GoldenCase("unseen_trees", unseen_trees),
    GoldenCase("transfer_ridge", transfer_ridge),
    GoldenCase("curve_ridge", curve_ridge),
    GoldenCase("sources_ridge", sources_ridge),
    GoldenCase("layers_ridge", layers_ridge),
    GoldenCase("reliability_ridge", reliability_ridge),
    GoldenCase("classes_trees", classes_trees),
    GoldenCase("calibration_trees", calibration_trees),
    GoldenCase("scaling_ridge", scaling_ridge),
    GoldenCase("direct_height_map", direct_height_map_case),
    GoldenCase("update_ridge", update_ridge),
    GoldenCase("trajectory_ridge", trajectory_ridge),
    GoldenCase("hazard_space_scores", hazard_space_scores),
    GoldenCase("hazard_time_scores", hazard_time_scores),
    GoldenCase("fuels_ridge", fuels_ridge),
    GoldenCase("attribution_partition", attribution_partition),
    GoldenCase("bands_ridge", bands_ridge),
    GoldenCase("net", net, needs=("torch",)),
)
