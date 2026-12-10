import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.pairs import paired_table
from structure_from_embeddings.data.targets import VEGETATION_LAYERS
from structure_from_embeddings.experiments.update import changed_cells, embedding_shift, update_test

EMB = [f"ae_{i:02d}" for i in range(4)] + [f"te_{i:02d}" for i in range(4)]


def _flight(rng, n, cover, emb):
    frame = pd.DataFrame({"row": np.arange(n) // 20, "col": np.arange(n) % 20})
    frame["cover"] = cover
    frame["height"] = 20.0 * cover
    frame["shrub"] = 0.5 * (1 - cover)
    for layer in VEGETATION_LAYERS:
        frame[f"dens_{layer}"] = cover * rng.uniform(0.5, 1.0, n)
    for i, column in enumerate(EMB):
        frame[column] = emb[:, i]
    return frame


def _pair(seed, n=400, burned=0.15):
    """Two flights of one landscape: a share of the cells burned between them."""
    rng = np.random.default_rng(seed)
    cover = rng.uniform(0.3, 0.9, n)  # every fire is above the change thresholds
    emb_old = np.column_stack([cover + rng.normal(0, 0.02, n) for _ in EMB])
    fire = rng.random(n) < burned
    new_cover = np.where(fire, 0.02, cover)
    emb_new = np.column_stack([new_cover + rng.normal(0, 0.02, n) for _ in EMB])
    table = paired_table(_flight(rng, n, cover, emb_old), _flight(rng, n, new_cover, emb_new))
    table["landscape"] = f"l{seed}"
    return table, fire


def test_paired_table_matches_cells_and_flags_change() -> None:
    table, fire = _pair(0)
    assert {"old_cover", "new_cover", "old_ae_00", "new_te_03"} <= set(table.columns)
    assert np.array_equal(changed_cells(table), fire)
    shift = embedding_shift(table)
    assert shift[fire].mean() > 5 * shift[~fire].mean()
    with pytest.raises(DataError):
        paired_table(_flight(np.random.default_rng(1), 10, np.ones(10), np.ones((10, 8))),
                     _flight(np.random.default_rng(1), 10, np.ones(10), np.ones((10, 8))).assign(row=99))


def test_update_strategies_on_a_synthetic_fire() -> None:
    tables = [_pair(seed)[0] for seed in range(6)]
    results = update_test(tables, kind="ridge", folds=3, targets=("cover", "height"))
    assert set(results["experiment"]) == {"update"}

    def rmse(strategy, subset):
        rows = results[(results["predictors"] == strategy) & (results["target"] == f"cover ({subset})")
                       & (results["metric"] == "rmse")]
        return rows["value"].mean()

    assert rmse("persistence", "stable") == pytest.approx(0.0)
    assert rmse("hybrid", "changed") < 0.5 * rmse("persistence", "changed")
    assert rmse("hybrid", "stable") < rmse("embeddings", "stable")
    shares = results[results["metric"] == "share"]["value"]
    assert shares.between(0, 1).all()
    with pytest.raises(DataError):
        update_test(tables[:2], folds=3)


def test_update_hands_back_every_held_out_cell() -> None:
    tables = [_pair(seed)[0] for seed in range(6)]
    cells: list[pd.DataFrame] = []
    update_test(tables, kind="ridge", folds=3, targets=("cover", "height"), held_out=cells)
    out = pd.concat(cells, ignore_index=True)
    assert len(out) == sum(len(t) for t in tables)
    assert {"landscape", "row", "col", "old_cover", "new_height", "persistence cover", "update height"} <= set(out)
    first = out[out["landscape"] == "l0"].sort_values(["row", "col"])
    assert np.allclose(first["persistence cover"], first["old_cover"])


def test_lidar_only_strategy_ignores_embeddings() -> None:
    """Only the embeddings carry the fire: the LiDAR-only model cannot see it, the update can."""
    tables = [_pair(seed)[0] for seed in range(6)]
    results = update_test(tables, kind="ridge", folds=3, targets=("cover",))

    def rmse(strategy: str) -> float:
        rows = results[(results["predictors"] == strategy) & (results["target"] == "cover (changed)")
                       & (results["metric"] == "rmse")]
        return float(rows["value"].mean())

    assert "lidar only" in set(results["predictors"])
    assert rmse("update") < 0.5 * rmse("lidar only")
    assert rmse("lidar only") > 0.5 * rmse("persistence")


def test_update_runs_without_cover() -> None:
    """Without cover among the targets there is no cover-group score and no switched share."""
    tables = [_pair(seed)[0] for seed in range(6)]
    results = update_test(tables, kind="ridge", folds=3, targets=("height",))
    targets = set(results["target"])
    assert "height (all)" in targets
    assert not any(t.startswith("cover") for t in targets)
    assert "switched to embeddings" not in targets
    assert {"changed"} <= targets


def test_update_summary_has_one_row_per_strategy(tmp_path, monkeypatch) -> None:
    """Seven pairs in three folds train on 4 or 5 landscapes; the summary still shows each strategy once."""
    from structure_from_embeddings.base.runs import Run
    from structure_from_embeddings.data.landscapes import Landscape
    from structure_from_embeddings.experiments import update

    tables = [_pair(seed)[0] for seed in range(7)]
    monkeypatch.setattr(update, "load_pairs", lambda registry, data_root, suffix: tables)
    registry = {f"l{i}": Landscape(f"l{i}", "", 2024, (-2.0 + 0.2 * i, 42.0, -1.95 + 0.2 * i, 42.05))
                for i in range(7)}  # 12 km apart: seven clusters
    results = update.run_update(registry, tmp_path, "_2017", Run(tmp_path), kind="ridge", folds=3,
                                targets=("cover", "height"), save_cells=False, log=lambda text: None)
    assert results.attrs["clusters"] == {"cluster_km": 5.0, "clusters": [[f"l{i}"] for i in range(7)]}
    assert results["k"].nunique() > 1  # results.csv keeps k
    sections = (tmp_path / "summary.txt").read_text(encoding="utf-8").split("\n\n")
    rmse = sections[0].splitlines()
    assert rmse[0] == "Error of the new structure (RMSE)"
    rows = rmse[3:]  # after the title, the column header and the index names
    assert len(rows) == len(update.STRATEGIES)
    assert sorted(next(s for s in update.STRATEGIES if row.startswith(s)) for row in rows) == sorted(update.STRATEGIES)
    assert len(sections[2].splitlines()) == 4  # share of cells: one row, the cells

AE8 = [f"ae_{i:02d}" for i in range(8)]
TE8 = [f"te_{i:03d}" for i in range(8)]


def _shift_table(old_ae, new_ae, old_te, new_te) -> pd.DataFrame:
    columns = {}
    for bands, old, new in ((AE8[: old_ae.shape[1]], old_ae, new_ae), (TE8[: old_te.shape[1]], old_te, new_te)):
        for j, band in enumerate(bands):
            columns[f"old_{band}"], columns[f"new_{band}"] = old[:, j], new[:, j]
    return pd.DataFrame(columns)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_shift_ranks_do_not_depend_on_the_source_scales() -> None:
    # review F22: TESSERA vectors are about 19 times longer than AlphaEarth's; the shift must not rank as TESSERA alone
    rng = np.random.default_rng(0)
    old_ae = _unit(rng.normal(size=(200, 8)))
    new_ae = _unit(old_ae + rng.normal(0, 0.3, (200, 8)))
    old_te = rng.normal(0, 4.0, (200, 8))
    new_te = old_te + rng.normal(0, 1.2, (200, 8))
    table = _shift_table(old_ae, new_ae, old_te, new_te)
    scaled = _shift_table(old_ae, new_ae, 10.0 * old_te, 10.0 * new_te)
    before = pd.Series(embedding_shift(table)).rank().to_numpy()
    assert np.array_equal(before, pd.Series(embedding_shift(scaled)).rank().to_numpy())


def test_a_change_seen_by_alphaearth_alone_outranks_a_small_tessera_move() -> None:
    rng = np.random.default_rng(1)
    old_ae, old_te, turn = _unit(rng.normal(size=(2, 8))), rng.normal(0, 4.0, (2, 8)), _unit(rng.normal(size=(2, 8)))
    new_ae, new_te = old_ae.copy(), old_te.copy()
    new_ae[0] = _unit(old_ae[:1] + 0.6 * turn[:1])[0]  # cell 0: AlphaEarth turns by 60% of its length
    new_te[1] = old_te[1] + 0.2 * np.linalg.norm(old_te[1]) * turn[1]  # cell 1: TESSERA moves by 20% of its length
    shift = embedding_shift(_shift_table(old_ae, new_ae, old_te, new_te))
    assert shift[0] > shift[1]


def test_embedding_shift_of_a_hand_case() -> None:
    # per source the move over the mean length of the two vectors, then the mean over the sources
    old_ae, new_ae = np.array([[1.0, 0.0], [3.0, 4.0]]), np.array([[-1.0, 0.0], [3.0, 4.0]])
    old_te, new_te = np.array([[0.0, 2.0], [6.0, 8.0]]), np.array([[0.0, 2.0], [0.0, 0.0]])
    shift = embedding_shift(_shift_table(old_ae, new_ae, old_te, new_te))
    # cell 0: AlphaEarth moves 2 over a length of 1, TESSERA 0; cell 1: AlphaEarth 0, TESSERA 10 over (10 + 0) / 2
    np.testing.assert_allclose(shift, [1.0, 1.0])
    nothing = _shift_table(old_ae, new_ae, np.zeros((2, 2)), np.zeros((2, 2)))  # no TESSERA vector in either year
    with pytest.raises(DataError, match="embedding shift"):
        embedding_shift(nothing)


def test_update_folds_keep_each_cluster_in_one_fold() -> None:
    # issue #89: twenty landscapes in ten clusters of two; landscape folds split 8 of the 10 pairs
    from structure_from_embeddings.methods.validation import FOLD_SEED, landscape_folds

    tables = []
    for i in range(10):
        for prefix in ("a", "b"):
            table, _ = _pair(len(tables), n=40)
            tables.append(table.assign(landscape=f"{prefix}{i}"))
    names = [str(t["landscape"].iloc[0]) for t in tables]
    folds = landscape_folds(names, 5, FOLD_SEED)
    assert sum(folds[f"a{i}"] != folds[f"b{i}"] for i in range(10)) == 8  # the folds of today
    clusters = {name: int(name[1:]) for name in names}
    held: list[pd.DataFrame] = []
    update_test(tables, kind="ridge", folds=5, targets=("cover",), held_out=held, clusters=clusters)
    for frame in held:  # one frame per fold: a cluster's two landscapes are held out together
        tested = set(frame["landscape"])
        assert all((f"a{i}" in tested) == (f"b{i}" in tested) for i in range(10))
        assert frame["cluster"].tolist() == frame["landscape"].map(clusters).tolist()


def test_update_with_every_landscape_its_own_cluster_is_the_landscape_test() -> None:
    tables = [_pair(seed)[0] for seed in range(6)]
    plain = update_test(tables, kind="ridge", folds=3, targets=("cover", "height"))
    alone = update_test(tables, kind="ridge", folds=3, targets=("cover", "height"),
                        clusters={f"l{seed}": seed for seed in range(6)})
    pd.testing.assert_frame_equal(plain, alone)


def test_update_refuses_fewer_clusters_than_folds() -> None:
    from structure_from_embeddings.base.errors import ConfigError

    tables = [_pair(seed)[0] for seed in range(6)]
    with pytest.raises(ConfigError, match="6 landscapes form 2 cluster"):
        update_test(tables, kind="ridge", folds=3, clusters={f"l{seed}": seed % 2 for seed in range(6)})

def _hybrid_pairs(change: float, signal: bool, n_landscapes: int = 6, cells: int = 200) -> list[pd.DataFrame]:
    """Pairs whose new cover is the old cover plus ``change``; with ``signal`` the new embeddings give it exactly."""
    tables = []
    for i in range(n_landscapes):
        rng = np.random.default_rng(50 + i)
        old = rng.uniform(0.1, 0.8, cells)
        new = old + change
        table = pd.DataFrame({"landscape": f"h{i}", "row": np.arange(cells), "col": 0,
                              "old_cover": old, "new_cover": new})
        for column in ("height", "shrub", *(f"dens_{layer}" for layer in VEGETATION_LAYERS)):
            table[f"old_{column}"] = old
            table[f"new_{column}"] = new
        for when in ("old", "new"):
            emb = rng.normal(size=(cells, len(EMB)))
            if signal:  # the embeddings of each year hold that year's cover in their first band
                emb[:, 0] = table[f"{when}_cover"].to_numpy()
            for j, band in enumerate(EMB):
                table[f"{when}_{band}"] = emb[:, j]
        tables.append(table)
    return tables


def _switched(results: pd.DataFrame) -> float:
    return float(results.loc[results["target"] == "switched to embeddings", "value"].mean())


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")  # no cell changes class here
def test_hybrid_threshold_is_tuned_on_out_of_fold_predictions(monkeypatch) -> None:
    # issue #90: a model that memorises its training cells and maps that did not change; tuned on its in-sample
    # predictions the hybrid switches half of the cells, out of fold (where the memoriser is poor) almost none
    from sklearn.neighbors import KNeighborsRegressor

    from structure_from_embeddings.experiments import update

    monkeypatch.setattr(update, "make_regressor", lambda kind: KNeighborsRegressor(n_neighbors=1))
    results = update.update_test(_hybrid_pairs(0.0, signal=False), kind="ridge", folds=3, targets=("cover",),
                                 max_train_cells=None)
    assert _switched(results) <= 0.01


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")  # no cell changes class here
def test_hybrid_can_switch_every_cell(monkeypatch) -> None:
    # issue #90: an exact embeddings model and an old map offset by 0.06 everywhere: every cell should switch
    from sklearn.linear_model import LinearRegression

    from structure_from_embeddings.experiments import update

    monkeypatch.setattr(update, "make_regressor", lambda kind: LinearRegression())
    results = update.update_test(_hybrid_pairs(0.06, signal=True), kind="ridge", folds=3, targets=("cover",),
                                 max_train_cells=None)
    assert _switched(results) == 1.0


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")  # no cell changes class here
@pytest.mark.parametrize(("landscapes", "clusters"), [
    (3, None),  # an outer fold trains on two landscapes: fewer than the inner folds
    (9, None),  # six training landscapes: more than the inner folds
    (9, {"h0": 0, "h1": 0, "h2": 0, "h3": 1, "h4": 1, "h5": 2, "h6": 3, "h7": 4, "h8": 5}),  # clusters of 3, 2, 1
])
def test_hybrid_inner_folds_never_exceed_the_training_clusters_and_predict_each_cell_once(
        monkeypatch, landscapes, clusters) -> None:
    # review R2-11c: the rule, not the counts of one case. For every outer fold the inner folds are at most
    # HYBRID_INNER_FOLDS and at most the training clusters, and each training cell is predicted once, by a fit
    # that saw no landscape of its cluster
    from collections import Counter

    from structure_from_embeddings.experiments import update

    calls: list[tuple[pd.DataFrame, list[str]]] = []
    real = update._out_of_fold

    def spy(kind, train, columns, target, seed, groups):
        calls.append((train.copy(), list(columns)))
        return real(kind, train, columns, target, seed, groups)

    monkeypatch.setattr(update, "_out_of_fold", spy)
    tables = _hybrid_pairs(0.06, signal=True, n_landscapes=landscapes)
    update.update_test(tables, kind="ridge", folds=3, targets=("cover",), max_train_cells=None, clusters=clusters)
    assert len(calls) == 3  # one tuning per outer fold
    unit = (lambda name: clusters[name]) if clusters is not None else (lambda name: name)
    fits: list[tuple[set[str], list[tuple[float, float]]]] = []

    class Recorder:
        def fit(self, x, y):
            fits.append(({cell[key] for key in map(tuple, x[:, :2])}, []))
            return self

        def predict(self, x):
            fits[-1][1].extend(map(tuple, x[:, :2]))
            return np.zeros(len(x))

    for train, columns in calls:
        cell = dict(zip(map(tuple, train[columns[:2]].to_numpy()), train["landscape"].map(unit), strict=True))
        training_units = set(train["landscape"].map(unit))
        tested_units = {unit(t["landscape"].iloc[0]) for t in tables} - training_units
        assert not training_units & tested_units  # no cluster of a tested landscape in the tuning
        fits.clear()
        monkeypatch.setattr(update, "make_regressor", lambda kind: Recorder())
        real("ridge", train, columns, "cover", update.FOLD_SEED, clusters)
        monkeypatch.undo()
        assert 2 <= len(fits) <= min(update.HYBRID_INNER_FOLDS, len(training_units))
        assert len(fits) == min(update.HYBRID_INNER_FOLDS, len(training_units))  # every inner fold holds a cluster
        predicted = Counter(key for _seen, keys in fits for key in keys)
        assert set(predicted) == set(cell) and set(predicted.values()) == {1}
        for seen, keys in fits:
            assert not seen & {cell[key] for key in keys}
