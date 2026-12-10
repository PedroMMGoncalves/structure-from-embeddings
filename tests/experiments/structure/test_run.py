import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.data.features import EXTRA_TABLE
from structure_from_embeddings.experiments.routing import EXPERIMENTS
from structure_from_embeddings.experiments.structure.run import (
    BRANCH_ORDER,
    SCALING,
    plan_structure,
    run_records,
    run_structure,
)
from structure_from_embeddings.methods import models

FOLDS = {"block_size_m": 800.0, "buffer_m": 200.0}
CELL_COLUMNS = [
    "experiment", "landscape", "model", "cell_id", "row", "col", "cover", "height", "shrub", "stype",
    "pred_cover", "pred_height", "pred_shrub", "pred_stype",
]


def _evaluate(landscapes, data_root, *, experiments, models, test_only=(), max_train_cells=6000, **options):
    """plan_structure and run_structure as the command calls them, quietly."""
    plan = plan_structure(
        landscapes, experiments=experiments, models=models, test_only=test_only, cos_path="unused.gpkg",
        data_root=data_root,
    )
    return run_structure(plan, data_root, max_train_cells=max_train_cells, log=lambda _text: None, **options)


def _write_extra(data: pd.DataFrame, root) -> dict:
    dirs = {}
    base = embedding_columns(data)
    for name, part in data.groupby("landscape"):
        folder = root / str(name)
        folder.mkdir(parents=True, exist_ok=True)
        dirs[str(name)] = folder
        extra = pd.DataFrame({"cell_id": part["cell_id"].to_numpy()})
        for c in base:
            extra[f"sd_{c}"] = 0.1
            extra[f"my_{c}"] = part[c].to_numpy()
        extra["years"] = "2023-2024"
        extra.to_csv(folder / EXTRA_TABLE, index=False)
    return dirs


def test_run_structure_returns_scores_summary_maps_and_records(landscapes, data_root) -> None:
    run = _evaluate(
        landscapes, data_root, experiments=("within", "unseen", "curve", "sources"), models=("ridge",),
        n_boot=20, **FOLDS,
    )
    results = run.results
    assert set(results["experiment"]) == {
        "within", "unseen", "unseen-strata", "curve", "sources-within", "sources-unseen",
    }
    sources = results[results["experiment"] == "sources-unseen"]
    assert set(sources["predictors"]) == {"AlphaEarth", "TESSERA", "both"}
    assert [m.landscape for m in run.maps] == ["north", "centre", "south"]
    assert {m.experiment for m in run.maps} == {"unseen"}
    assert run.curve is not None and run.layers is None
    assert set(run.inputs) == {"north", "centre", "south"}
    assert run.config["buffer_m"] == 200.0
    assert run.config["experiments"] == ["within", "unseen", "curve", "sources"]
    assert run.parameters["n_boot"] == 20 and run.parameters["jobs"] == 1
    assert run.routing == {
        "within": ["ridge"], "unseen": ["ridge"], "curve": ["ridge"], "sources": ["ridge"], "maps": "ridge",
    }
    assert run.seeds["unseen"] == {"training_sample": 0, "block_bootstrap": 1977}
    assert "Unseen landscape, RMSE" in run.summary
    assert "by LiDAR height class" in run.summary
    assert "Embedding sources" in run.summary
    assert run.cells is not None and list(run.cells.columns) == CELL_COLUMNS
    assert len(run.cells) == sum(len(m.cells) for m in run.maps)
    north = run.cells[run.cells["landscape"] == "north"]
    np.testing.assert_array_equal(north["pred_cover"].to_numpy(), run.maps[0].predicted["cover"])
    np.testing.assert_array_equal(north["cell_id"].to_numpy(), run.maps[0].cells["cell_id"].to_numpy())


def test_plan_structure_checks_the_experiments_and_the_pool_before_loading(landscapes) -> None:
    with pytest.raises(ConfigError, match="unknown experiment"):
        plan_structure(landscapes, experiments=("magic",), models=("ridge",), test_only=(), cos_path="x",
                       data_root="x")
    with pytest.raises(ConfigError, match="needs pool landscapes"):
        plan_structure(landscapes, experiments=("scaling",), models=("ridge",), test_only=(), cos_path="x",
                       data_root="x")


def test_every_experiment_has_one_branch() -> None:
    branches = [name for name in BRANCH_ORDER if name != SCALING]
    assert len(branches) == len(set(branches))
    assert {*branches, "scaling", "scaling-origin"} == set(EXPERIMENTS)


def test_run_structure_with_test_only_landscapes(landscapes, data_root) -> None:
    run = _evaluate(
        landscapes, data_root, experiments=("unseen", "transfer"), models=("ridge", "trees"),
        test_only=("south",), max_train_cells=200, n_boot=10, **FOLDS,
    )
    unseen = run.results[run.results["experiment"] == "unseen"]
    moved = run.results[run.results["experiment"] == "transfer"]
    assert set(unseen["test"]) == {"north", "centre"}  # the test-only landscape trains nothing
    assert set(moved["test"]) == {"south"}
    assert [(m.landscape, m.experiment) for m in run.maps] == [
        ("north", "unseen"), ("centre", "unseen"), ("south", "transfer"),
    ]
    assert run.cells is not None
    blocks = list(run.cells[["experiment", "landscape", "model"]].drop_duplicates().itertuples(index=False))
    assert [tuple(block) for block in blocks] == [
        ("unseen", "north", "ridge"), ("unseen", "north", "trees"), ("unseen", "centre", "ridge"),
        ("unseen", "centre", "trees"), ("transfer", "south", "ridge"), ("transfer", "south", "trees"),
    ]
    assert run.config["test_only"] == ["south"]
    assert set(run.inputs) == {"north", "centre", "south"}
    with pytest.raises(ConfigError, match="needs test-only"):
        _evaluate(landscapes, data_root, experiments=("transfer",), models=("ridge",))
    with pytest.raises(ConfigError, match="not selected"):
        _evaluate(
            landscapes, data_root, experiments=("within", "unseen"), models=("ridge", "trees"),
            test_only=("nowhere",),
        )


def test_features_reliability_and_classes_are_routed_and_reported(
    landscapes, data_root, monkeypatch
) -> None:
    # Features and reliability always fit trees, whatever --models says. The fits
    # are recorded and run as ridge here, which keeps the test fast; the numbers
    # themselves are pinned by the golden tests.
    from structure_from_embeddings.data.loading import load_landscapes

    fits: list[tuple[str, bool]] = []
    original_fit = models.fit_predict

    def ridge_instead(kind, train, test, features, *args, **kwargs):
        fits.append((kind, kwargs.get("with_types", True)))
        return original_fit("ridge", train, test, features, *args, **kwargs)

    class_fits: list[str] = []
    original_proba = models.fit_type_probabilities

    def recorded_proba(kind, *args, **kwargs):
        class_fits.append(kind)
        return original_proba(kind, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", ridge_instead)
    monkeypatch.setattr(models, "fit_type_probabilities", recorded_proba)
    data = load_landscapes(landscapes, data_root)
    _write_extra(data, data_root)
    run = _evaluate(
        landscapes, data_root, experiments=("features", "reliability", "classes"),
        models=("ridge",), max_train_cells=500, **FOLDS,
    )
    features_fits = [kind for kind, with_types in fits if with_types]
    reliability_fits = [kind for kind, with_types in fits if not with_types]
    assert features_fits and set(features_fits) == {"trees"}
    assert reliability_fits == ["trees"] * (3 * 5)  # three landscapes, five members each
    assert class_fits == ["trees"] * 3  # one classifier per landscape
    assert {"features-within", "features-unseen", "reliability", "classes"} <= set(
        run.results["experiment"]
    )
    assert "Extra predictors" in run.summary and "Reliability" in run.summary and "Classes" in run.summary
    assert run.routing == {
        "features": ["trees"], "reliability": ["trees"], "classes": ["trees"], "maps": "ridge",
    }


def test_the_records_take_the_defaults_of_the_run() -> None:
    import inspect

    run = inspect.signature(run_structure).parameters
    records = inspect.signature(run_records).parameters
    for name in ("block_size_m", "buffer_m", "n_boot", "jobs", "float32"):
        assert records[name].default == run[name].default, name


def test_block_size_reaches_the_bootstraps(landscapes, data_root, monkeypatch) -> None:
    """The recorded block size makes the blocks of the unseen and transfer intervals."""
    from structure_from_embeddings.data.loading import load_landscapes
    from structure_from_embeddings.experiments.structure import heldout
    from structure_from_embeddings.methods.validation import block_labels

    seen: list[int] = []
    bootstrap = heldout.block_bootstrap

    def spy(statistic, blocks, **kwargs):
        seen.append(int(np.unique(blocks).size))
        return bootstrap(statistic, blocks, **kwargs)

    monkeypatch.setattr(heldout, "block_bootstrap", spy)
    _evaluate(landscapes, data_root, experiments=("unseen", "transfer"), models=("ridge",),
              test_only=("south",), n_boot=2, block_size_m=600.0)
    data = load_landscapes(landscapes, data_root)

    def counts(size: float) -> set[int]:
        return {int(np.unique(block_labels(part[["x_center", "y_center"]].to_numpy(), size)).size)
                for _, part in data.groupby("landscape")}

    assert counts(600.0).isdisjoint(counts(1000.0))
    assert seen and set(seen) == counts(600.0)


def test_landcover_outside_portugal_fails_before_any_fit(landscapes, data_root, monkeypatch) -> None:
    """The plan refuses the land-cover branch on a landscape outside mainland Portugal before the first fit."""
    from dataclasses import replace

    fitted: list[str] = []

    def no_fit(*args, **kwargs):
        fitted.append("fit")
        raise AssertionError("no model is fitted before the plan is checked")

    monkeypatch.setattr(models, "run_fits", no_fit)
    monkeypatch.setattr(models, "fit_predict", no_fit)
    spanish = [*landscapes[:2], replace(landscapes[2], crs="EPSG:25830")]
    with pytest.raises(ConfigError, match="mainland Portugal only"):
        _evaluate(spanish, data_root, experiments=("within", "landcover"), models=("ridge",))
    assert fitted == []


def test_plan_checks_side_tables_and_test_only_names_before_loading(landscapes, tmp_path) -> None:
    """Missing side tables, unknown test-only names and transfer without test-only landscapes are refused by
    the plan, before any table is read (the data root here holds no table at all)."""
    from structure_from_embeddings.base.errors import DataError

    def plan(experiments, test_only=()):
        return plan_structure(landscapes, experiments=experiments, models=("ridge",), test_only=test_only,
                              cos_path=tmp_path / "absent.gpkg", data_root=tmp_path)

    with pytest.raises(DataError, match="baselines_40m.csv not found; run `sfe data baselines`"):
        plan(("within", "baselines"))
    with pytest.raises(DataError, match="extra_40m.csv not found; run `sfe data features`"):
        plan(("features",))
    with pytest.raises(DataError, match="absent.gpkg"):
        plan(("landcover",))
    with pytest.raises(ConfigError, match="test-only landscape"):
        plan(("unseen",), test_only=("nowhere",))
    with pytest.raises(ConfigError, match="needs test-only"):
        plan(("transfer",))


def test_compare_predictors_logs_the_skipped_unseen(data) -> None:
    from structure_from_embeddings.experiments.structure.heldout import compare_predictors

    two = data[data["landscape"].isin(["north", "centre"])].reset_index(drop=True)
    said: list[str] = []
    compared = compare_predictors(two, {"both": embedding_columns(two)}, "ridge", block_size_m=800.0,
                                  buffer_m=200.0, log=said.append)
    assert set(compared["experiment"]) == {"within"}
    assert any("unseen skipped" in line and "2 landscapes" in line for line in said)

def test_type_reference_fixes_the_types_of_shared_landscapes(landscapes, data_root, tmp_path) -> None:
    # review F03: a run that adds a landscape to training keeps the typology of the run without it
    import shutil

    from structure_from_embeddings.data.landscapes import Landscape

    from ...conftest import synthetic_table

    for landscape in landscapes:
        shutil.copytree(data_root / landscape.name, tmp_path / landscape.name)
    tall = synthetic_table("tall", seed=3, offset_m=150_000.0)
    tall["height_p95"] *= 2.0  # a taller landscape, which moves the cluster centres when it defines them
    (tmp_path / "tall").mkdir()
    tall.to_csv(tmp_path / "tall" / "table_40m.csv", index=False)
    more = [*landscapes, Landscape("tall", "Tall", 2024, (-8.1, 37.0, -8.0, 37.1))]

    def types(chosen, reference):
        plan = plan_structure(chosen, experiments=("unseen",), models=("ridge",), test_only=(),
                              cos_path="unused.gpkg", data_root=tmp_path, type_reference=reference)
        run = run_structure(plan, tmp_path, max_train_cells=None, n_boot=0, log=lambda _text: None)
        assert run.parameters["type_reference"] == list(plan.type_reference)
        shared = run.cells[run.cells["landscape"].isin(["north", "centre", "south"])]
        return shared.set_index("cell_id")["stype"].sort_index()

    reference = ("north", "centre", "south")
    three = types(landscapes, reference)
    pd.testing.assert_series_equal(types(more, reference), three)
    pd.testing.assert_series_equal(types(landscapes, None), three)  # the default: every landscape that trains
    assert not types(more, None).equals(three)  # with the default, the added landscape redefines the types


def test_type_reference_names_landscapes_that_may_train(landscapes) -> None:
    def plan(reference, test_only=()):
        return plan_structure(landscapes, experiments=("unseen", "transfer"), models=("ridge",),
                              test_only=test_only, cos_path="x", data_root="x", type_reference=reference)

    assert plan(("north", "centre"), test_only=("south",)).type_reference == ("north", "centre")
    assert plan(None, test_only=("south",)).type_reference == ("north", "centre")
    with pytest.raises(ConfigError, match=r"type reference .*\['nowhere'\]"):
        plan(("north", "nowhere"), test_only=("south",))
    with pytest.raises(ConfigError, match=r"type reference .*\['south'\]"):
        plan(("north", "south"), test_only=("south",))


def test_origin_predictors_without_a_density_are_refused_for_models_that_need_every_value(landscapes) -> None:
    # review R5: a survey without pool landscapes has no origin density (NaN); trees take it, mlp and net do not
    from dataclasses import replace

    pool = [replace(landscapes[0], name="p1", pool=True), replace(landscapes[0], name="p2", pool=True)]
    canary = replace(landscapes[2], name="isle", source="local", laz_dir="E:/clouds/isle")
    chosen = [*landscapes[:2], canary, *pool]

    def plan(kinds):
        return plan_structure(chosen, experiments=("scaling-origin",), models=kinds, test_only=(), cos_path="x",
                              data_root="x")

    for kinds in (("mlp",), ("net",)):
        with pytest.raises(ConfigError, match=r"local:E:/clouds/isle.*no pool landscape.*--registry"):
            plan(kinds)
    assert plan(("trees",)).experiments == ("scaling-origin",)
    assert plan(("ridge", "mlp")).models == ("ridge", "mlp")  # several kinds: scaling-origin fits trees
    plain = [*landscapes[:2], *pool]  # every panel survey has pool landscapes
    assert plan_structure(plain, experiments=("scaling-origin",), models=("mlp",), test_only=(), cos_path="x",
                          data_root="x").pool == ("p1", "p2")
