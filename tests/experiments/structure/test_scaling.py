from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import scaling as experiment
from structure_from_embeddings.experiments.structure.run import plan_structure, run_structure
from structure_from_embeddings.methods import models


def _evaluate(landscapes, data_root, *, experiments, models, test_only=(), max_train_cells=6000, **options):
    """plan_structure and run_structure as the command calls them, quietly."""
    plan = plan_structure(
        landscapes, experiments=experiments, models=models, test_only=test_only, cos_path="unused.gpkg",
        data_root=data_root,
    )
    return run_structure(plan, data_root, max_train_cells=max_train_cells, log=lambda _text: None, **options)


def test_scaling_trains_on_the_pool_and_scores_the_panel(data, monkeypatch) -> None:
    seen = []
    original = models.fit_predict

    def spy(kind, train, test, features, *args, **kwargs):
        seen.append((set(train["landscape"]), set(test["landscape"])))
        return original(kind, train, test, features, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    results = experiment.scaling(
        data, embedding_columns(data), pool=["north", "centre"], panel=["south"],
        steps=(1, 2), repeats=2, kind="ridge", max_train_cells=300,
    )
    assert len(seen) == 3  # two draws of one landscape, one of the whole pool
    assert all(train <= {"north", "centre"} and test == {"south"} for train, test in seen)
    assert set(results["k"]) == {1, 2} and set(results["test"]) == {"south"}
    groups = results[results["target"] == "cover groups"]["value"]
    assert groups.between(0, 1).all()
    with pytest.raises(DataError):
        experiment.scaling(data, embedding_columns(data), pool=["south"], panel=["south"])


def test_pool_landscapes_train_the_scaling_test_only(landscapes, data_root) -> None:
    marked = [replace(ls, pool=True) if ls.name == "north" else ls for ls in landscapes]
    run = _evaluate(
        marked, data_root, experiments=("within", "scaling"), models=("ridge",), max_train_cells=300,
        block_size_m=800.0, buffer_m=200.0,
    )
    assert set(run.inputs) == {"north", "centre", "south"}  # the pool landscape's table is read too
    results = run.results
    within = results[results["experiment"] == "within"]
    assert "north" not in set(within["test"])
    scaled = results[results["experiment"] == "scaling"]
    assert set(scaled["test"]) == {"centre", "south"} and set(scaled["k"]) == {1}
    without = _evaluate(
        marked, data_root, experiments=("within",), models=("ridge",),
        block_size_m=800.0, buffer_m=200.0,
    ).results
    assert "north" not in set(without["test"])
    assert isinstance(np.asarray(within["value"]), np.ndarray) and isinstance(results, pd.DataFrame)


def test_scaling_with_origin_features_runs_beside_plain_scaling(landscapes, data_root) -> None:
    marked = [replace(ls, pool=True) if ls.name == "north" else ls for ls in landscapes]
    results = _evaluate(
        marked, data_root, experiments=("scaling", "scaling-origin"), models=("ridge",),
        max_train_cells=300,
    ).results
    assert {"scaling", "scaling-origin"} <= set(results["experiment"])


def test_scaling_records_the_type_to_group_map(data, landscapes, data_root) -> None:
    # scaling takes the group of each structure type's mean cover on the panel; the map is returned with the
    # scores, logged, and recorded in the run's parameters under the name of the scaling run
    from structure_from_embeddings.data.targets import COVER_GROUPS, GROUP_NAMES, type_groups

    groups = type_groups(data[data["landscape"].isin(["south"])])
    expected = {str(t): GROUP_NAMES[g] for t, g in enumerate(groups)}
    logged: list[str] = []
    results = experiment.scaling(
        data, embedding_columns(data), pool=["north", "centre"], panel=["south"],
        steps=(1,), repeats=1, kind="ridge", max_train_cells=300, log=logged.append,
    )
    assert results.attrs["cover_group_of_type"] == expected
    assert any("cover group" in line and str(expected) in line for line in logged)

    marked = [replace(ls, pool=True) if ls.name == "north" else ls for ls in landscapes]
    run = _evaluate(marked, data_root, experiments=("scaling",), models=("ridge",), max_train_cells=300)
    # the panel is every landscape that is not in the pool (centre and south), whose types are the run's types
    assert set(run.results[run.results["experiment"] == "scaling"]["test"]) == {"centre", "south"}
    by_mean = np.digitize(run.types["cover"].to_numpy(), COVER_GROUPS)
    assert run.parameters["cover_group_of_type"] == {
        "scaling": {str(int(t)): GROUP_NAMES[g] for t, g in zip(run.types.index, by_mean, strict=True)}
    }
