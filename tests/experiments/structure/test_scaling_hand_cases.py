"""The scaling test on hand cases: an oracle model and a cap that binds (review 7.1, 7.2)."""

import numpy as np

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import scaling as experiment
from structure_from_embeddings.methods import models


def test_the_true_values_score_exactly_and_a_cap_of_50_trains_on_50_cells_a_landscape(data, monkeypatch) -> None:
    trained: list[tuple[int, dict[str, int]]] = []

    def oracle(kind, train, test, features, *args, **kwargs):
        trained.append((len(train), train["landscape"].value_counts().to_dict()))
        return {t: test[t].to_numpy() for t in ("cover", "height", "shrub", "stype")}

    monkeypatch.setattr(models, "fit_predict", oracle)
    results = experiment.scaling(data, embedding_columns(data), pool=["north", "centre"], panel=["south"],
                                 steps=(1, 2), repeats=2, kind="ridge", max_train_cells=50)
    # two draws of one landscape and the whole pool once, each landscape capped at 50 of its 3600 cells
    assert [size for size, _ in trained] == [50, 50, 100]
    assert all(set(counts.values()) == {50} for _, counts in trained)
    assert sorted(results["k"].unique()) == [1, 2]
    by_metric = results.groupby(["target", "metric"])["value"]
    assert (by_metric.min() == by_metric.max()).all()  # every draw scores the same
    value = by_metric.first()
    assert value[("stype", "exact")] == 1.0 and value[("stype", "within_one")] == 1.0
    assert value[("cover groups", "exact")] == 1.0
    for target in ("cover", "height", "shrub"):
        assert value[(target, "rmse")] == 0.0 and value[(target, "r2")] == 1.0
    assert np.isfinite(results["value"]).all()
