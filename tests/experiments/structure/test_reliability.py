import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import reliability as experiment
from structure_from_embeddings.methods import models


def test_reliability_reports_disagreement_and_separates_test_only(data) -> None:
    features = embedding_columns(data)
    results = experiment.reliability(
        data, features, test_only=["south"], kind="ridge", members=3, max_train_cells=500
    )
    assert set(results["experiment"]) == {"reliability"}
    assert set(results["test"]) == {"north", "centre", "south"}
    roles = results.drop_duplicates("test").set_index("test")["predictors"]
    assert roles["south"] == "test-only" and roles["north"] == "unseen"
    metrics = set(results["metric"])
    assert metrics == {"disagreement", "error", "spearman", "error_ratio", "capture"}
    capture = results[results["metric"] == "capture"]["value"]
    assert capture.between(0.0, 1.0).all()
    assert (results[results["metric"] == "disagreement"]["value"] >= 0).all()


def test_reliability_never_trains_on_the_test_landscape_or_test_only(data, monkeypatch) -> None:
    seen: list[tuple[set, set]] = []
    original = models.fit_predict

    def spy(kind, train, test, features, *args, **kwargs):
        seen.append((set(train["landscape"]), set(test["landscape"])))
        return original(kind, train, test, features, *args, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    experiment.reliability(
        data, embedding_columns(data), test_only=["south"], kind="ridge", members=2,
        max_train_cells=300,
    )
    assert len(seen) == 6
    for train, test in seen:
        assert "south" not in train and not (train & test)


def test_reliability_needs_two_training_landscapes(data) -> None:
    with pytest.raises(DataError, match="two"):
        experiment.reliability(
            data, embedding_columns(data), test_only=["centre", "south"], members=2
        )
