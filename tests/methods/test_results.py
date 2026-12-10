import pytest

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure.heldout import unseen_landscape
from structure_from_embeddings.methods.results import summarise


def test_summarise_averages_over_test_landscapes(data) -> None:
    results, _ = unseen_landscape(data, embedding_columns(data), ("ridge",), n_boot=0)
    table = summarise(results, "unseen", "rmse")
    assert set(table.columns) == {"cover", "height", "shrub"}
    expected = results[(results["target"] == "cover") & (results["metric"] == "rmse")]["value"].mean()
    assert table["cover"].iloc[0] == pytest.approx(expected)
