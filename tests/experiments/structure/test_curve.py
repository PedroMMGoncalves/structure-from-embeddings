import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import curve as curve_module
from structure_from_embeddings.experiments.structure.heldout import unseen_landscape


def test_learning_curve_has_one_row_per_step(data) -> None:
    curve = curve_module.learning_curve(data, embedding_columns(data), ("ridge",), subsets=2)
    cover = curve[(curve["target"] == "cover") & (curve["metric"] == "rmse")]
    assert sorted(cover["k"].unique()) == [1, 2]
    assert len(cover) == 6  # three test landscapes x two steps
    assert (cover["value"] > 0).all()
    with pytest.raises(DataError, match="three"):
        curve_module.learning_curve(data[data["landscape"] != "south"], embedding_columns(data))


def test_learning_curve_probe_matches_the_fitted_ridge_model(data) -> None:
    # at the last step the curve trains on all other landscapes, exactly as the unseen test
    features = embedding_columns(data)
    curve = curve_module.learning_curve(data, features, ("ridge",), subsets=2)
    unseen, _ = unseen_landscape(data, features, ("ridge",), n_boot=0)
    last = curve[curve["k"] == 2].set_index(["test", "target", "metric"])["value"]
    reference = unseen.set_index(["test", "target", "metric"])["value"]
    assert len(last) == len(reference)
    assert (last - reference.loc[last.index]).abs().max() < 1e-6
