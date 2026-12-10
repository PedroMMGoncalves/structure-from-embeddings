from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import layers as layers_module
from structure_from_embeddings.experiments.structure.layers import LAYER_SEEDS

FOLDS = {"block_size_m": 800.0, "buffer_m": 200.0}


def test_layer_skill_separates_layers_explained_by_height_and_cover(data) -> None:
    layers = layers_module.layer_skill(
        data, embedding_columns(data), kind="ridge", seeds=(1977,), **FOLDS
    )
    assert set(layers["predictors"]) == {"all", "open", "closed"}
    assert set(layers["metric"]) == {"r2_embeddings", "r2_height_cover", "r2_beyond_height"}
    upper = layers[(layers["target"] == "8-16 m") & (layers["predictors"] == "all")]
    by_metric = upper.groupby("metric")["value"].mean()
    # the synthetic upper layers are a function of cover alone
    assert by_metric["r2_height_cover"] > 0.9
    assert by_metric["r2_beyond_height"] < 0.2


def test_layer_skill_seeds_name_their_constant() -> None:
    import inspect

    assert LAYER_SEEDS == (1977, 2024, 2025)
    assert inspect.signature(layers_module.layer_skill).parameters["seeds"].default is LAYER_SEEDS
