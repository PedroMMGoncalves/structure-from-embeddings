import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.pairs import STRUCTURE_COLUMNS
from structure_from_embeddings.methods.predictors import (
    paired_embedding_bands,
    predictor_columns,
    update_inputs,
)


def test_space_test_accepts_predictor_sets() -> None:
    table = pd.DataFrame(columns=["cell_id", "ae_000", "ae_001", "te_000", "s2_blue_p10", "s2_red_med", "cover"])
    assert predictor_columns(table, "embeddings") == ["ae_000", "ae_001", "te_000"]
    assert predictor_columns(table, "alphaearth") == ["ae_000", "ae_001"]
    assert predictor_columns(table, "tessera") == ["te_000"]
    assert predictor_columns(table, "sentinel2") == ["s2_blue_p10", "s2_red_med"]
    with pytest.raises(ConfigError, match="unknown predictor set"):
        predictor_columns(table, "landsat")
    with pytest.raises(DataError, match="no sentinel2 columns"):
        predictor_columns(table.drop(columns=["s2_blue_p10", "s2_red_med"]), "sentinel2")


def test_update_inputs_follow_the_update_test_order() -> None:
    columns = ["cell_id", "new_ae_000", "new_te_000", "old_ae_000", "new_cover", "new_s2_blue", "new_ae_001"]
    bands = paired_embedding_bands(columns)
    assert bands == ["ae_000", "te_000", "ae_001"]
    structure = [f"old_{c}" for c in STRUCTURE_COLUMNS]
    assert structure[:3] == ["old_cover", "old_height", "old_shrub"]
    assert update_inputs(["ae_000", "te_000"]) == ["new_ae_000", "new_te_000", "old_ae_000", "old_te_000", *structure]


def test_origin_features_describe_the_survey(landscapes, data_root) -> None:
    from dataclasses import replace

    from structure_from_embeddings.data.loading import load_landscapes
    from structure_from_embeddings.methods.predictors import origin_features, survey_key

    marked = [replace(ls, pool=True) if ls.name == "north" else ls for ls in landscapes]
    by_name = {ls.name: ls for ls in marked}
    data, columns = origin_features(load_landscapes(marked, data_root), by_name)
    assert columns == ["origin_survey_0", "origin_density", "origin_year"]
    assert survey_key(marked[0]) == "dgt:dgt"
    assert (data["origin_survey_0"] == 1.0).all()  # all the test landscapes share one survey
    per_landscape = data.groupby("landscape")["origin_density"].nunique()
    assert (per_landscape == 1).all() and (data["origin_density"] > 0).all()

def test_origin_features_of_test_landscapes_do_not_read_their_lidar(landscapes, data_root) -> None:
    # review F07: the density of a survey comes from its pool landscapes; tripling the returns of the
    # landscapes that are tested leaves their origin columns unchanged
    from dataclasses import replace

    from structure_from_embeddings.data.loading import load_landscapes
    from structure_from_embeddings.methods.predictors import CELL_AREA_M2, origin_features

    marked = [replace(ls, pool=True) if ls.name == "north" else ls for ls in landscapes]
    by_name = {ls.name: ls for ls in marked}
    data = load_landscapes(marked, data_root)
    counts = [c for c in data.columns if c.startswith("n_all_")]
    tripled = data.copy()
    tested = tripled["landscape"] != "north"
    tripled.loc[tested, counts] = tripled.loc[tested, counts] * 3
    plain, columns = origin_features(data, by_name)
    moved, _ = origin_features(tripled, by_name)
    pd.testing.assert_frame_equal(plain[columns], moved[columns])
    north = data.loc[data["landscape"] == "north", counts].sum(axis=1) / CELL_AREA_M2
    assert (plain["origin_density"] == north.median()).all()  # one survey: the median of its one pool landscape
    # a survey without pool landscapes has no density
    other = {**by_name, "south": replace(by_name["south"], source="local", laz_dir="clouds")}
    alone, _ = origin_features(data, other)
    assert alone.loc[alone["landscape"] == "south", "origin_density"].isna().all()
    assert alone.loc[alone["landscape"] != "south", "origin_density"].notna().all()
