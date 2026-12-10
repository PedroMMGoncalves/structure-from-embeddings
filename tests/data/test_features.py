import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.data.features import (
    EXTRA_TABLE,
    add_extra_features,
    neighbourhood_means,
)
from structure_from_embeddings.methods.predictors import feature_sets


def test_neighbourhood_means_use_the_eight_neighbours_within_each_landscape() -> None:
    rows, cols = np.mgrid[0:3, 0:3]
    one = pd.DataFrame({"landscape": "a", "row": rows.ravel(), "col": cols.ravel(),
                        "v": np.arange(9, dtype=float)})
    two = pd.DataFrame({"landscape": "b", "row": [0], "col": [0], "v": [100.0]})
    data = pd.concat([one, two], ignore_index=True)
    out = neighbourhood_means(data, ["v"])
    assert list(out.columns) == ["nb_v"]
    assert out.loc[4, "nb_v"] == pytest.approx(np.mean([0, 1, 2, 3, 5, 6, 7, 8]))  # centre
    assert out.loc[0, "nb_v"] == pytest.approx(np.mean([1, 3, 4]))  # corner
    assert out.loc[9, "nb_v"] == 100.0  # a lone cell keeps its own value; landscapes never mix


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


def test_add_extra_features_joins_tables_and_builds_the_sets(data, tmp_path) -> None:
    dirs = _write_extra(data, tmp_path)
    extended = add_extra_features(data, dirs)
    assert len(extended) == len(data)
    sets = feature_sets(extended)
    assert set(sets) == {
        "embeddings", "embeddings + context", "embeddings + texture",
        "multi-year embeddings", "multi-year + context + texture",
    }
    for columns in sets.values():
        assert all(c in extended.columns for c in columns)
        assert not extended[columns].isna().any().any()
    (tmp_path / "north" / EXTRA_TABLE).unlink()
    with pytest.raises(DataError, match="sfe data features"):
        add_extra_features(data, dirs)
