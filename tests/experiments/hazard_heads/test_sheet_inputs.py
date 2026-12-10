"""The inputs of the map sheet: predictions by cell or by row of a cells table, landscape cells and the note."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.experiments.hazard_heads import sheet_inputs, variants
from structure_from_embeddings.experiments.hazard_heads.roots import HeadRoots

from .synthetic import PANEL, RESERVE, cells


def _meta(tmp_path: Path) -> Path:
    """A cells table of panel and reserve landscapes in several row groups."""
    panel, _ = cells(PANEL, 1, True)
    reserve, _ = cells(RESERVE, 2, False)
    meta = pd.concat([panel, reserve], ignore_index=True)
    path = tmp_path / "c_meta.parquet"
    meta.to_parquet(path, index=False, row_group_size=50)
    return path


def test_predictions_by_row_of_a_cells_table(tmp_path: Path) -> None:
    meta_path = _meta(tmp_path)
    meta = pd.read_parquet(meta_path)
    rows = np.array([200, 3, 77, 151, 0])  # out of order, across row groups
    hat = pd.DataFrame({"cover_hat": [0.1, 0.2, 0.3, 0.4, 0.5], "height_hat": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=rows)
    hat.to_parquet(tmp_path / "hat_x.parquet")
    found = sheet_inputs.read_predictions(tmp_path / "hat_x.parquet", meta_path)
    expected = meta.iloc[rows].reset_index(drop=True)
    assert found["landscape"].tolist() == expected["landscape"].tolist()
    assert found["cell_id"].tolist() == [f"{n}:r{r}:c{c}" for n, r, c in
                                         zip(expected["landscape"], expected["row"], expected["col"], strict=True)]
    assert np.allclose(found["cover"], expected["cover"]) and found["cover_hat"].tolist() == hat["cover_hat"].tolist()
    assert found["forest_type"].tolist() == expected["type"].fillna("").tolist()
    with pytest.raises(ConfigError, match="--cells-meta"):
        sheet_inputs.read_predictions(tmp_path / "hat_x.parquet")
    hat.set_axis([0, 1, 2, 3, 10_000]).to_parquet(tmp_path / "far.parquet")
    with pytest.raises(DataError, match="rows up to 10000"):
        sheet_inputs.read_predictions(tmp_path / "far.parquet", meta_path)


def test_predictions_by_cell_and_the_names_of_the_test_in_space(tmp_path: Path) -> None:
    space = pd.DataFrame({"cell_id": ["a:r0:c0", "b:r1:c2"], "pred_cover": [0.3, 0.6], "pred_height": [4.0, 9.0]})
    space.to_parquet(tmp_path / "cells.parquet")
    found = sheet_inputs.read_predictions(tmp_path / "cells.parquet")
    assert found["landscape"].tolist() == ["a", "b"] and found["height_hat"].tolist() == [4.0, 9.0]
    space.drop(columns="pred_height").to_parquet(tmp_path / "half.parquet")
    with pytest.raises(DataError, match="no columns height_hat"):
        sheet_inputs.read_predictions(tmp_path / "half.parquet")


def test_the_landscape_cells_with_and_without_a_reference(tmp_path: Path, data_root: Path, landscapes) -> None:
    north = landscapes[0]
    roots = HeadRoots(data=(data_root,), reference=tmp_path, yearly=None)
    plain = sheet_inputs.landscape_cells(north, roots)
    assert (plain["forest_type"] == "").all() and {"x_center", "y_center", "cover", "height"} <= set(plain.columns)
    (tmp_path / "north").mkdir()
    codes = np.where(plain.index % 2 == 0, "5.1.2.1", "1.1.1.1")  # maritime pine, built-up
    pd.DataFrame({"cell_id": plain["cell_id"], "cos_n4": codes}).to_parquet(tmp_path / "north" / "reference_40m.parquet")
    typed = sheet_inputs.landscape_cells(north, roots)
    assert typed["forest_type"].tolist() == np.where(plain.index % 2 == 0, "maritime_pine", "").tolist()
    assert sheet_inputs.terrain_file("north", roots) is None


def test_the_note_from_the_run_record(tmp_path: Path) -> None:
    meta_path = _meta(tmp_path)
    predictions = pd.DataFrame({"landscape": PANEL})
    record = tmp_path / "hat_mlp_full.json"
    record.write_text(json.dumps({"minutes": 3, "spec": {"kind": "mlp", "base": "c_", "x": ["emb", "ctx"]}}))
    note = sheet_inputs.prediction_note(record, predictions, PANEL[0], "Panel 0", meta_path)
    assert note.startswith("Predicted by a neural network on the satellite embeddings with neighbourhood, fitted in "
                           "5 folds")
    assert "mlp_full" not in note and sheet_inputs.record_head(record) == "mlp_full"
    assert note.endswith("fitted on the 8 landscapes of the other folds and 4 reserve landscapes; this landscape was "
                         "not used in training.")
    space = tmp_path / "manifest.json"
    space.write_text(json.dumps({"command": "evaluate hazard", "config": {"model": "trees", "predictors": "embeddings"}}))
    spaced = sheet_inputs.prediction_note(space, predictions, "p01", "P1")
    assert spaced.startswith("Predicted by gradient-boosted trees on the satellite embeddings, each landscape held out")
    assert spaced.endswith("a model fitted on the other 9 landscapes; this landscape was not used in training.")
    assert "a model fitted on the other 9 landscapes" in spaced and sheet_inputs.record_head(space) is None
    assert "not recorded" in sheet_inputs.prediction_note(tmp_path / "none.json", predictions, "p01", "P1")
    assert sheet_inputs.default_record(tmp_path / "hat_mlp_full.parquet") == record
    assert sheet_inputs.default_record(tmp_path / "cells.parquet") == space


def test_the_head_in_plain_words() -> None:
    words = sheet_inputs.head_words({"kind": "mlp", "x": ["emb", "type", "ctx", "fire", "terrain", "traj"]})
    assert words == ("Predicted by a neural network on the satellite embeddings with forest type, neighbourhood, "
                     "fire history, terrain and yearly trajectory")
    assert sheet_inputs.head_words({"fits": ["height"]}) == "Predicted by gradient-boosted trees on the satellite embeddings"
    assert sheet_inputs.head_words({"x": ["s2", "chm", "s2ctx"]}) == (
        "Predicted by gradient-boosted trees on a Sentinel-2 summary and the ETH canopy height map with Sentinel-2 "
        "neighbourhood")
    assert set(sheet_inputs.BLOCK_WORDS) >= set(variants.BLOCKS)
    assert set(sheet_inputs.MODEL_WORDS) >= set(variants.KINDS)
