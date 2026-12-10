import ast
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.routing import map_kind
from structure_from_embeddings.experiments.structure import run
from structure_from_embeddings.figures import structure


def test_prediction_title_reads_the_sidecar(tmp_path) -> None:
    sidecar = tmp_path / "map.json"
    assert structure.prediction_title(sidecar) == "Predicted canopy structure"
    sidecar.write_text(json.dumps({"year": 2024, "model": "trees"}), encoding="utf-8")
    assert structure.prediction_title(sidecar) == "Predicted canopy structure, 2024 (trees model)"


def saved_cells(models: tuple[str, ...] = ("ridge", "trees")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """cells.parquet and types.csv of a run: north unseen, isle transfer, one block per model in ``models``."""
    rng = np.random.default_rng(0)
    rows, cols = (a.ravel() for a in np.mgrid[0:6, 0:5])
    blocks = []
    for experiment, name in (("unseen", "north"), ("transfer", "isle")):
        for model in models:
            n = rows.size
            cover, height = rng.uniform(0, 1, n), rng.uniform(2, 25, n)
            blocks.append(pd.DataFrame({
                "experiment": experiment, "landscape": name, "model": model,
                "cell_id": [f"{name}:r{r}:c{c}" for r, c in zip(rows, cols, strict=True)], "row": rows, "col": cols,
                "cover": cover, "height": height, "shrub": rng.uniform(0, 1, n), "stype": rng.integers(0, 3, n),
                "pred_cover": cover * 0.9, "pred_height": height + 1, "pred_shrub": rng.uniform(0, 1, n),
                "pred_stype": rng.integers(0, 3, n),
            }))
    types = pd.DataFrame({"cells": [10, 10, 10], "height": [3.0, 9.0, 18.0], "cover": [0.1, 0.4, 0.8],
                          "shrub": [0.2, 0.1, 0.05]}, index=pd.Index([0, 1, 2], name="stype"))
    return pd.concat(blocks, ignore_index=True), types


def test_saved_cells_give_the_maps_of_the_evaluate_run(tmp_path, monkeypatch) -> None:
    cells, types = saved_cells()
    calls = []
    monkeypatch.setattr(structure, "landscape_maps", lambda *args, **kwargs: calls.append((args, kwargs)))
    structure.saved_landscape_maps(cells, types, tmp_path / "maps.png", landscape="isle", model=None,
                                   label="Isle", title=None, command="sfe figures landscape-maps")
    (block, predictions, table, path), options = calls[0]
    assert block["model"].unique().tolist() == ["trees"]  # map_kind: trees when the run fitted it
    assert block["row"].tolist() == cells[(cells.landscape == "isle") & (cells.model == "trees")]["row"].tolist()
    assert np.array_equal(predictions["height"], block["pred_height"].to_numpy())
    assert set(predictions) == {"cover", "height", "shrub", "stype"} and table is types
    assert options["title"] == "Isle: LiDAR against a model trained elsewhere"
    assert options["prediction_label"] == structure.HELD_OUT_MAPS["transfer"][1]
    structure.saved_landscape_maps(cells, types, tmp_path / "maps.png", landscape="north", model="ridge",
                                   label="North", title="Mine", command="sfe figures landscape-maps")
    assert calls[1][0][0]["model"].unique().tolist() == ["ridge"] and calls[1][1]["title"] == "Mine"


def test_the_default_model_is_the_first_of_the_runs_models_without_trees(tmp_path, monkeypatch) -> None:
    # --models ridge,mlp: the evaluate run maps ridge (map_kind of the --models order), not the alphabetical mlp
    cells, types = saved_cells(models=("ridge", "mlp"))
    calls = []
    monkeypatch.setattr(structure, "landscape_maps", lambda *args, **kwargs: calls.append((args, kwargs)))
    structure.saved_landscape_maps(cells, types, tmp_path / "maps.png", landscape="north", model=None,
                                   label="North", title=None, command="sfe figures landscape-maps")
    assert calls[0][0][0]["model"].unique().tolist() == [map_kind(["ridge", "mlp"])] == ["ridge"]


def test_the_map_texts_are_those_of_the_structure_run() -> None:
    strings = {node.value for node in ast.walk(ast.parse(inspect.getsource(run)))
               if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    for title, label in structure.HELD_OUT_MAPS.values():
        assert title in strings and label in strings


def test_saved_cells_name_what_is_missing(tmp_path) -> None:
    cells, types = saved_cells()
    for landscape, model, message in (("south", None, "the run saved north, isle"),
                                      ("north", "net", "the run saved ridge, trees")):
        with pytest.raises(DataError, match=message):
            structure.saved_landscape_maps(cells, types, tmp_path / "x.png", landscape=landscape, model=model,
                                           label=landscape, title=None, command="sfe figures landscape-maps")
    with pytest.raises(DataError, match="no columns pred_stype"):
        structure.saved_landscape_maps(cells.drop(columns="pred_stype"), types, tmp_path / "x.png",
                                       landscape="north", model=None, label="North", title=None,
                                       command="sfe figures landscape-maps")


def test_saved_landscape_maps_draw(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    cells, types = saved_cells()
    path = structure.saved_landscape_maps(cells, types, tmp_path / "maps.png", landscape="north", model=None,
                                          label="North", title=None, command="sfe figures landscape-maps")
    assert path.stat().st_size > 10_000


def test_curve_figure_draws_every_model(tmp_path, monkeypatch) -> None:
    """Four model kinds draw four mean lines, each in its own colour."""
    pytest.importorskip("matplotlib")
    drawn = []
    save = structure.save

    def keep(fig, path, command):
        drawn.append(fig)
        return save(fig, path, command)

    monkeypatch.setattr(structure, "save", keep)
    rows = [{"model": model, "target": target, "metric": metric, "k": k, "test": test, "value": 0.1 * k}
            for model in ("ridge", "trees", "mlp", "net")
            for target, metric in (("cover", "rmse"), ("height", "rmse"), ("stype", "exact"))
            for k in (2, 3) for test in ("a", "b")]
    structure.learning_curve_figure(pd.DataFrame(rows), tmp_path / "curve.png", title="Curve", command="test")
    for ax in drawn[0].axes:
        means = [line for line in ax.get_lines() if line.get_label() in structure.MODEL_LABELS.values()]
        assert sorted(line.get_label() for line in means) == sorted(structure.MODEL_LABELS.values())
        assert len({line.get_color() for line in means}) == 4


def test_layer_figure_takes_one_colour_per_subset(tmp_path) -> None:
    """The layer figure has three subsets, fewer than the palette's colours."""
    pytest.importorskip("matplotlib")
    rows = [{"metric": metric, "predictors": subset, "target": layer, "value": 0.5}
            for metric in ("r2_embeddings", "r2_beyond_height") for subset in ("all", "open", "closed")
            for layer in ("0p5_2", "2_4")]
    drawn = structure.layer_skill_figure(pd.DataFrame(rows), tmp_path / "layers.png", title="Layers", command="test")
    assert drawn.is_file()
