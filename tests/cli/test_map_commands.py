"""The map commands, run through the CLI on the synthetic landscapes."""

import json
import re

import numpy as np
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.base.errors import MissingDependencyError
from structure_from_embeddings.cli import app
from structure_from_embeddings.data.embeddings import embedding_columns

rasterio = pytest.importorskip("rasterio")


BOX = (-8.10, 40.00, -8.09, 40.01)


@pytest.fixture
def fake_embeddings(data, monkeypatch):
    """Embeddings for the target box: rows drawn from the synthetic landscapes."""
    features = embedding_columns(data)
    calls: list[dict] = []

    def embedding_table(rows, cols, **kwargs):
        calls.append(kwargs)
        table = data[features].sample(len(rows), random_state=0, replace=True).reset_index(drop=True)
        table.iloc[0] = np.nan  # one cell without coverage
        return table

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)
    return calls


def _registry(tmp_path, *, south: str = "") -> str:
    registry = tmp_path / "landscapes.yaml"
    registry.write_text(
        "landscapes:\n"
        "  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        f"  south: {{year: 2024, bbox: [-8.1, 38.0, -8.0, 38.1]{south}}}\n"
        "  unbuilt: {year: 2024, bbox: [-7.1, 38.0, -7.0, 38.1]}\n",
        encoding="utf-8",
    )
    return str(registry)


def test_predict_skips_the_quicklook_without_matplotlib(data_root, tmp_path, fake_embeddings, monkeypatch) -> None:
    import sys

    from structure_from_embeddings.figures import structure

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    # the figure path reports the missing package with its extra (not an ImportError) ...
    with pytest.raises(MissingDependencyError, match=r"structure-from-embeddings\[figures\]"):
        structure.prediction_quicklook(tmp_path / "x.tif", tmp_path / "x.png", title="x", command="sfe map predict")
    # ... and the predict command still writes the map, skipping only the picture
    output = tmp_path / "box.tif"
    result = CliRunner().invoke(
        app,
        ["map", "predict", "--bbox", ",".join(str(v) for v in BOX), "--year", "2023", "--output", str(output),
         "--registry", _registry(tmp_path), "--data-root", str(data_root), "--model", "ridge"],
    )
    assert result.exit_code == 0, result.output
    assert output.is_file() and output.with_suffix(".json").is_file()
    assert not output.with_suffix(".png").exists()
    assert "matplotlib is not installed; no quicklook image written" in result.output


def test_cli_predict(data_root, tmp_path, fake_embeddings) -> None:
    common = ["--registry", _registry(tmp_path), "--data-root", str(data_root), "--model", "ridge"]
    output = tmp_path / "cli.tif"
    ok = CliRunner().invoke(
        app,
        ["map", "predict", "--bbox", ",".join(str(v) for v in BOX), "--year", "2023",
         "--output", str(output), *common],
    )
    assert ok.exit_code == 0, ok.output
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["training_landscapes"] == ["north", "centre", "south"]  # unbuilt one skipped
    manifest = json.loads((tmp_path / "cli.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "map predict" and manifest["status"] == "success"
    assert manifest["config"]["training"] == ["north", "centre", "south"]
    assert manifest["seeds"] == {"typology": 0, "training_sample": 0} and manifest["routing"] == {"model": "ridge"}
    assert {"map", "sidecar", "types"} <= set(manifest["outputs"])
    bad = CliRunner().invoke(
        app, ["map", "predict", "--bbox", "1,2,3", "--year", "2023", "--output", str(tmp_path / "bad.tif"), *common]
    )
    assert bad.exit_code == 2
    assert not (tmp_path / "bad.manifest.json").exists()  # the box is refused before the run opens
    explicit = CliRunner().invoke(
        app,
        ["map", "predict", "--bbox", ",".join(str(v) for v in BOX), "--year", "2023",
         "--output", str(output), "--train-on", "unbuilt", *common],
    )
    assert explicit.exit_code == 3  # asked for by name, so its absence is an error


def test_cli_train_then_predict_with_the_model_file(data_root, tmp_path, fake_embeddings, monkeypatch) -> None:
    from structure_from_embeddings.figures import structure

    titles: list[str] = []

    def quicklook(geotiff, path, *, title, command):
        titles.append(title)
        return path

    monkeypatch.setattr(structure, "prediction_quicklook", quicklook)
    common = ["--registry", _registry(tmp_path, south=", test_only: true"), "--data-root", str(data_root)]
    model_path = tmp_path / "model.joblib"
    trained = CliRunner().invoke(
        app, ["map", "train", "--output", str(model_path), "--model", "ridge", *common]
    )
    assert trained.exit_code == 0, trained.output
    assert "2 landscape(s)" in trained.output  # neither the test-only nor the unbuilt landscape is trained on
    manifest = json.loads((tmp_path / "model.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "map train" and manifest["status"] == "success"
    assert manifest["config"]["training"] == ["north", "centre"] and set(manifest["outputs"]) == {"model"}
    output = tmp_path / "from_file.tif"
    box = ",".join(str(v) for v in BOX)
    mapped = CliRunner().invoke(
        app,
        ["map", "predict", "--bbox", box, "--year", "2023", "--output", str(output),
         "--model-file", str(model_path), "--model", "trees", *common],
    )
    assert mapped.exit_code == 0, mapped.output
    assert "using a ridge model" in mapped.output and "training ridge" not in mapped.output
    manifest = json.loads((tmp_path / "from_file.manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["model_file"] == str(model_path) and manifest["seeds"] == {}
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["training_landscapes"] == ["north", "centre"]
    # the picture is titled from the sidecar: the kind of the loaded model, not --model
    assert titles == ["Predicted canopy structure, 2023 (ridge model)"]
    assert structure.prediction_title(tmp_path / "absent.json") == "Predicted canopy structure"
    missing = CliRunner().invoke(
        app,
        ["map", "predict", "--bbox", box, "--year", "2023", "--output", str(output),
         "--model-file", str(tmp_path / "none.joblib"), *common],
    )
    assert missing.exit_code == 3
    # the model file is read inside the run: its error leaves an error manifest
    manifest = json.loads((tmp_path / "from_file.manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "error" and manifest["extra"]["exception_type"] == "DataError"


def test_map_group_lists_hazard_and_its_cuts_equal_the_rule_defaults() -> None:
    import typer.main

    from structure_from_embeddings.methods.hazard import COVER_CUT, HEIGHT_CUT

    from .helpers import plain

    shown = CliRunner().invoke(app, ["map", "--help"], terminal_width=200)
    assert shown.exit_code == 0, shown.output
    assert re.search(r"(?<![\w-])hazard(?![\w-])", plain(shown.output))
    command = typer.main.get_command(app).commands["map"].commands["hazard"]
    defaults = {option: p.default for p in command.params for option in p.opts}
    assert defaults["--cover-cut"] == COVER_CUT == 0.5
    assert defaults["--height-cut"] == HEIGHT_CUT == 8.0
    assert defaults["--cos"] is None  # resolved from the data root at run time


def test_predict_reports_its_own_errors(tmp_path, monkeypatch) -> None:
    """A ValueError raised after --bbox is parsed is not reported as a bad --bbox: it keeps its traceback (exit 1)."""
    from structure_from_embeddings.maps import model_folder, predict

    def fails(*args, **kwargs):
        raise ValueError("a defect inside the prediction")

    monkeypatch.setattr(model_folder, "load_trained", lambda path: None)
    monkeypatch.setattr(predict, "predict_box", fails)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"")
    result = CliRunner().invoke(app, ["map", "predict", "--bbox", ",".join(str(v) for v in BOX), "--year", "2023",
                                      "--model-file", str(model), "--output", str(tmp_path / "map.tif")])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, ValueError) and "--bbox" not in result.output
