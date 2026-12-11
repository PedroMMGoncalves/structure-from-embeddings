"""`sfe map train` with a model folder, `map test`, `map models`, and products made with a model folder (T15-T17)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.maps import train as training
from structure_from_embeddings.maps.limits import LIMIT_TEXTS, UNTESTED, evidence_line

from .helpers import plain

UNTESTABLE = "2 landscapes: trained but not testable; its error is unknown"


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "cuda_available", lambda: False)


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    path = tmp_path / "landscapes.yaml"
    path.write_text(
        "landscapes:\n"
        "  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        "  south: {year: 2024, bbox: [-8.1, 38.0, -8.0, 38.1]}\n",
        encoding="utf-8",
    )
    return path


def _invoke(*arguments: str) -> object:
    return CliRunner().invoke(app, list(arguments))


def _train(registry: Path, data_root: Path, output: Path, *extra: str) -> object:
    return _invoke("map", "train", "--output", str(output), "--registry", str(registry), "--data-root",
                   str(data_root), *extra)


def test_train_writes_a_model_folder_with_its_card_and_test(tmp_path, registry, data_root) -> None:
    folder = tmp_path / "models" / "hgb.sfemodel"
    result = _train(registry, data_root, folder, "--model", "auto", "--params", "max_iter=30",
                    "--json-out", str(tmp_path / "train.json"))
    assert result.exit_code == 0, result.output
    record = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    assert record["family"]["id"] == "hgb" and record["family"]["chosen"] == "auto, no GPU"
    assert record["settings"]["max_iter"] == {"value": 30, "default": False}
    assert record["settings"]["learning_rate"] == {"value": 0.06, "default": True}
    out = json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))
    assert out["command"] == "map train" and out["status"] == "success" and len(out["summary"]) <= 6
    assert set(out["outputs"]) == {"model", "card", "card_json", "test"}
    assert out["summary"][0] == "family hgb (auto, no GPU); settings: max_iter=30 (others at their defaults)"
    assert out["summary"][2] == f"typology {record['typology']['id']}"
    assert out["test"]["landscapes"] == ["north", "centre", "south"] and "per_landscape" not in out["test"]
    assert out["limits"] == [LIMIT_TEXTS["L1"], evidence_line(out["test"])]
    assert out["warnings"] == ["few landscapes: wide ranges"]
    manifest = json.loads((folder / "train.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "map train" and manifest["status"] == "success"
    assert {"model.json", "estimator.joblib", "typology.json", "test.json", "card.md"} <= set(manifest["outputs"])
    assert manifest["extra"]["tested"] is True and manifest["seeds"]["bootstrap"] == 1977
    assert "family hgb (auto, no GPU)" in result.output


def test_two_landscapes_train_an_untested_model_with_exit_0(tmp_path, registry, data_root) -> None:
    folder = tmp_path / "two.sfemodel"
    result = _train(registry, data_root, folder, "--model", "ridge", "--train-on", "north,south",
                    "--json-out", str(tmp_path / "two.json"))
    assert result.exit_code == 0, result.output
    assert f"warning: {UNTESTABLE}" in result.output and not (folder / "test.json").exists()
    out = json.loads((tmp_path / "two.json").read_text(encoding="utf-8"))
    assert out["test"] is None and out["limits"][1] == UNTESTED and UNTESTABLE in out["warnings"]
    assert UNTESTABLE in json.loads((folder / "card.json").read_text(encoding="utf-8"))["untested_reason"]


def test_refusals_name_the_fix(tmp_path, registry, data_root) -> None:
    folder = str(tmp_path / "x.sfemodel")
    cases = [
        (["--model", "hgb", "--params", "depth=3"], 2,
         "Unknown setting 'depth' for hgb; allowed: max_iter, learning_rate, max_leaf_nodes, l2"),
        (["--model", "boost"], 2, "Unknown model family 'boost'"),
        (["--model", "ridge", "--params", "alpha"], 2, "settings are name=value; name=value"),
        (["--model", "ridge", "--test", "maybe"], 2, "--test must be one of unseen, none"),
        (["--model", "ridge", "--typology", str(tmp_path / "none.json")], 2, "does not exist"),
        (["--model", "ridge", "--confidence", "5"], 2, "--confidence goes with a model file"),
        (["--model", "ridge", "--forest-field", "kind"], 2, "go with --forest"),
    ]
    for extra, code, text in cases:
        result = _invoke("map", "train", "--output", folder, "--registry", str(registry), "--data-root",
                         str(data_root), *extra)
        assert result.exit_code == code and text in plain(result.output), (extra, result.output)
    unbuilt = tmp_path / "unbuilt.yaml"
    unbuilt.write_text("landscapes:\n  far: {year: 2024, bbox: [-7.1, 38.0, -7.0, 38.1]}\n", encoding="utf-8")
    for extra, text in ((["--train-on", "far"], "Landscapes not built under"), ([], "No built landscape to train on")):
        result = _invoke("map", "train", "--output", folder, "--registry", str(unbuilt), "--data-root", str(data_root),
                         "--model", "ridge", *extra)
        assert result.exit_code == 3 and text in plain(result.output), result.output
    joblib = str(tmp_path / "x.joblib")
    for extra, text in ((["--model", "hgb"], "--model hgb is saved as a model folder: give --output NAME.sfemodel"),
                        (["--model", "auto"], "--model auto is saved as a model folder"),
                        (["--params", "alpha=2"], "--params go with a model folder: give --output NAME.sfemodel"),
                        (["--test", "none"], "--test go with a model folder")):
        result = _invoke("map", "train", "--output", joblib, "--registry", str(registry), *extra)
        assert result.exit_code == 2 and text in plain(result.output), (extra, result.output)
    assert not Path(folder).exists() and not Path(joblib).exists()


def test_a_device_without_a_gpu_and_a_missing_extra_exit_2(tmp_path, registry, data_root, monkeypatch) -> None:
    from structure_from_embeddings.base import settings
    from structure_from_embeddings.maps import train
    from structure_from_embeddings.methods.families import base

    saved = settings.load_run_settings()
    monkeypatch.setattr(settings, "load_run_settings", lambda **_: type(saved)(**{**vars(saved), "device": "cuda"}))
    # torch installed and no GPU, whatever this machine has: a missing torch is reported first (below)
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(train, "cuda_available", lambda: False)
    result = _train(registry, data_root, tmp_path / "m.sfemodel", "--model", "mlp")
    assert result.exit_code == 2 and "Device cuda: no GPU found" in plain(result.output)
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: None if name == "torch" else object())
    result = _train(registry, data_root, tmp_path / "m.sfemodel", "--model", "net")
    assert result.exit_code == 2
    assert 'Family net needs the optional package torch: pip install "structure-from-embeddings[nn]"' in plain(
        result.output)
    # SPEC_v1 4.4, tool 2.1: the error of a family whose library is missing, before anything is read
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: None if name == "xgboost" else object())
    result = _train(registry, data_root, tmp_path / "x.sfemodel", "--model", "xgb")
    assert result.exit_code == 2 and not (tmp_path / "x.sfemodel").exists()
    assert 'Family xgb needs the optional package xgboost: pip install "structure-from-embeddings[xgboost]"' in plain(
        result.output)


def test_map_test_runs_the_test_again_and_refuses_what_it_cannot_test(tmp_path, registry, data_root) -> None:
    folder = tmp_path / "ridge.sfemodel"
    assert _train(registry, data_root, folder, "--model", "ridge", "--test", "none").exit_code == 0
    assert not (folder / "test.json").exists()
    assert "untested" in json.loads((folder / "card.json").read_text(encoding="utf-8"))["untested_reason"]
    result = _invoke("map", "test", "--model-file", str(folder), "--registry", str(registry), "--data-root",
                     str(data_root), "--json-out", str(tmp_path / "test.json"))
    assert result.exit_code == 0, result.output
    test = json.loads((folder / "test.json").read_text(encoding="utf-8"))
    record = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    assert test["model_sha256"] == record["sha256"] and test["landscapes"] == ["north", "centre", "south"]
    card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
    assert card["tested"] and card["test"]["rmse"] == test["rmse"]
    manifest = json.loads((folder / "test.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "map test" and "test.json" in manifest["outputs"]
    assert json.loads((tmp_path / "test.json").read_text(encoding="utf-8"))["test"]["rmse"] == test["rmse"]
    other = tmp_path / "other.yaml"
    other.write_text("landscapes:\n  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n", encoding="utf-8")
    result = _invoke("map", "test", "--model-file", str(folder), "--registry", str(other), "--data-root",
                     str(data_root))
    assert result.exit_code == 3
    assert "Training landscapes missing from the workspace registry: centre, south" in plain(result.output)
    two = tmp_path / "two.sfemodel"
    assert _train(registry, data_root, two, "--model", "ridge", "--train-on", "north,centre").exit_code == 0
    result = _invoke("map", "test", "--model-file", str(two), "--registry", str(registry), "--data-root",
                     str(data_root))
    assert result.exit_code == 2 and "Fewer than 3 training landscapes: no test is possible" in plain(result.output)


def test_map_models_lists_the_families_and_the_folders_newest_first(tmp_path, registry, data_root) -> None:
    models = tmp_path / "models"
    assert _train(registry, data_root, models / "a.sfemodel", "--model", "ridge", "--test", "none").exit_code == 0
    assert _train(registry, data_root, models / "b.sfemodel", "--model", "knn", "--train-on", "north,south"
                  ).exit_code == 0
    (models / "broken.sfemodel").mkdir()
    result = _invoke("map", "models", "--folder", str(models), "--json-out", str(tmp_path / "models.json"))
    assert result.exit_code == 0, result.output
    listed = json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))
    families = [item for item in listed["items"] if item["kind"] == "family"]
    folders = [item for item in listed["items"] if item["kind"] == "model"]
    assert [f["id"] for f in families] == ["ridge", "rf", "hgb", "xgb", "lgbm", "knn", "mlp", "net", "tabm",
                                           "temporal", "trees", "mlp-sk"]
    assert [f["id"] for f in families if f["auto"]] == ["hgb"]
    assert {s["name"] for s in families[2]["settings"]} == {"max_iter", "learning_rate", "max_leaf_nodes", "l2"}
    assert [m["name"] for m in folders] == ["b", "a"] and folders[0]["family"] == "knn"
    assert folders[1]["tested"] is False and listed["warnings"][0].startswith("broken.sfemodel")
    xgb = next(f for f in families if f["id"] == "xgb")
    assert xgb["extras"] == ["xgboost"] and xgb["device"] == "gpu-optional" and not xgb["auto"]
    assert xgb["available"] is (xgb["reason"] == "")  # what tool 2.1 shows for a family that cannot run


BOOSTER_FILES = ("estimator.json", "estimator.target0{s}", "estimator.target1{s}", "estimator.target2{s}",
                 "estimator.types{s}")


@pytest.mark.parametrize(("family_id", "params", "files", "tampered"), [
    ("lgbm", "n_estimators=10", [name.format(s=".txt") for name in BOOSTER_FILES], "estimator.target1.txt"),
    ("xgb", "n_estimators=10", [name.format(s=".json") for name in BOOSTER_FILES], "estimator.types.json"),
    ("tabm", "epochs=2; k=2; n_blocks=1; d_block=16", ["estimator.json", "estimator.pt"], "estimator.pt"),
])
def test_an_optional_family_trains_a_model_folder_whose_files_are_checked(family_id, params, files, tampered, tmp_path,
                                                                          registry, data_root, data,
                                                                          monkeypatch) -> None:
    """lgbm with LightGBM when it is installed; xgb and tabm on the stand-ins of their APIs when theirs are not."""
    from structure_from_embeddings.base.errors import DataError
    from structure_from_embeddings.maps.model_folder import load_model_folder
    from structure_from_embeddings.methods.families.registry import FAMILIES

    from ..methods import standins

    if not FAMILIES[family_id].available()[0]:
        if family_id == "lgbm" or (family_id == "tabm" and not FAMILIES["mlp"].available()[0]):
            pytest.skip(FAMILIES[family_id].available()[1])
        standins.install(monkeypatch, FAMILIES[family_id].requires[0][0])
    folder = tmp_path / f"{family_id}.sfemodel"
    result = _train(registry, data_root, folder, "--model", family_id, "--params", params)
    assert result.exit_code == 0, result.output
    record = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    assert sorted(record["estimator_files"]) == sorted(files)
    # the versions of the family's own packages (torch only for tabm)
    assert {name for name in record["versions"] if name not in ("package", "python", "numpy", "scikit-learn",
                                                                "joblib")} == {m for m, _ in FAMILIES[family_id].requires}
    assert (folder / "test.json").is_file() and record["device"] == "cpu" and record["family"]["id"] == family_id
    model = load_model_folder(folder)
    x = data[embedding_columns(data)].to_numpy(float)
    assert np.isfinite(model.models["cover"].predict(x)).all()
    (folder / tampered).write_bytes((folder / tampered).read_bytes() + b" ")
    with pytest.raises(DataError, match=f"{tampered} was changed after training"):
        load_model_folder(folder)


def test_a_model_on_the_typology_of_another_trains_on_its_codes(tmp_path, registry, data_root, data) -> None:
    from structure_from_embeddings.data import typology as typ
    from structure_from_embeddings.maps.model_folder import load_model_folder

    a, b = tmp_path / "a.sfemodel", tmp_path / "b.sfemodel"
    assert _train(registry, data_root, a, "--model", "ridge", "--test", "none").exit_code == 0
    first = typ.read_typology(a / "typology.json")
    result = _train(registry, data_root, b, "--model", "knn", "--train-on", "north,south", "--typology",
                    str(a / "typology.json"), "--test", "none")
    assert result.exit_code == 0, result.output
    pair = data[data["landscape"].isin(["north", "south"])]
    assert typ.fit_own(pair, ["north", "south"])["id"] != first["id"]  # an own fit would be another typology
    assert typ.read_typology(b / "typology.json") == first
    record = json.loads((b / "model.json").read_text(encoding="utf-8"))
    assert record["typology"]["id"] == first["id"] and record["typology"]["sha256"] == first["sha256"]
    assert record["family"]["id"] == "knn" and [ls["name"] for ls in record["landscapes"]] == ["north", "south"]
    # B trained on A's codes: its types are those of A's typology on B's cells
    expected = typ.type_stats(pair, typ.assign_types(first, pair))
    assert {t["code"]: t["training_cells"] for t in record["types"]} == {c: int(s["cells"]) for c, s in expected.items()}
    for entry in record["types"]:
        assert entry["height"] == pytest.approx(expected[entry["code"]]["height"])
    models = [load_model_folder(folder) for folder in (a, b)]
    assert np.array_equal(typ.assign_types(models[0].typology, data), typ.assign_types(models[1].typology, data))
    assert models[0].type_names() == models[1].type_names()  # one typology, one legend
    project = tmp_path / "project.sfemodel"
    assert _train(registry, data_root, project, "--model", "ridge", "--typology", "project", "--test", "none"
                  ).exit_code == 0
    assert typ.read_typology(project / "typology.json")["id"] == "project-2e1c13ba"
    assert json.loads((project / "model.json").read_text(encoding="utf-8"))["typology"]["id"] == "project-2e1c13ba"


def test_a_rerun_with_the_same_values_keeps_the_model(tmp_path, registry, data_root) -> None:
    folder = tmp_path / "m.sfemodel"
    run = ["--run-dir", str(folder / "_run")]
    first = CliRunner().invoke(app, [*run, "map", "train", "--output", str(folder), "--model", "ridge", "--registry",
                                     str(registry), "--data-root", str(data_root), "--test", "none"])
    assert first.exit_code == 0, first.output
    stamp = (folder / "model.json").stat().st_mtime_ns
    again = CliRunner().invoke(app, [*run, "map", "train", "--output", str(folder), "--model", "ridge", "--registry",
                                     str(registry), "--data-root", str(data_root), "--test", "none"])
    assert again.exit_code == 0 and "finished in an earlier run with the same values" in again.output
    assert (folder / "model.json").stat().st_mtime_ns == stamp
    changed = CliRunner().invoke(app, [*run, "map", "train", "--output", str(folder), "--model", "knn", "--registry",
                                       str(registry), "--data-root", str(data_root), "--test", "none"])
    assert changed.exit_code == 2 and "model" in plain(changed.output)


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


def test_a_retraining_that_stops_or_fails_leaves_every_file_of_the_earlier_model(tmp_path, registry, data_root,
                                                                                monkeypatch) -> None:
    from structure_from_embeddings.base.errors import DataError

    folder = tmp_path / "m.sfemodel"
    assert _train(registry, data_root, folder, "--model", "ridge", "--test", "none").exit_code == 0
    before = _files(folder)
    assert json.loads(before["train.manifest.json"])["status"] == "success"
    run = folder / "_run"  # where tool 2.1 keeps its run folder
    run.mkdir()
    (run / "cancel.request").write_text("{}", encoding="utf-8")
    stopped = CliRunner().invoke(app, ["--run-dir", str(run), "map", "train", "--output", str(folder), "--model", "knn",
                                       "--registry", str(registry), "--data-root", str(data_root), "--test", "none"])
    assert stopped.exit_code == 5, stopped.output
    assert _files(folder) == before  # train.manifest.json included
    manifest = json.loads((run / "train.manifest.json").read_text(encoding="utf-8"))  # the stopped run is recorded
    assert manifest["status"] == "partial" and manifest["config"]["model"] == "knn" and manifest["outputs"] == {}

    def broken(*_args, **_kwargs):
        raise DataError("a table could not be read")

    with monkeypatch.context() as patch:
        patch.setattr(training, "train_folder", broken)
        failed = _train(registry, data_root, folder, "--model", "knn", "--test", "none")
    assert failed.exit_code == 3, failed.output
    attempt = folder / "train.attempt.manifest.json"  # no run folder: the record of the failure is beside the model
    assert json.loads(attempt.read_text(encoding="utf-8"))["status"] == "error"
    assert {name: data for name, data in _files(folder).items() if name != attempt.name} == before
    assert _train(registry, data_root, folder, "--model", "knn", "--test", "none").exit_code == 0
    manifest = json.loads((folder / "train.manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "success" and manifest["config"]["model"] == "knn" and not attempt.exists()
    assert json.loads((folder / "model.json").read_text(encoding="utf-8"))["family"]["id"] == "knn"
    file_output = tmp_path / "file.sfemodel"
    file_output.write_text("not a folder", encoding="utf-8")
    refused = CliRunner().invoke(app, ["--run-dir", str(tmp_path / "file_run"), "map", "train", "--output",
                                       str(file_output), "--model", "ridge", "--registry", str(registry)])
    assert refused.exit_code == 2 and "the output must be a model folder" in plain(refused.output)


def test_a_test_that_stops_leaves_the_earlier_test_and_its_manifest(tmp_path, registry, data_root) -> None:
    folder = tmp_path / "m.sfemodel"
    assert _train(registry, data_root, folder, "--model", "ridge").exit_code == 0
    retest = ["map", "test", "--model-file", str(folder), "--registry", str(registry), "--data-root", str(data_root)]
    run = folder / "_run"
    assert CliRunner().invoke(app, ["--run-dir", str(run), *retest]).exit_code == 0
    assert (folder / "test.manifest.json").is_file() and (run / "test.manifest.json").is_file()
    before = _files(folder)
    (run / "cancel.request").write_text("{}", encoding="utf-8")
    stopped = CliRunner().invoke(app, ["--run-dir", str(run), *retest, "--force"])
    assert stopped.exit_code == 5, stopped.output
    assert _files(folder) == before
    assert json.loads((run / "test.manifest.json").read_text(encoding="utf-8"))["status"] == "partial"


def test_map_test_does_not_reuse_a_test_whose_tables_changed(tmp_path, registry, data_root) -> None:
    import shutil

    import pandas as pd

    root = tmp_path / "data"
    shutil.copytree(data_root, root)  # the session's tables stay as they are
    folder = tmp_path / "m.sfemodel"
    assert _train(registry, root, folder, "--model", "ridge", "--test", "none").exit_code == 0
    retest = ["--run-dir", str(folder / "_run"), "map", "test", "--model-file", str(folder), "--registry",
              str(registry), "--data-root", str(root)]
    assert CliRunner().invoke(app, retest).exit_code == 0
    kept = (folder / "test.json").read_bytes()
    again = CliRunner().invoke(app, retest)
    assert again.exit_code == 0 and "finished in an earlier run with the same values" in again.output
    table = root / "south" / "table_40m.csv"  # a landscape built again
    frame = pd.read_csv(table)
    frame["height_p95"] *= 2
    frame.to_csv(table, index=False)
    changed = CliRunner().invoke(app, retest)
    assert changed.exit_code == 2 and "table south sha256" in plain(changed.output), changed.output
    assert (folder / "test.json").read_bytes() == kept
    forced = CliRunner().invoke(app, [*retest, "--force"])
    assert forced.exit_code == 0, forced.output
    assert "the table of south changed since the model was trained" in forced.output
    assert (folder / "test.json").read_bytes() != kept


def test_a_typology_from_a_model_folder_is_stamped_by_its_file(tmp_path, registry, data_root) -> None:
    a, b = tmp_path / "a.sfemodel", tmp_path / "b.sfemodel"
    assert _train(registry, data_root, a, "--model", "ridge", "--test", "none").exit_code == 0
    train_b = ["--run-dir", str(b / "_run"), "map", "train", "--output", str(b), "--model", "knn", "--typology", str(a),
               "--registry", str(registry), "--data-root", str(data_root), "--test", "none"]
    assert CliRunner().invoke(app, train_b).exit_code == 0
    (a / "_run").mkdir()
    (a / "_run" / "run.log").write_text("a later run of model a", encoding="utf-8")  # its typology is the same
    again = CliRunner().invoke(app, train_b)
    assert again.exit_code == 0 and "finished in an earlier run with the same values" in again.output


rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")


@pytest.fixture
def cell_embeddings(data, monkeypatch):
    """Embeddings that depend only on where a cell is."""
    import pandas as pd

    features = embedding_columns(data)

    def embedding_table(rows, cols, *, left, top, n_rows, n_cols, year, crs, cell_m=40.0):
        x = left + (np.asarray(cols) + 0.5) * cell_m
        y = top - (np.asarray(rows) + 0.5) * cell_m
        return pd.DataFrame({name: np.sin(x / (300.0 + 70 * i)) + np.cos(y / (410.0 + 50 * i))
                             for i, name in enumerate(features)})

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)


def test_a_product_of_a_model_folder_carries_its_test_and_typology(tmp_path, registry, data_root, cell_embeddings,
                                                                   monkeypatch) -> None:
    from shapely.geometry import box

    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    aoi = tmp_path / "area.gpkg"
    gpd.GeoDataFrame({"name": ["area"]}, geometry=[box(-8.10, 40.00, -8.09, 40.01)], crs="EPSG:4326").to_file(
        aoi, layer="area", driver="GPKG", engine="pyogrio")
    tested, untested = tmp_path / "tested.sfemodel", tmp_path / "untested.sfemodel"
    assert _train(registry, data_root, tested, "--model", "ridge").exit_code == 0
    assert _train(registry, data_root, untested, "--model", "ridge", "--train-on", "north,centre").exit_code == 0
    test = json.loads((tested / "test.json").read_text(encoding="utf-8"))
    for folder, expected in ((tested, evidence_line(test)), (untested, UNTESTED)):
        output = tmp_path / f"{folder.stem}.tif"
        result = _invoke("map", "predict", "--aoi", str(aoi), "--year", "2023", "--crs", "EPSG:3763", "--output",
                         str(output), "--model-file", str(folder), "--json-out", str(tmp_path / f"{folder.stem}_run.json"))
        assert result.exit_code == 0, result.output
        sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
        assert sidecar["limits"] == [LIMIT_TEXTS["L1"], expected]
        typology = json.loads((folder / "typology.json").read_text(encoding="utf-8"))
        assert sidecar["typology"]["id"] == typology["id"] and sidecar["model"] == "ridge"
        assert sidecar["structure_type_names"] == {str(c["code"]): c["name"] for c in typology["classes"]}
        assert sidecar["model_folder"]["path"] == str(folder)
        with rasterio.open(output) as written:
            assert written.tags()["LIMITS_2"] == expected
        if folder == tested:
            assert sidecar["test"]["rmse"] == test["rmse"] and "per_landscape" not in sidecar["test"]
        else:
            assert sidecar["test"] is None and f"warning: {UNTESTED}" in result.output
    # a model folder changed since the product was made is another input to a resumed run
    run = tmp_path / "area_run"
    arguments = ["map", "predict", "--aoi", str(aoi), "--year", "2023", "--crs", "EPSG:3763", "--output",
                 str(tmp_path / "again.tif"), "--model-file", str(untested)]
    assert CliRunner().invoke(app, ["--run-dir", str(run), *arguments]).exit_code == 0
    assert _train(registry, data_root, untested, "--model", "knn", "--train-on", "north,centre").exit_code == 0
    changed = CliRunner().invoke(app, ["--run-dir", str(run), *arguments])
    assert changed.exit_code == 2 and "model_file sha256" in plain(changed.output)


def test_products_of_models_on_two_typologies_carry_two_legends(tmp_path, registry, data_root, cell_embeddings,
                                                                 monkeypatch) -> None:
    from shapely.geometry import box

    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    aoi = tmp_path / "area.gpkg"
    gpd.GeoDataFrame({"name": ["area"]}, geometry=[box(-8.10, 40.00, -8.09, 40.01)], crs="EPSG:4326").to_file(
        aoi, layer="area", driver="GPKG", engine="pyogrio")
    sidecars = {}
    for name, typology in (("own", "own"), ("project", "project")):
        folder = tmp_path / f"{name}.sfemodel"
        assert _train(registry, data_root, folder, "--model", "ridge", "--typology", typology, "--test", "none"
                      ).exit_code == 0
        output = tmp_path / f"{name}.tif"
        result = _invoke("map", "predict", "--aoi", str(aoi), "--year", "2023", "--crs", "EPSG:3763", "--output",
                         str(output), "--model-file", str(folder))
        assert result.exit_code == 0, result.output
        sidecars[name] = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
        written = json.loads((folder / "typology.json").read_text(encoding="utf-8"))
        assert sidecars[name]["typology"]["id"] == written["id"]
        assert sidecars[name]["typology"]["sha256"] == written["sha256"]
        assert sidecars[name]["structure_type_names"] == {str(c["code"]): c["name"] for c in written["classes"]}
        with rasterio.open(tmp_path / sidecars[name]["types_raster"]) as types:  # the type layer names its typology
            assert types.tags()["TYPOLOGY"] == written["id"]
            assert types.tags(1)["CLASS_0"] == written["classes"][0]["name"]
    assert sidecars["project"]["typology"]["id"] == "project-2e1c13ba"
    assert sidecars["own"]["typology"]["id"].startswith("own-")
    assert sidecars["own"]["typology"] != sidecars["project"]["typology"]
    assert sidecars["own"]["structure_type_names"] != sidecars["project"]["structure_type_names"]


def test_map_test_resumes_when_the_forest_layer_is_exported_again(tmp_path, registry, data_root) -> None:
    """Tool 2.2 exports a filtered forest layer to <model>/_run/forest.gpkg at each run: the same features resume."""
    import pyogrio
    from shapely.geometry import box

    folder = tmp_path / "m.sfemodel"
    assert _train(registry, data_root, folder, "--model", "ridge", "--test", "none").exit_code == 0
    run = folder / "_run"
    run.mkdir()
    forest = run / "forest.gpkg"

    def export(kinds: list[str], day: int) -> bytes:
        """The layer over the grid of north written again, on another day, as the toolbox writes it."""
        forest.unlink(missing_ok=True)
        pyogrio.set_gdal_config_options({"OGR_CURRENT_DATE": f"2026-01-{day:02d}T00:00:00.000Z"})
        try:
            gpd.GeoDataFrame({"kind": kinds}, geometry=[box(0, 97_600, 1_200, 100_000), box(1_200, 97_600, 2_400, 100_000)],
                             crs="EPSG:3763").to_file(forest, layer="forest", driver="GPKG", engine="pyogrio")
        finally:
            pyogrio.set_gdal_config_options({"OGR_CURRENT_DATE": None})
        return forest.read_bytes()

    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\nE,eucalypt\n", encoding="utf-8")
    retest = ["--run-dir", str(run), "map", "test", "--model-file", str(folder), "--registry", str(registry),
              "--data-root", str(data_root), "--forest", str(forest), "--forest-field", "kind", "--forest-table", str(table)]
    exported = export(["P", "E"], 1)
    first = CliRunner().invoke(app, retest)
    assert first.exit_code == 0, first.output
    kept = (folder / "test.json").read_bytes()
    assert json.loads(kept)["hazard"]["field"] == "kind"
    assert export(["P", "E"], 2) != exported  # the same features, other bytes
    again = CliRunner().invoke(app, retest)
    assert again.exit_code == 0 and "finished in an earlier run with the same values" in again.output, again.output
    assert (folder / "test.json").read_bytes() == kept
    export(["P", "P"], 3)  # a forest type edited
    changed = CliRunner().invoke(app, retest)
    assert changed.exit_code == 2 and "forest features" in plain(changed.output), changed.output
    assert (folder / "test.json").read_bytes() == kept


def test_the_sheet_of_a_hazard_map_names_the_model_folder_and_credits_its_lidar(tmp_path, registry, data_root,
                                                                                cell_embeddings, monkeypatch) -> None:
    """The lanes joined: landscapes built through a provider (B6), a model folder (B7), its sheet (B9)."""
    import shutil

    from shapely.geometry import box

    from structure_from_embeddings.figures import structure
    from structure_from_embeddings.figures.sheet import sheet_content

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    root = tmp_path / "landscapes"
    shutil.copytree(data_root, root)
    for name in ("north", "centre"):  # as data build writes it for a landscape of a provider
        (root / name / "build.json").write_text(json.dumps({
            "schema": 1, "name": name, "status": "built", "provider": "xx-survey", "survey": "2024", "year": 2024,
            "months": [5], "attribution": "Example Survey Agency", "licence": "CC-BY 4.0"}), encoding="utf-8")
    folder = tmp_path / "models" / "ridge.sfemodel"
    assert _train(registry, root, folder, "--model", "ridge").exit_code == 0
    record = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    assert [ls["build"] and ls["build"]["attribution"] for ls in record["landscapes"]] == [
        "Example Survey Agency", "Example Survey Agency", "Direção-Geral do Território (DGT)"]  # south: source dgt
    aoi, forest, table = tmp_path / "area.gpkg", tmp_path / "stands.gpkg", tmp_path / "stands.csv"
    gpd.GeoDataFrame({"name": ["area"]}, geometry=[box(-8.10, 40.00, -8.09, 40.01)], crs="EPSG:4326").to_file(
        aoi, layer="area", driver="GPKG", engine="pyogrio")
    gpd.GeoDataFrame({"kind": ["P"]}, geometry=[box(-8.2, 39.9, -8.0, 40.1)], crs="EPSG:4326").to_file(
        forest, layer="stands", driver="GPKG", engine="pyogrio")
    table.write_text("value,hazard_type\nP,maritime_pine\n", encoding="utf-8")
    structure_map, hazard = tmp_path / "area_structure.tif", tmp_path / "area.tif"
    predicted = _invoke("map", "predict", "--aoi", str(aoi), "--year", "2023", "--crs", "EPSG:3763", "--output",
                        str(structure_map), "--model-file", str(folder), "--json-out", str(tmp_path / "predict.json"))
    assert predicted.exit_code == 0, predicted.output
    mapped = _invoke("map", "hazard", "--structure", str(structure_map), "--forest", str(forest), "--forest-field",
                     "kind", "--forest-table", str(table), "--output", str(hazard), "--json-out",
                     str(tmp_path / "hazard.json"))
    assert mapped.exit_code == 0, mapped.output
    drawn = _invoke("figures", "map-sheet", "--map", str(hazard), "--output", str(tmp_path / "area_sheet.pdf"),
                    "--json-out", str(tmp_path / "sheet.json"))
    assert drawn.exit_code == 0, drawn.output
    sheet = sheet_content(hazard)
    inputs = dict(sheet.inputs)
    assert inputs["Model"] == f"ridge.sfemodel (family ridge; record sha256 {record['sha256'][:8]})"
    typology = json.loads((folder / "typology.json").read_text(encoding="utf-8"))
    assert inputs["Typology"] == typology["id"]
    sidecar = json.loads(structure_map.with_suffix(".json").read_text(encoding="utf-8"))
    assert sheet.test_line == evidence_line(sidecar["test"]) and sidecar["test"]["landscapes"]
    lidar = [line for line in sheet.sources if line.startswith("LiDAR")]
    assert lidar == ["LiDAR: Direção-Geral do Território (DGT) (provider pt-dgt, 1 training landscape); licence "
                     "CC BY 4.0.",
                     "LiDAR: Example Survey Agency (provider xx-survey, 2 training landscapes); licence CC-BY 4.0."]
