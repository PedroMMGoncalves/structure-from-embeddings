"""Model folders (T16): the record read alone, sha256 checked before anything is unpickled, older files still read."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.maps import model_folder as mf
from structure_from_embeddings.maps import train as training
from structure_from_embeddings.maps.model_file import (
    TrainedModel,
    load_model,
    save_model,
    train_model,
)
from structure_from_embeddings.maps.train import TrainRequest, train_folder


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "cuda_available", lambda: False)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, landscapes, data_root) -> Path:
    folder = tmp_path_factory.mktemp("models") / "ridge.sfemodel"
    result = train_folder(landscapes, data_root, folder, TrainRequest(family="ridge", test="none"), log=lambda _: None)
    assert result.test is None and result.folder == folder
    return folder


def test_the_record_is_read_alone_and_holds_what_the_model_is(trained) -> None:
    record = json.loads((trained / mf.MODEL_FILE).read_text(encoding="utf-8"))  # plain JSON: no pickle opened
    assert record == mf.read_model_record(trained)
    assert set(mf.REQUIRED) <= set(record) and record["schema"] == 1
    assert record["family"]["id"] == "ridge" and record["family"]["chosen"] == "given"
    assert record["settings"] == {"alpha": {"value": 1.0, "default": True}}
    assert record["seed"] == 1977 and record["device"] == "cpu" and record["max_train_cells"] == 6000
    assert record["inputs"]["columns"] == ["ae_00", "ae_01", "ae_02", "te_000", "te_001", "te_002"]
    assert set(record["inputs"]["sources"]) == {"alphaearth", "tessera"}
    assert record["inputs"]["sources"]["tessera"]["store"].endswith("/v1.1-dclimate")
    assert record["inputs"]["sources"]["tessera"]["variant"] == "v1.1-dclimate"
    assert [ls["name"] for ls in record["landscapes"]] == ["north", "centre", "south"]
    assert all(len(ls["table_sha256"]) == 64 and ls["cells"] == 3600 for ls in record["landscapes"])
    assert record["typology"]["id"].startswith("own-") and record["untested_reason"].startswith("untested")
    assert set(record["estimator_files"]) == {"estimator.joblib"}
    assert record["versions"]["package"] and record["versions"]["scikit-learn"]
    assert sorted(p.name for p in trained.iterdir()) == ["card.json", "card.md", "estimator.joblib", "model.json",
                                                         "typology.json"]


def test_a_loaded_folder_predicts_like_its_estimator_with_one_call_per_input(trained, data) -> None:
    model = mf.load_trained(trained)
    assert isinstance(model, mf.FolderModel) and isinstance(model, TrainedModel)
    assert model.kind == "ridge" and model.test is None and model.landscapes == ("north", "centre", "south")
    x = np.ascontiguousarray(data[embedding_columns(data)].to_numpy()[:200])
    calls = []
    estimator = model.models["cover"].joint.estimator
    original = estimator.predict

    def counted(values):
        calls.append(len(values))
        return original(values)

    estimator.predict = counted
    continuous, codes = original(x)
    assert np.array_equal(model.models["height"].predict(x.copy()), continuous[:, 1])
    assert np.array_equal(model.models["stype"].predict(x.copy()), codes)
    assert np.array_equal(model.models["shrub"].predict(x.copy()), continuous[:, 2])
    assert calls == [200]  # the same inputs, copied each time, are predicted once
    assert model.type_names() == {c["code"]: c["name"] for c in model.typology["classes"]}
    record = model.product_record()
    assert record["typology"]["id"] == model.typology["id"] and record["test"] is None
    assert record["model_folder"]["family"] == "ridge" and record["model_folder"]["tested"] is False


def test_a_changed_estimator_is_refused_before_it_is_unpickled(trained, tmp_path, monkeypatch) -> None:
    import shutil

    import joblib

    copy = tmp_path / "copy.sfemodel"
    shutil.copytree(trained, copy)
    with (copy / "estimator.joblib").open("ab") as handle:
        handle.write(b"\0")
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("unpickled before the sha256 check"))
    with pytest.raises(DataError, match="was changed after training: its sha256 does not match model.json"):
        mf.load_model_folder(copy)
    (copy / "estimator.joblib").unlink()
    with pytest.raises(DataError, match="is missing: the model folder is incomplete"):
        mf.load_model_folder(copy)
    with pytest.raises(DataError, match="is not a model folder: it has no model.json"):
        mf.load_model_folder(tmp_path)
    with pytest.raises(DataError, match="model folder not found"):
        mf.load_trained(tmp_path / "absent.sfemodel")


def test_inputs_the_package_cannot_read_and_another_minor_version(trained, tmp_path, monkeypatch) -> None:
    import shutil

    from structure_from_embeddings import __version__

    copy = tmp_path / "copy.sfemodel"
    shutil.copytree(trained, copy)
    record = mf.read_model_record(copy)
    record["inputs"]["columns"] = [*record["inputs"]["columns"], "s2_red"]
    mf.write_record(copy, record)
    with pytest.raises(ConfigError, match="was trained on inputs this version does not read: s2_red"):
        mf.load_model_folder(copy)
    major, minor = __version__.split(".")[:2]
    assert mf.version_warnings({"versions": {"package": f"{major}.{minor}.99"}}) == []  # a patch release: silent
    older = {"versions": {"package": f"{major}.{int(minor) + 1}.0"}}
    assert len(mf.version_warnings(older)) == 1 and "may not behave the same" in mf.version_warnings(older)[0]


def test_model_files_of_format_2_still_load(tmp_path, landscapes, data_root) -> None:
    path = save_model(train_model(landscapes[:2], data_root, kind="ridge", log=lambda _: None), tmp_path / "r.joblib")
    model = mf.load_trained(path)
    assert type(model) is TrainedModel and model.product_record() == {}
    assert load_model(path).kind == "ridge" and mf.product_facts(path) == (None, [])
    assert mf.model_stamp(path) != mf.model_stamp(tmp_path)


def test_a_folder_is_recognised_by_its_name_or_its_record(trained, tmp_path) -> None:
    assert mf.is_model_folder(tmp_path / "new.sfemodel") and mf.is_model_folder(trained)
    assert not mf.is_model_folder(tmp_path / "x.joblib") and not mf.is_model_folder(tmp_path)


def test_retraining_into_a_folder_replaces_the_earlier_model_but_keeps_its_run_folder(tmp_path, landscapes,
                                                                                    data_root) -> None:
    folder = tmp_path / "m.sfemodel"
    (folder / "_run").mkdir(parents=True)
    (folder / "_run" / "run.log").write_text("kept", encoding="utf-8")
    (folder / "estimator.pt").write_bytes(b"from an earlier mlp")
    (folder / "notes.txt").write_text("the user's", encoding="utf-8")
    train_folder(landscapes[:2], data_root, folder, TrainRequest(family="knn", test="none"), log=lambda _: None)
    assert not (folder / "estimator.pt").exists() and (folder / "notes.txt").exists()
    assert (folder / "_run" / "run.log").read_text(encoding="utf-8") == "kept"
    assert mf.read_model_record(folder)["family"]["id"] == "knn"


def test_a_retraining_stopped_part_way_leaves_the_earlier_model_whole(tmp_path, landscapes, data_root) -> None:
    from structure_from_embeddings.base.errors import Cancelled

    folder = tmp_path / "m.sfemodel"
    train_folder(landscapes, data_root, folder, TrainRequest(family="ridge", test="none"), log=lambda _: None)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    asked: list[int] = []

    def cancelled() -> bool:  # the fit asks four times (three targets and the types); the test then stops
        asked.append(1)
        return len(asked) > 4

    with pytest.raises(Cancelled):
        train_folder(landscapes, data_root, folder, TrainRequest(family="ridge"), log=lambda _: None,
                     cancelled=cancelled)
    assert len(asked) == 5 and {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_a_dgt_landscape_without_a_build_record_is_credited_to_the_dgt_and_another_source_is_not() -> None:
    from structure_from_embeddings.data.landscapes import Landscape

    dgt = training._dgt_build(Landscape("lousa", "Serra da Lousã", 2024, (-8.245, 40.065, -8.195, 40.110)))
    assert dgt == {"provider": "pt-dgt", "survey": None, "year": 2024, "months": None,
                   "attribution": "Direção-Geral do Território (DGT)", "licence": "CC BY 4.0"}
    local = Landscape("own", "Own", 2024, (0.0, 0.0, 0.1, 0.1), source="local", laz_dir="laz")
    assert training._dgt_build(local) is None
    credits = mf.lidar_attributions({"landscapes": [{"name": "lousa", "build": dgt}, {"name": "own", "build": None}]})
    assert [entry["name"] for entry in credits] == [
        "Direção-Geral do Território (DGT) (provider pt-dgt, 1 training landscape)",
        "1 training landscape whose provider is not recorded"]
