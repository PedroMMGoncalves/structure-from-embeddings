import sys
import types
from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.maps.model_file import MODEL_FORMAT, load_model

joblib = pytest.importorskip("joblib")


def pickled_under(path: Path, module: str, name: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A format-1 payload whose model is an instance of ``module.name``, a class that exists only while dumping."""
    model_class = type(name, (), {"__module__": module})
    with monkeypatch.context() as patch:
        if module not in sys.modules:
            patch.setitem(sys.modules, module, types.ModuleType(module))
        patch.setattr(sys.modules[module], name, model_class, raising=False)
        joblib.dump({"format": 1, "model": model_class()}, path, compress=3)
    return path


def test_load_model_rejects_missing_foreign_and_outdated_files(tmp_path) -> None:
    with pytest.raises(DataError, match="not found"):
        load_model(tmp_path / "absent.joblib")
    garbage = tmp_path / "garbage.joblib"
    garbage.write_bytes(b"not a model")
    with pytest.raises(DataError, match="not a readable"):
        load_model(garbage)
    old = tmp_path / "old.joblib"
    joblib.dump({"format": MODEL_FORMAT + 1, "model": None}, old)
    with pytest.raises(ConfigError, match="train it again"):
        load_model(old)
    wrong = tmp_path / "wrong.joblib"
    joblib.dump({"format": MODEL_FORMAT, "model": {"a": 1}}, wrong)
    with pytest.raises(ConfigError, match="does not hold"):
        load_model(wrong)


def test_format_1_file_gets_the_retrain_message(tmp_path, monkeypatch) -> None:
    # the class path of format 1 (a module that no longer exists), and a class gone from a module that does
    gone_module = pickled_under(tmp_path / "flat.joblib", "structure_from_embeddings.predict", "TrainedModel",
                                monkeypatch)
    gone_class = pickled_under(tmp_path / "renamed.joblib", "structure_from_embeddings.maps.model_file",
                               "OldTrainedModel", monkeypatch)
    for path in (gone_module, gone_class):
        with pytest.raises(ConfigError) as raised:  # an input to replace: a rerun does not help (toolbox trial)
            load_model(path)
        assert str(raised.value) == (
            f"{path} was written by an earlier version of structure-from-embeddings (model-file format 1): "
            "train it again with sfe map train"
        )
        assert isinstance(raised.value.__cause__, ImportError | AttributeError)
