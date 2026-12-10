import json

import pytest

from structure_from_embeddings import __version__
from structure_from_embeddings.base import runs
from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.base.manifest import sha256_file
from structure_from_embeddings.base.runs import open_run


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_open_run_writes_the_manifest_with_hashes_and_records(tmp_path) -> None:
    table = tmp_path / "table.csv"
    table.write_text("a\n1\n", encoding="utf-8")
    manifest = tmp_path / "out" / "deep" / "manifest.json"
    with open_run(
        manifest, command="evaluate", config={"models": ["ridge"]}, arguments={"jobs": 1},
        argv=["sfe", "evaluate"], seeds={"typology": 0}, routing={"maps": "ridge"},
        parameters={"n_boot": 500}, warnings=["LiDAR-derived targets"],
    ) as run:
        assert run.folder.is_dir()  # created before the work starts
        run.path("results.csv").write_text("x\n", encoding="utf-8")
        run.add_input("north", table)
        run.warn("one more")
        run.status = "partial"
        run.extra["skipped"] = ["south"]
    written = _read(manifest)
    assert written["command"] == "evaluate" and written["status"] == "partial"
    assert written["outputs"] == {"results": sha256_file(manifest.parent / "results.csv")}
    assert written["inputs"] == {"north": sha256_file(table)}
    assert written["seeds"] == {"typology": 0} and written["arguments"] == {"jobs": 1}
    assert written["warnings"] == ["LiDAR-derived targets", "one more"]
    assert written["extra"] == {"skipped": ["south"]}
    assert written["argv"] == ["sfe", "evaluate"] and written["package_version"] == __version__
    assert written["routing"] == {"maps": "ridge"} and written["parameters"] == {"n_boot": 500}
    assert written["duration_seconds"] >= 0 and "git_dirty" in written


def test_open_run_records_an_error_and_lets_it_through(tmp_path) -> None:
    manifest = tmp_path / "out" / "manifest.json"
    with pytest.raises(DataError, match="no table"), open_run(manifest, command="evaluate", config={"k": 1}):
        raise DataError("no table")
    written = _read(manifest)
    assert written["status"] == "error"
    assert written["extra"]["exception_type"] == "DataError"
    assert written["config"] == {"k": 1} and written["outputs"] == {}


def test_a_failed_error_manifest_never_hides_the_error(tmp_path, monkeypatch) -> None:
    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(runs, "write_error_manifest", broken)
    with pytest.raises(DataError, match="no table"), open_run(tmp_path / "manifest.json", command="x", config={}):
        raise DataError("no table")


def test_open_run_refuses_a_file_as_its_folder(tmp_path) -> None:
    taken = tmp_path / "taken"
    taken.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="is a file"), open_run(taken / "manifest.json", command="x", config={}):
        pass
