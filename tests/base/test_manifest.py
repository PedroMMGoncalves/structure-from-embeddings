import json
import shutil
import subprocess
from pathlib import Path

import pytest

from structure_from_embeddings.base import manifest as manifest_module
from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.base.manifest import (
    MANIFEST_REQUIRED_FIELDS,
    MANIFEST_SCHEMA_VERSION,
    collect_environment,
    git_commit,
    git_dirty,
    sha256_file,
    sha256_json,
    validate_manifest,
    write_error_manifest,
    write_manifest,
)

PACKAGE_DIR = Path(manifest_module.__file__).resolve().parent.parent


def test_sha256_known_content(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("hello", encoding="utf-8")
    assert sha256_file(path) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert sha256_json({"a": 1}) == sha256_json({"a": 1})


def test_manifest_records_inputs_outputs_and_warnings(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    output = tmp_path / "output.csv"
    output.write_text("a\n1\n", encoding="utf-8")
    manifest = write_manifest(
        tmp_path / "manifest.json",
        config={"x": 1},
        inputs={"source": source},
        outputs={"output": output},
        warnings=["synthetic"],
        extra={"n": 2},
    )
    assert manifest["warnings"] == ["synthetic"]
    assert manifest["inputs"]["source"] == sha256_file(source)
    assert manifest["outputs"]["output"] == sha256_file(output)
    assert manifest["extra"] == {"n": 2}
    stored = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert stored["config_sha256"] == sha256_json({"x": 1})


def test_error_manifest_has_status_and_no_output_hashes(tmp_path: Path) -> None:
    try:
        raise ValueError("boom")
    except ValueError as exc:
        manifest = write_error_manifest(
            tmp_path / "manifest.json",
            config={"x": 1},
            command="test",
            arguments={"a": 1},
            exc=exc,
        )
    assert manifest["status"] == "error"
    assert manifest["outputs"] == {}
    assert manifest["extra"]["exception_type"] == "ValueError"
    assert "boom" in manifest["warnings"][0]


def test_manifest_has_schema_fields_and_redacts(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    output = tmp_path / "output.csv"
    output.write_text("a\n1\n", encoding="utf-8")
    manifest = write_manifest(
        tmp_path / "manifest.json",
        config={"password": "secret", "nested": {"token": "abc", "x": 1}},
        inputs={"source": source},
        outputs={"output": output},
        warnings=["synthetic"],
        command="test",
        arguments={"source": source, "flag": True},
        seeds={"random_seed": 7},
        status="success",
        commit="deadbeef",
    )
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    for field in MANIFEST_REQUIRED_FIELDS:
        assert field in manifest
    assert manifest["config"]["password"] == "***"
    assert manifest["config"]["nested"]["token"] == "***"
    assert manifest["config"]["nested"]["x"] == 1
    assert manifest["command"] == "test"
    assert manifest["arguments"]["flag"] is True
    assert manifest["git_commit"] == "deadbeef"
    assert manifest["seeds"] == {"random_seed": 7}
    assert "secret" not in json.dumps(manifest)


def test_validate_manifest_rejects_missing_field() -> None:
    with pytest.raises(DataError, match="missing fields"):
        validate_manifest({"run_id": "x"})


def test_environment_lists_the_package_and_its_optional_packages() -> None:
    packages = collect_environment()["packages"]
    assert list(packages) == [
        "numpy", "pandas", "scipy", "scikit-learn", "structure-from-embeddings",
        "joblib", "pyarrow", "rasterio", "geopandas", "torch", "geotessera", "matplotlib",
    ]
    assert packages["numpy"] is not None  # a core dependency
    assert all(version is None or isinstance(version, str) for version in packages.values())


def test_git_commit_and_dirty_flag_are_read_in_the_package_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    real_run = subprocess.run

    def fake_run(command: list[str], **kwargs: object) -> object:
        if command[0] != "git":  # platform.platform() may run a command of its own
            return real_run(command, **kwargs)
        calls.append(command)
        if "rev-parse" in command:
            return subprocess.CompletedProcess(command, 0, stdout="abc123\n", stderr="")
        return subprocess.CompletedProcess(command, 0, stdout=" M src/x.py\n", stderr="")

    monkeypatch.setattr(manifest_module.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)  # neither the working directory ...
    assert git_commit() == "abc123"
    assert git_dirty() is True
    # ... nor the folder of the manifest decides the commit
    written = write_manifest(tmp_path / "run" / "manifest.json", config={})
    assert written["git_commit"] == "abc123"
    assert [command[:3] for command in calls] == [["git", "-C", str(PACKAGE_DIR)]] * 3
    assert calls[1][3:] == ["status", "--porcelain", "--untracked-files=no"]
    assert git_dirty(tmp_path) is True and calls[-1][2] == str(tmp_path)

    monkeypatch.setattr(
        manifest_module.subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout="", stderr=""),
    )
    assert git_dirty() is False


def test_git_commit_and_dirty_flag_are_none_outside_a_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(command: list[str], **kwargs: object) -> None:
        raise subprocess.CalledProcessError(128, command)

    monkeypatch.setattr(manifest_module.subprocess, "run", failing)
    assert git_commit() is None
    assert git_dirty() is None


def test_git_commit_is_that_of_the_checkout_holding_the_package() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    completed = subprocess.run(
        ["git", "-C", str(PACKAGE_DIR), "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    expected = completed.stdout.strip() if completed.returncode == 0 else ""
    assert git_commit() == (expected or None)


def test_optional_fields_join_the_manifest_but_never_replace_a_required_one(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    written = write_manifest(path, config={}, optional={"routing": {"maps": "trees"}, "argv": ["sfe"]})
    assert written["routing"] == {"maps": "trees"} and written["argv"] == ["sfe"]
    assert json.loads(path.read_text(encoding="utf-8"))["routing"] == {"maps": "trees"}
    for key in ("seeds", "extra"):
        with pytest.raises(ValueError, match="replace required"):
            write_manifest(tmp_path / "other.json", config={}, optional={key: {}})
