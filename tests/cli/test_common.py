"""The shared helpers of the command line: lists, boxes, years, caps, the batch runner, the default
folders and the temp folder."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.base.errors import ConfigError, DataError, MissingDependencyError
from structure_from_embeddings.cli import app, common
from structure_from_embeddings.data.landscapes import Landscape


def test_comma_list_strips_and_drops_empty_items() -> None:
    assert common.comma_list(" a, ,b,") == ["a", "b"]
    assert common.comma_list("") == []


def test_parse_bbox_needs_four_numbers() -> None:
    assert common.parse_bbox("-8.1, 40.0,-8.0,40.1") == (-8.1, 40.0, -8.0, 40.1)
    with pytest.raises(ConfigError, match="must be min_lon,min_lat,max_lon,max_lat"):
        common.parse_bbox("1,2,3")
    with pytest.raises(ConfigError, match="is not four numbers"):
        common.parse_bbox("1,2,3,x")


def test_the_json_result_takes_extra_keys_after_the_standard_ones(tmp_path: Path) -> None:
    import json

    path = tmp_path / "result.json"
    common.write_json_out(path, command="data add", outputs={"registry": tmp_path / "absent.yaml"},
                          summary=["one"], warnings=["w"], extra={"landscapes": ["a", "b"]})
    written = json.loads(path.read_text(encoding="utf-8"))
    assert list(written) == ["schema", "command", "status", "outputs", "summary", "warnings", "limits", "test",
                             "landscapes"]
    assert written["landscapes"] == ["a", "b"] and written["outputs"] == {} and not path.with_name("result.json.part").exists()


def test_the_settings_workspace_is_required_only_when_asked(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("SFE_PROJECT", str(tmp_path / "project"))
    assert common.settings_workspace(required=False) is None
    with pytest.raises(ConfigError, match="no workspace is set"):
        common.settings_workspace(required=True)


def test_year_range_and_cap() -> None:
    assert common.year_range("2017-2019") == [2017, 2018, 2019]
    assert common.year_range("2019") == [2019]
    for text in ("", "2017-x", "two", "2017-2018-2019"):
        with pytest.raises(ConfigError, match="--years"):
            common.year_range(text)
    assert common.cap(0) is None and common.cap(6000) == 6000


def test_run_batch_runs_on_past_a_failure_and_names_every_failure(capsys) -> None:
    box = (-8.1, 40.0, -8.0, 40.1)
    chosen = [Landscape(name, name, 2024, box) for name in ("a", "b", "c", "d")]
    done: list[str] = []

    def step(landscape: Landscape) -> None:
        if landscape.name in ("b", "d"):
            raise OSError(f"no disk for {landscape.name}")
        done.append(landscape.name)

    logged: list[str] = []
    with pytest.raises(DataError, match="build failed for: b, d"):
        common.run_batch(chosen, step, command="build", skip=lambda ls: "c: skipped" if ls.name == "c" else None,
                      log=logged.append)
    assert done == ["a"] and logged == ["c: skipped"]
    assert "b: OSError: no disk for b" in capsys.readouterr().err
    common.run_batch(chosen[:1], step, command="build")  # nothing failed: no error

    def missing(landscape: Landscape) -> None:
        done.append(landscape.name)
        raise MissingDependencyError("requests", "dgt", "DGT download")

    done.clear()
    with pytest.raises(MissingDependencyError):  # it would fail every landscape: stop at once
        common.run_batch(chosen, missing, command="build")
    assert done == ["a"]


def test_a_malformed_year_range_is_a_configuration_error(tmp_path) -> None:
    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  a: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8")
    result = CliRunner().invoke(
        app, ["data", "yearly", "--years", "2017-x", "--registry", str(registry), "--data-root", str(tmp_path)]
    )
    assert result.exit_code == 2, result.output
    assert "--years must be first-last" in result.output


def test_data_and_temp_folders_come_from_the_settings(tmp_path: Path, monkeypatch) -> None:
    import os

    from structure_from_embeddings.cli import common

    local = tmp_path / "config" / "local"
    local.mkdir(parents=True)
    data, temp = tmp_path / "elsewhere" / "data", tmp_path / "elsewhere" / "tmp"
    (local / "settings.toml").write_text(
        f'[paths]\ndata = "{data.as_posix()}"\ntemp = "{temp.as_posix()}"\n', encoding="utf-8"
    )
    monkeypatch.setenv("SFE_PROJECT", str(tmp_path))
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("JOBLIB_TEMP_FOLDER", raising=False)
    assert common.default_data_root(None) == data
    assert common.default_data_root(Path("given")) == Path("given")
    assert common.default_output(None, "hazard") == (tmp_path / "outputs" / "hazard").resolve()
    assert common.default_output(Path("given"), "hazard") == Path("given")
    common.use_temp_folder()
    assert os.environ["JOBLIB_TEMP_FOLDER"] == temp.as_posix() and temp.is_dir()
    # an explicit environment variable is left alone
    monkeypatch.setenv("JOBLIB_TEMP_FOLDER", "keep")
    common.use_temp_folder()
    assert os.environ["JOBLIB_TEMP_FOLDER"] == "keep"


def test_an_unreadable_settings_file_stops_a_command_with_exit_2(tmp_path: Path, monkeypatch) -> None:
    local = tmp_path / "config" / "local"
    local.mkdir(parents=True)
    (local / "settings.toml").write_text("not toml [", encoding="utf-8")
    monkeypatch.setenv("SFE_PROJECT", str(tmp_path))
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    result = CliRunner().invoke(app, ["data", "landscapes"])
    assert result.exit_code == 2, result.output
    assert "could not read" in result.output
    from structure_from_embeddings.cli import common

    assert common.default_data_root(tmp_path) == tmp_path  # an explicit --data-root reads no settings
