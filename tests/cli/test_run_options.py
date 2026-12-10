"""The root options (--run-dir, --progress, --threads), and exit codes 4 and 5."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from structure_from_embeddings.base import jobs
from structure_from_embeddings.base.errors import Cancelled, ResourceError
from structure_from_embeddings.base.runs import open_run
from structure_from_embeddings.cli import app
from structure_from_embeddings.cli.legacy import SfeGroup

from .helpers import plain


def _events(output: str) -> list[dict]:
    return [json.loads(line[len(jobs.EVENT_PREFIX):]) for line in output.splitlines()
            if line.startswith(jobs.EVENT_PREFIX)]


def test_a_run_folder_with_events_on_stdout(tmp_path: Path) -> None:
    run = tmp_path / "version_run"
    result = CliRunner().invoke(app, ["--run-dir", str(run), "--progress", "events", "version"])
    assert result.exit_code == 0, result.output
    assert "structure-from-embeddings" in result.output and _events(result.output)[-1]["event"] == "end"
    assert not (run / jobs.LOCK_FILE).exists()  # released at the end
    assert json.loads((run / jobs.PROGRESS_FILE).read_text(encoding="utf-8").splitlines()[-1])["event"] == "end"
    assert jobs.current().folder is None  # the job of the command is closed
    plain_run = CliRunner().invoke(app, ["version"])
    assert jobs.EVENT_PREFIX not in plain_run.output  # without the options, the usual text only


def test_threads_cap_every_library(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in jobs.THREAD_VARIABLES:
        monkeypatch.setenv(name, "9")
    assert CliRunner().invoke(app, ["--threads", "3", "version"]).exit_code == 0
    import os

    assert all(os.environ[name] == "3" for name in jobs.THREAD_VARIABLES)
    refused = CliRunner().invoke(app, ["--threads", "0", "version"])
    assert refused.exit_code == 2
    assert CliRunner().invoke(app, ["--progress", "loud", "version"]).exit_code == 2


def test_threads_of_the_settings_fill_what_the_environment_leaves(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    assert CliRunner().invoke(app, ["config", "set", "--threads", "2"]).exit_code == 0
    for name in jobs.THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # set by the user: kept
    assert CliRunner().invoke(app, ["version"]).exit_code == 0
    import os

    assert os.environ["OMP_NUM_THREADS"] == "1" and os.environ["MKL_NUM_THREADS"] == "2"


def test_a_busy_run_folder_is_refused_with_exit_2(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (run / jobs.LOCK_FILE).write_text(json.dumps({"pid": sleeper.pid, "started": "t0"}), encoding="utf-8")
        result = CliRunner().invoke(app, ["--run-dir", str(run), "version"])
    finally:
        sleeper.kill()
        sleeper.wait()
    assert result.exit_code == 2 and f"in use by process {sleeper.pid}" in plain(result.output)
    assert "structure-from-embeddings 0" not in result.output


def test_disk_and_cancel_errors_exit_4_and_5_with_a_partial_manifest(tmp_path: Path) -> None:
    small = typer.Typer(cls=SfeGroup)

    @small.command("short")
    def short() -> None:
        raise ResourceError("needs 12.0 GB, 3.1 GB free above the reserve")

    @small.command("stopped")
    def stopped() -> None:
        with open_run(tmp_path / "out" / "manifest.json", command="stopped", config={}) as run:
            (tmp_path / "out" / "tile_0001.csv").write_text("a\n", encoding="utf-8")
            run.add_output("tile_0001", tmp_path / "out" / "tile_0001.csv")
            run.add_output("tile_0002", tmp_path / "out" / "tile_0002.csv")  # never written
            raise Cancelled("cancelled")

    result = CliRunner().invoke(small, ["short"])
    assert result.exit_code == 4 and "needs 12.0 GB" in result.output
    result = CliRunner().invoke(small, ["stopped"])
    assert result.exit_code == 5
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "partial" and manifest["extra"]["reason"] == "cancelled"
    assert list(manifest["outputs"]) == ["tile_0001"]
