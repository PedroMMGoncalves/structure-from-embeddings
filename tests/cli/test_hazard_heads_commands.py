"""``sfe evaluate hazard-heads``, run through the CLI on a small synthetic work folder."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from ..experiments.hazard_heads.synthetic import fake_hat, make_work
from .helpers import plain


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fit waits for free memory: here there is always enough."""
    from structure_from_embeddings.experiments.hazard_heads import work

    monkeypatch.setattr(work, "default_free", lambda: 999.0)


def _run(*args: str) -> object:
    return CliRunner().invoke(app, ["evaluate", "hazard-heads", *args])


def test_the_group_lists_its_commands() -> None:
    result = CliRunner().invoke(app, ["evaluate", "hazard-heads", "--help"])
    assert result.exit_code == 0, result.output
    for name in ("prepare", "build-baselines", "yearly-embeddings", "fit", "report", "compare", "confirm",
                 "transfer", "intervals"):
        assert name in result.output
    listed = CliRunner().invoke(app, ["evaluate", "--help"])
    assert "hazard-heads" in listed.output


def test_report_and_intervals_write_their_tables_and_manifests(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    fake_hat(work, "reserve_hat_2.parquet", 0.0, 1)
    fake_hat(work, "hat_mlp.parquet", -1.0, 2)
    variants = str(work / "variants.yaml")
    report = _run("report", "--work", str(work), "--variants", variants)
    assert report.exit_code == 0, report.output
    table = pd.read_csv(work / "battery.csv", index_col=0)
    assert "mlp" in table.index and "g4 found" in table.columns
    manifest = json.loads((work / "battery.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "evaluate hazard-heads report"
    assert set(manifest["inputs"]) == {"reserve_hat_2", "hat_mlp"}
    assert any("no field validation" in w for w in manifest["warnings"])
    intervals = _run("intervals", "--work", str(work), "--variants", variants, "--tables", "panel", "--draws", "200")
    assert intervals.exit_code == 0, intervals.output
    panel = pd.read_csv(work / "intervals_panel.csv", index_col=0)
    assert list(panel.index) == ["reference", "network"]
    assert panel["landscapes"].tolist() == [10, 10]
    wrong = _run("intervals", "--work", str(work), "--variants", variants, "--tables", "confirm")
    assert wrong.exit_code == 2 and "--tables" in plain(wrong.output)


def test_a_missing_root_or_an_unknown_variant_exits_2(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    gone = tmp_path / "gone"
    prepare = _run("prepare", "--work", str(work), "--steps", "panel", "--data-root", str(gone))
    assert prepare.exit_code == 2
    assert f"the data root {gone} does not exist" in plain(prepare.output)
    steps = _run("prepare", "--work", str(work), "--steps", "panel,leaves")
    assert steps.exit_code == 2 and "--steps" in plain(steps.output)
    fit = _run("fit", "absent", "--work", str(work), "--variants", str(work / "variants.yaml"))
    assert fit.exit_code == 2 and "unknown variant 'absent'" in plain(fit.output)


def test_fit_by_name_and_the_confirmation_table(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    variants = str(work / "variants.yaml")
    fit = _run("fit", "quick", "--work", str(work), "--variants", variants)
    assert fit.exit_code == 0, fit.output
    assert (work / "hat_quick.parquet").is_file() and "quick done" in fit.output
    confirm = _run("confirm", "--work", str(work), "--variants", variants, "--table-only")
    assert confirm.exit_code == 0, confirm.output
    assert "quick: skipped, confirm_c_quick.parquet missing" in confirm.output
    assert (work / "confirm.csv").is_file()


def test_transfer_needs_its_base_and_a_lane_is_below_the_lanes(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    variants = str(work / "variants.yaml")
    transfer = _run("transfer", "--work", str(work), "--variants", variants, "--table-only")
    assert transfer.exit_code == 3 and "t_meta.parquet is missing" in plain(transfer.output)
    lanes = _run("build-baselines", "--work", str(work), "--variants", variants, "--lane", "2", "--lanes", "2")
    assert lanes.exit_code == 2 and "--lane must be below --lanes" in plain(lanes.output)


def test_the_trajectory_steps_need_a_yearly_root_and_yearly_embeddings_a_registry(tmp_path: Path) -> None:
    work = make_work(tmp_path / "work")
    data = tmp_path / "data"
    data.mkdir()
    steps = _run("prepare", "--work", str(work), "--steps", "trajpast", "--data-root", str(data))
    assert steps.exit_code == 2 and "yearly_root" in plain(steps.output)
    yearly = _run("yearly-embeddings", "--data-root", str(data))
    assert yearly.exit_code == 2 and "--registry" in plain(yearly.output)
