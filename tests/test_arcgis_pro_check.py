"""What the check of the toolbox inside ArcGIS Pro 3.8.1 found after the trial's fixes, without ArcGIS (10 Dec 2026)."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from .toolbox_helpers import load_helper

runner = load_helper("sfe_runner")


def test_a_run_shows_each_result_line_and_warning_once(tmp_path: Path) -> None:
    """The closing messages repeated every result line the command had printed, and a printed warning showed as a
    plain line and then again as a warning. A printed warning is now one warning, and the closing messages leave
    out what the run already showed."""
    child = tmp_path / "child.py"
    child.write_text(textwrap.dedent("""
        import json, sys
        print("wrote the map")
        print("warning: values without a mapping are shown as class 0")
        print("warning: values without a mapping are shown as class 0")
        out = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--json-out=")][0]
        json.dump({"summary": ["wrote the map", "5 classes"], "outputs": {},
                   "warnings": ["values without a mapping are shown as class 0"]}, open(out, "w"))
    """), encoding="utf-8")
    shown: list[tuple[str, str]] = []
    run_dir = tmp_path / "run"
    outcome = runner.run_calls([["map", f"--json-out={run_dir / 'a.json'}"]], [sys.executable, str(child)],
                               lambda kind, text: shown.append((kind, text)), run_dir=run_dir,
                               env=runner.child_environment())
    assert outcome.code == 0
    warning = ("warning", "values without a mapping are shown as class 0")
    assert shown.count(warning) == 1 and not [text for _, text in shown if text.startswith("warning:")]
    closing = runner.final_messages(outcome)
    assert closing[:2] == [("message", "Done"), ("message", "5 classes")]  # only the line the run did not show
    assert warning not in closing


def test_an_update_one_year_on_says_1_year() -> None:
    from structure_from_embeddings.maps.limits import update_line

    line = update_line(survey=2024, year=2025, pairs=50, intervals=(1,), extrapolation=True)
    assert line.endswith("flown twice (1 year apart); 1 year is outside that range: an extrapolation.")


def test_a_restart_over_finished_units_is_told_without_a_command_line_word(tmp_path: Path, capsys) -> None:
    """A rerun of 3.3 with overwrite allowed said "run folder: --force: the finished units of `map hazard` are
    cleared", a word of the command line the Pro user never typed."""
    from structure_from_embeddings.base import jobs

    job = jobs.open_job(tmp_path / "run")
    try:
        output = tmp_path / "out.tif"
        output.write_bytes(b"pixels")
        job.resume("map hazard", {"cut": 0.5})
        job.finish("map hazard", "result", [output])
        job.resume("map hazard", {"cut": 0.5}, force=True)
    finally:
        jobs.close_job()
    out = capsys.readouterr().out
    assert "run folder: the finished units of `map hazard` are cleared: the run starts again" in out
    assert "--force" not in out
