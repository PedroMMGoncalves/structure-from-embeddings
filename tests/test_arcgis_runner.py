"""The toolbox runner on fake children (T3): events, heartbeat, silence, cancel and the kill of the tree, summary."""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from structure_from_embeddings.base.processes import process_alive

from .toolbox_helpers import load_helper

tools = load_helper("sfe_tools")
runner = load_helper("sfe_runner")

CHILD = textwrap.dedent("""
    import json, os, subprocess, sys, time
    argv = sys.argv[1:]
    run = [a.split("=", 1)[1] for a in argv if a.startswith("--run-dir=")][0]
    mode = argv[argv.index("--mode") + 1]
    out = [a.split("=", 1)[1] for a in argv if a.startswith("--json-out=")]
    if mode == "grandchild":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        with open(os.path.join(run, "pids.json"), "w") as handle:
            json.dump([os.getpid(), child.pid], handle)
    print('@@sfe {"event": "progress", "phase": "tiles", "done": 3, "total": 12}', flush=True)
    if mode == "quiet":
        for _ in range(8):
            time.sleep(0.2)
            print('@@sfe {"event": "heartbeat"}', flush=True)
    if mode in ("polite", "grandchild", "deaf"):
        for _ in range(600):
            if mode == "polite" and os.path.exists(os.path.join(run, "cancel.request")):
                print("stopping at a safe point", flush=True)
                sys.exit(5)
            time.sleep(0.1)
    if mode == "missing":
        json.dump({"outputs": {"map": os.path.join(run, "absent.tif")}, "summary": ["one"]}, open(out[0], "w"))
    elif out:
        json.dump({"outputs": {}, "summary": [f"line {i}" for i in range(8)], "warnings": ["careful"],
                   "limits": ["L1 text"], "test": None}, open(out[0], "w"))
    print('@@sfe {"event": "end", "peak_memory_gb": 0.25}', flush=True)
""")


@pytest.fixture
def child(tmp_path: Path):
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    run_dir = tmp_path / "out_run"

    def start(mode: str, *, cancel_after: float | None = None, events: list | None = None,
              json_out: bool = True) -> tuple[object, list[tuple[str, str]]]:
        seen: list[tuple[str, str]] = []
        started = time.monotonic()
        argv = ["--mode", mode, *([f"--json-out={run_dir / 'r.json'}"] if json_out else [])]
        outcome = runner.run_calls(
            [argv], [sys.executable, str(script), f"--run-dir={run_dir}"], lambda kind, text: seen.append((kind, text)),
            run_dir=run_dir, env=runner.child_environment(), tool="9.9",
            cancelled=None if cancel_after is None else (lambda: time.monotonic() - started > cancel_after),
            on_event=None if events is None else events.append,
        )
        return outcome, seen

    return start, run_dir


def test_events_reach_the_progressor_and_the_summary_is_written(child) -> None:
    start, run_dir = child
    events: list[dict] = []
    outcome, seen = start("done", events=events)
    assert outcome.code == 0 and events[0] == {"event": "progress", "phase": "tiles", "done": 3, "total": 12}
    assert outcome.progress == events[0] and outcome.peak_memory_gb == 0.25
    assert not any(text.startswith("@@sfe") for _kind, text in seen)
    summary = json.loads((run_dir / runner.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["tool"] == "9.9" and summary["status"] == "success" and summary["exit"] == 0
    assert len(summary["summary"]) == 6 and summary["warnings"] == ["careful"] and summary["limits"] == ["L1 text"]
    assert summary["peak_memory_gb"] == 0.25
    assert "@@sfe" in (run_dir / "run.log").read_text(encoding="utf-8")  # every line is logged


def test_a_listed_output_that_does_not_exist_is_an_internal_error(child) -> None:
    start, run_dir = child
    outcome, _seen = start("missing")
    assert outcome.code == 1 and "do not exist" in outcome.tail[-1]
    assert json.loads((run_dir / runner.SUMMARY_FILE).read_text(encoding="utf-8"))["status"] == "error"


def test_heartbeats_keep_no_silence_away_and_still_running_is_shown(child, monkeypatch) -> None:
    monkeypatch.setattr(runner, "SILENCE_S", 0.6)
    start, _run_dir = child
    events: list[dict] = []
    outcome, seen = start("quiet", events=events)
    assert outcome.code == 0 and sum(e["event"] == "heartbeat" for e in events) == 8
    assert ("message", "Still running (0 min).") in seen  # heartbeats are not progress


def test_a_cancel_reaches_a_child_that_checks_and_it_exits_5(child) -> None:
    start, run_dir = child
    outcome, seen = start("polite", cancel_after=0.8)
    assert outcome.code == 5 and outcome.header == "Cancelled: rerun to resume"
    assert outcome.tail == ["3 of 12 done in tiles."]  # units done out of the total
    texts = [text for _kind, text in seen]
    assert "Cancel requested: the command stops at its next safe point." in texts
    assert "stopping at a safe point" in texts
    assert not (run_dir / runner.CANCEL_FILE).exists()  # never stops a rerun
    assert runner.final_messages(outcome)[:2] == [("warning", "Cancelled: rerun to resume"),
                                                  ("warning", "3 of 12 done in tiles.")]
    assert json.loads((run_dir / runner.SUMMARY_FILE).read_text(encoding="utf-8"))["status"] == "partial"


def test_a_child_that_does_not_stop_is_killed_with_its_children(child, monkeypatch) -> None:
    monkeypatch.setattr(runner, "CANCEL_WAIT_S", 1.0)
    start, run_dir = child
    began = time.monotonic()
    outcome, seen = start("grandchild", cancel_after=0.8)
    pids = json.loads((run_dir / "pids.json").read_text(encoding="utf-8"))
    deadline = time.monotonic() + 15
    while any(process_alive(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not any(process_alive(pid) for pid in pids), pids  # the child and the grandchild are gone
    assert time.monotonic() - began < 15
    assert outcome.code == 5 and outcome.header == "Cancelled: rerun to resume"
    assert any("did not stop" in text for _kind, text in seen)


def test_a_cancel_before_a_command_starts_runs_nothing(tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []
    outcome = runner.run_calls([["never", "--json-out=r.json"]], [sys.executable, "-c", "raise SystemExit(0)"],
                               lambda kind, text: seen.append((kind, text)), run_dir=tmp_path / "run",
                               env=runner.child_environment(), cancelled=lambda: True)
    assert outcome.code == 5 and seen == []


def test_a_byproduct_that_fails_or_is_cancelled_leaves_the_run_done(tmp_path: Path) -> None:
    """The sheet of 3.3: when it is not made, what the calls before it made stands, with a warning (B9-14)."""
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    run_dir = tmp_path / "out_run"
    sheet = "the map sheet was not drawn."

    def start(*modes: str, cancelled=None, events: list | None = None):
        for old in run_dir.glob("[0-9].json"):  # the results of the run before
            old.unlink()
        calls = [["--mode", mode, f"--json-out={run_dir / f'{i}.json'}"] for i, mode in enumerate(modes)]
        outcome = runner.run_calls(calls, [sys.executable, str(script), f"--run-dir={run_dir}"], lambda kind, text: None,
                                   run_dir=run_dir, env=runner.child_environment(), tool="3.3", cancelled=cancelled,
                                   on_event=None if events is None else events.append, byproducts=[sheet])
        return outcome, json.loads((run_dir / runner.SUMMARY_FILE).read_text(encoding="utf-8"))

    failed, summary = start("done", "done", "missing")
    assert (failed.code, failed.header, len(failed.results)) == (0, "Done", 2)
    assert failed.missed == [f"Internal error (exit 1): {sheet}"]
    assert summary["status"] == "success" and summary["missed"] == failed.missed
    assert summary["warnings"] == [*failed.missed, "careful"] and "do not exist" in summary["tail"][-1]
    closing = runner.final_messages(failed)
    assert closing[0] == ("message", "Done") and ("warning", failed.missed[0]) in closing
    events: list[dict] = []  # a cancel once the by-product has started: it stops at its safe point
    stopped, summary = start("done", "polite", events=events,
                             cancelled=lambda: sum(e["event"] == "progress" for e in events) >= 2)
    assert (stopped.code, stopped.missed) == (0, [f"Cancelled (exit 5): {sheet}"])
    assert summary["status"] == "success" and summary["tail"] == ["3 of 12 done in tiles."]
    skipped, _summary = start("done", "done", cancelled=lambda: (run_dir / "0.json").exists())
    assert (skipped.code, len(skipped.results), skipped.missed) == (0, 1, [f"Cancelled (exit 5): {sheet}"])
    before, summary = start("missing", "done")  # a failure before the by-product fails the run, which stops there
    assert (before.code, before.missed, summary["status"]) == (1, [], "error") and not (run_dir / "1.json").exists()
    with pytest.raises(ValueError, match="2 by-products for 1 calls"):
        runner.run_calls([["x", "--json-out=r.json"]], [sys.executable], lambda kind, text: None, run_dir=run_dir,
                         env=runner.child_environment(), byproducts=["a", "b"])


def test_a_call_without_json_out_is_an_internal_error_and_nothing_runs(tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []
    run_dir = tmp_path / "run"
    marker = tmp_path / "ran"
    outcome = runner.run_calls([["first", f"--json-out={run_dir / 'a.json'}"], ["config", "check"]],
                               [sys.executable, "-c", f"open({str(marker)!r}, 'w')"],
                               lambda kind, text: seen.append((kind, text)), run_dir=run_dir,
                               env=runner.child_environment(), tool="9.9")
    assert outcome.code == 1 and outcome.header == "Internal error" and seen == [] and not marker.exists()
    assert outcome.tail == ["the tool calls `config check` without --json-out: its result could not be read"]
    assert runner.final_messages(outcome)[:2] == [("error", "Internal error (exit 1)"), ("error", outcome.tail[0])]
    summary = json.loads((run_dir / runner.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["status"] == "error" and summary["tool"] == "9.9" and summary["tail"] == outcome.tail


def test_the_request_keeps_the_stamps_of_the_package(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "request.json").write_text(json.dumps({"commands": {"map predict": {"stamps": {"year": 2024}}},
                                                      "tool": "old"}), encoding="utf-8")
    runner.write_request(run_dir, "3.3", {"year": 2024}, [["map", "predict"]], 1)
    record = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
    assert record["tool"] == "3.3" and record["commands"] == {"map predict": {"stamps": {"year": 2024}}}


def test_the_settings_of_tool_0_1_are_saved_and_read(tmp_path: Path) -> None:
    env = {"LOCALAPPDATA": str(tmp_path)}
    assert runner.saved_settings(env) == {} and not runner.has_settings(env)
    path = runner.save_settings(sys.executable, str(tmp_path / "ws"), 2, "cpu", environ=env)
    assert path == runner.settings_path(env) and runner.has_settings(env)
    assert runner.load_settings(env) == runner.Settings(sys.executable, str(tmp_path / "ws"), 2)
    assert runner.saved_settings(env)["device"] == "cpu"
    assert runner.has_settings({"SFE_PYTHON": sys.executable})
    path.write_text("not json", encoding="utf-8")
    assert runner.saved_settings(env) == {}  # the dialogs never fail on a broken file


def test_the_dialogs_read_their_lists_from_the_caches(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    assert tools.list_cache(str(workspace), "years") is None
    assert tools.dialog_values("3.3", {"workspace": str(workspace)}) == ({}, {})
    lists = Path(tools.lists_folder(str(workspace)))
    lists.mkdir(parents=True)
    (lists / "years.json").write_text(json.dumps({"items": [2019, 2020, 2021]}), encoding="utf-8")
    defaults, values = tools.dialog_values("3.3", {"workspace": str(workspace)})
    assert values == {"year": (2019, 2020, 2021)} and defaults == {"year": 2021}
    assert tools.list_messages("3.3", str(workspace)) == []
    later = time.time() + 9 * 86400
    assert tools.list_messages("3.3", str(workspace), now=later) == [
        ("year", "warning", "The year list is 9 days old: run 0.1 Check Settings again to refresh it.")]
    venv = tmp_path / "local" / "structure-from-embeddings" / "venv" / "Scripts"
    venv.mkdir(parents=True)
    (venv / "python.exe").write_bytes(b"")
    defaults, _values = tools.dialog_values("0.1", {}, {"LOCALAPPDATA": str(tmp_path / "local")})
    assert defaults == {"python": str(venv / "python.exe")}  # where install.ps1 puts it by default
    saved = {"python": "P", "workspace": "W", "threads": 3, "device": "cpu"}
    assert tools.dialog_values("0.1", saved, {})[0] == saved


def test_the_settings_tool_runs_set_check_and_the_lists() -> None:
    settings, check, years, providers, models = tools.calls(
        "0.1", {"workspace": "C:/ws", "threads": 2, "device": "cuda", "disk_reserve": 20.0,
                "keep_point_clouds": True, "test_connections": False})
    join = os.path.join  # the paths as the tool writes them
    lists = join("C:/ws", "cache", "lists")
    assert settings[:2] == ["config", "set"] and "--keep-point-clouds" in settings and "--device=cuda" in settings
    assert settings[-1] == "--json-out=" + join(lists, "_run", "settings.json")
    assert check == ["config", "check", "--toolbox-contract=1", "--json-out=" + join(lists, "status.json")]
    assert years == ["data", "years", "--json-out=" + join(lists, "years.json")]
    assert providers == ["data", "providers", "list", "--json-out=" + join(lists, "providers.json")]
    assert models == ["map", "models", "--folder=" + join("C:/ws", "models"), "--json-out=" + join(lists, "models.json")]
    assert tools.byproducts("0.1", {"workspace": "C:/ws"}) == []  # no workspace registry: no landscape list
    assert tools.tool_run_folder("0.1", {"workspace": "C:/ws"}) == join(lists, "_run")
    with pytest.raises(tools.ToolError, match="device"):
        tools.calls("0.1", {"workspace": "C:/ws", "threads": 1, "device": "tpu", "disk_reserve": 1.0})


def test_the_closing_messages_give_the_summary_of_summary_json_at_most_six_lines(tmp_path: Path) -> None:
    """SPEC_v1 4.2: a summary of at most 6 lines from summary.json. The messages capped each command's summary
    at 6 lines (up to 18 for the three commands of 3.3) while summary.json held 6 in all."""
    results = [{"summary": [f"predict {i}" for i in range(5)], "warnings": ["w"], "limits": ["L1"]},
               {"summary": ["hazard 0", "hazard 1", "hazard 2"], "warnings": ["w", "x"], "limits": ["L1", "L2"]},
               {"summary": ["sheet 0", "sheet 1", "sheet 2"]}]
    outcome = runner.Outcome(0, runner.header(0), results=results, missed=["sheet missed"])
    recorded = json.loads(runner.write_summary(tmp_path, "3.3", outcome).read_text(encoding="utf-8"))
    closing = runner.final_messages(outcome)
    assert recorded["summary"] == [f"predict {i}" for i in range(5)] + ["hazard 0"]
    assert closing == [("message", "Done"), *(("message", line) for line in recorded["summary"]),
                       ("warning", "sheet missed"), ("warning", "w"), ("warning", "x"),
                       ("message", "Limits of this map:"), ("message", "1. L1"), ("message", "2. L2")]
    assert recorded["warnings"] == ["sheet missed", "w", "x"] and recorded["limits"] == ["L1", "L2"]


def test_a_refusal_in_command_line_words_ends_with_what_to_do_in_pro() -> None:  # Phase C, C8
    """The package's refusals reach the messages verbatim ("... or with --force to start again", "run `sfe config
    set --workspace FOLDER`"): the closing messages add, once per word, what to do in ArcGIS Pro instead."""
    tail = ["map hazard: values differ from the finished run: forest: run it with the same values to resume, or "
            "with --force to start again", "no workspace is set: run `sfe config set --workspace FOLDER` first"]
    closing = runner.final_messages(runner.Outcome(2, runner.header(2), tail=tail))
    assert closing[0] == ("error", "Input or configuration problem (exit 2)") == ("error", runner.error_header(2))
    assert closing[1:5] == [("error", tail[0]), ("error", tail[1]), (
        "error", "In ArcGIS Pro: allow geoprocessing to overwrite outputs to start again (--force on the command "
                 "line)."), ("error", "In ArcGIS Pro: run 0.1 Check Settings to change the settings (sfe config set "
                                      "on the command line).")]
    assert runner.in_pro_words(["a plain line"]) == []
    budget = runner.in_pro_words(["download above the budget (--allow-above-budget, ...)"])
    assert budget == ["In ArcGIS Pro: tick Allow downloads above 20 GB in 1.4 Build LiDAR Landscapes "
                      "(--allow-above-budget on the command line)."]
    assert f"Allow downloads above {tools.MAX_DOWNLOAD_GB:g} GB" in budget[0]  # the label of 1.4, held equal
    assert tools.TOOLS["1.4"].label in budget[0] and tools.TOOLS["0.1"].label in closing[4][1]
    # the dialogs name the tool that makes an input, not a command, where a tool exists
    texts = [text for key in ("3.1", "3.4") for _p, _l, text in tools.check(key, {
        "model": "C:/m.img", "structure": "C:/s.img"})]
    assert texts and not [text for text in texts if "sfe " in text]


def test_a_failed_build_never_advises_the_overwrite_it_does_not_pass() -> None:  # Phase C review, C8
    """1.4 never passes the overwrite setting as --force (a rerun resumes), but a failed build's tail can hold
    "--force": a landscape kept ("table exists, skipped (use --force to rebuild)") before a later error, or the
    refusal to replace a table not built from points. Advising overwrite there led to the same refusal again."""
    tail = ["north: table exists, skipped (use --force to rebuild)", "E:/ws/landscapes/south/table.parquet: a table "
            "that was not built from a provider's points (no build.json that says built) is not replaced: give "
            "--force to replace it, or another --data-root to build beside it"]
    closing = runner.final_messages(runner.Outcome(2, runner.header(2), tail=tail), "1.4")
    advice = [text for _kind, text in closing if text.startswith("In ArcGIS Pro:")]
    assert advice == ["In ArcGIS Pro: delete the landscape's folder in <workspace>\\landscapes to build it again "
                      "(--force on the command line)."]
    assert not [text for _kind, text in closing if "overwrite" in text]
    assert runner.final_messages(runner.Outcome(2, runner.header(2), tail=tail), "3.3")[3][1].startswith(
        "In ArcGIS Pro: allow geoprocessing to overwrite outputs")  # a tool that passes it keeps the advice
    assert f"<workspace>\\{tools.LANDSCAPES_FOLDER}" in runner.NOT_FORCED["1.4"]  # where 1.4 builds them
    assert runner.in_pro_words(tail) == runner.in_pro_words(tail, "3.3") != runner.in_pro_words(tail, "1.4")


def test_the_run_messages_read_as_one_voice() -> None:  # Phase C, C9
    """Sentence case and full stops, one heading for the limits with numbered lines as on the map sheet, and one
    form of an error's first line before a run and after one."""
    closing = runner.final_messages(runner.Outcome(0, runner.header(0), results=[{"limits": ["Cover.", "Height."]}]))
    assert closing[1:4] == [("message", "Limits of this map:"), ("message", "1. Cover."), ("message", "2. Height.")]
    assert not [text for _kind, text in closing if text.startswith("Limits: ")]
    for tool in ("2.1", "2.2"):  # a model's test makes no map: 2.2 ended on "Limits of this map:" (visual check)
        model = runner.final_messages(runner.Outcome(0, runner.header(0), results=[{"limits": ["Cover."]}]), tool)
        assert model[1:3] == [("message", "Limits of this model:"), ("message", "1. Cover.")]
    shell = Path(runner.__file__).parent
    pyt = (shell / "structure-from-embeddings.pyt").read_text(encoding="utf-8")
    assert "runner.error_header(2)" in pyt and "{runner.header(2)}:" not in pyt
    edge = (shell / "sfe_edge.py").read_text(encoding="utf-8")
    assert "added layer:" not in edge and edge.count('f"Added layer: ') == 4 and 'features used."' in edge
