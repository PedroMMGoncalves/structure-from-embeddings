"""Toolbox tool 0.2 Manage Accounts without ArcGIS: its registry entry, command lines, dialog and secret path (T1, T4).

The password reaches only the child of ``config accounts set``, in its environment; it is in no argument
list, request, log, result or run folder. No request leaves this machine.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .cli.helpers import plain
from .toolbox_helpers import load_helper

ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "shells" / "arcgis"
CANARY = "canary-Pa55word-7f3c"
APP = "C:/Users/me/AppData/Local/structure-from-embeddings"


def _load(name: str) -> Any:
    return load_helper(name, f"{name}_accounts_test")


tools = _load("sfe_tools")
runner = _load("sfe_runner")


def _values(action: str, **changes: object) -> dict[str, object]:
    return {"action": action, "provider": "pt-dgt", "user": "me@example.org", "app_folder": APP, **changes}


def test_the_tool_and_its_parameters() -> None:
    tool = tools.TOOLS["0.2"]
    assert (tool.label, tool.toolset, tool.name) == ("0.2 Manage Accounts", "0 Setup", "Accounts")
    assert [(p.name, p.datatype) for p in tool.parameters] == [
        ("action", "GPString"), ("provider", "GPString"), ("user", "GPString"), ("password", "GPEncryptedString")]
    assert tool.parameter("action").default == "Show state"
    assert tool.parameter("action").values == ("Show state", "Save and test", "Test", "Remove")
    assert "never shown" in tool.description


def test_each_action_runs_its_commands_and_no_password_is_in_them() -> None:
    run = os.path.join(APP, "accounts_run")  # noqa: PTH118 - the paths as the tool joins them

    def out(name: str) -> str:
        return "--json-out=" + os.path.join(run, name)  # noqa: PTH118

    assert tools.calls("0.2", _values("Show state")) == [["config", "accounts", "list", out("accounts.json")]]
    saved, tested = tools.calls("0.2", _values("Save and test"))
    assert saved == ["config", "accounts", "set", "pt-dgt", "--user=me@example.org", out("set.json")]
    assert tested == ["config", "accounts", "test", "pt-dgt", out("test.json")]
    assert tools.calls("0.2", _values("Test")) == [tested]
    assert tools.calls("0.2", _values("Remove"))[0][:4] == ["config", "accounts", "remove", "pt-dgt"]
    assert tools.secret_calls("0.2", _values("Save and test")) == (0,)
    assert all(tools.secret_calls("0.2", _values(action)) == () for action in ("Show state", "Test", "Remove"))
    assert tools.secret_calls("1.1", {"action": "Save and test"}) == ()
    with_password = _values("Save and test", password=CANARY)
    assert CANARY not in json.dumps(tools.calls("0.2", with_password))
    assert tools.tool_run_folder("0.2", with_password) == run  # in the profile, never the workspace
    for wrong, text in (({"provider": ""}, "Choose the provider"), ({"user": " "}, "Give the user name"),
                        ({"action": "Rename"}, "The action must be one of")):
        with pytest.raises(tools.ToolError, match=text):
            tools.calls("0.2", {**_values("Save and test"), **wrong})


def _command_help(command: list[str]) -> str:
    import typer.rich_utils

    previous = typer.rich_utils.MAX_WIDTH
    typer.rich_utils.MAX_WIDTH = 240
    try:
        shown = CliRunner().invoke(app, [*command, "--help"], terminal_width=200)
    finally:
        typer.rich_utils.MAX_WIDTH = previous
    assert shown.exit_code == 0, shown.output
    return plain(shown.output)


def test_every_flag_of_every_action_is_in_its_command_help() -> None:  # T1
    for action in tools.ACCOUNT_ACTIONS:
        for argv in tools.calls("0.2", _values(action)):
            command = [part for part in argv[:4] if not part.startswith("-")][:3]
            assert command[:2] == ["config", "accounts"], argv
            shown = _command_help(command)
            for flag in {part.split("=", 1)[0] for part in argv if part.startswith("--")}:
                assert re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", shown), (action, flag)
            assert runner.option_value(argv, "--json-out")


def test_the_dialog_checks_and_enables_what_each_action_needs(tmp_path: Path) -> None:
    facts = {"providers": ["es-navarra", "pt-dgt"], "accounts": ["pt-dgt"]}

    def found(**changes: object) -> dict[str, str]:
        values = {**_values("Save and test", password=CANARY), **facts, **changes}
        return {name: level for name, level, _text in tools.check("0.2", values)}

    assert found() == {} and found(action="Show state", provider="") == {}
    assert found(user="", password="") == {"user": "error", "password": "error"}
    assert found(provider="") == {"provider": "error"} == found(provider="xx-none")
    assert found(provider="es-navarra") == {"provider": "error"} and found(action="Test", provider="es-navarra") == {}
    texts = [text for _n, _l, text in tools.check("0.2", {**_values("Save and test", provider="es-navarra"), **facts})]
    assert texts == ["es-navarra needs no account: choose Test to check that it answers.",
                     "Give the password of the account."]
    assert tools.enabled("0.2", {"action": "Show state"}) == {"provider": False, "user": False, "password": False}
    assert tools.enabled("0.2", {"action": "Save and test"}) == {"provider": True, "user": True, "password": True}
    assert tools.enabled("0.2", {"action": "Remove"}) == {"provider": True, "user": False, "password": False}
    workspace = tmp_path / "ws"
    lists = workspace / "cache" / "lists"
    lists.mkdir(parents=True)
    items = [{"id": "es-navarra", "access": "direct"}, {"id": "pt-dgt", "access": "account"}]
    (lists / "providers.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    defaults, choices = tools.dialog_values("0.2", {"workspace": str(workspace)})
    assert defaults == {"provider": "pt-dgt"} and choices == {"provider": ("es-navarra", "pt-dgt")}
    assert tools.dialog_facts("0.2", str(workspace)) == {"providers": ["es-navarra", "pt-dgt"], "accounts": ["pt-dgt"]}


CHILD = textwrap.dedent("""
    import json, os, sys
    out = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--json-out=")][0]
    secret = os.environ.get("SFE_SECRET")
    print("secret given" if secret else "no secret", len(secret or ""))
    json.dump({"summary": ["done"], "outputs": {}}, open(out, "w"))
""")


def test_the_runner_gives_the_secret_to_one_child_only_and_drops_it(tmp_path: Path) -> None:
    script = tmp_path / "child.py"
    script.write_text(CHILD, encoding="utf-8")
    run = tmp_path / "run"
    calls = [["set", f"--json-out={run / 'a.json'}"], ["test", f"--json-out={run / 'b.json'}"]]
    secrets = {0: {"SFE_SECRET": CANARY}}
    env = runner.child_environment()
    seen: list[str] = []
    outcome = runner.run_calls(calls, [sys.executable, str(script)], lambda kind, text: seen.append(text),
                               run_dir=run, env=env, secrets=secrets)
    assert outcome.code == 0 and secrets == {} and "SFE_SECRET" not in env
    assert f"secret given {len(CANARY)}" in seen and "no secret 0" in seen  # the second child got none
    assert all(CANARY not in path.read_text(encoding="utf-8") for path in run.rglob("*") if path.is_file())
    assert all(CANARY not in text for text in seen)


class _Parameter:
    def __init__(self, name: str, value: object) -> None:
        self.name, self.value, self.enabled = name, value, True
        self.valueAsText = None if value is None else str(value)


@pytest.fixture
def pyt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """The ``.pyt`` loaded with a stand-in for arcpy, its profile folder in ``tmp_path``."""
    fake = types.ModuleType("arcpy")
    fake.env = types.SimpleNamespace(overwriteOutput=False)  # type: ignore[attr-defined]
    fake.ExecuteError = type("ExecuteError", (Exception,), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "arcpy", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SFE_PYTHON", sys.executable)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    loader = importlib.machinery.SourceFileLoader("sfe_v1_toolbox_accounts", str(SHELL / "structure-from-embeddings.pyt"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    yield module
    sys.modules.pop("sfe_edge", None)


def test_the_tool_passes_the_password_to_the_set_call_only(pyt: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run(spec: Any, values: dict, calls: list, python: str, threads: int, secrets: Any = None) -> None:
        captured.update(values=dict(values), calls=calls, secrets={k: dict(v) for k, v in (secrets or {}).items()})
        captured["kept"] = secrets

    monkeypatch.setattr(pyt, "_run", fake_run)
    spec = tools.TOOLS["0.2"]
    parameters = [_Parameter(name, value) for name, value in (
        ("action", "Save and test"), ("provider", "pt-dgt"), ("user", "me"), ("password", CANARY))]
    pyt._accounts(spec, parameters)
    assert CANARY not in json.dumps(captured["values"]) and CANARY not in json.dumps(captured["calls"])
    assert captured["secrets"] == {0: {"SFE_SECRET": CANARY}} and captured["kept"] == {}  # cleared after the run
    assert captured["values"]["app_folder"].endswith("structure-from-embeddings")
    pyt._update(spec, parameters)
    assert [p.enabled for p in parameters] == [True, True, True, True]
    parameters[0] = _Parameter("action", "Show state")
    pyt._update(spec, parameters)
    assert [p.enabled for p in parameters[1:]] == [False, False, False]


@pytest.mark.skipif(os.name != "nt", reason="the child encrypts with Windows DPAPI")
def test_a_canary_password_through_the_runner_and_the_package_appears_nowhere(tmp_path: Path) -> None:  # T4
    """0.2 Save and test, run by the runner in a real child: the INI holds it encrypted, nothing else holds it."""
    from structure_from_embeddings.base.accounts import Accounts

    accounts_file = tmp_path / "profile" / "accounts.ini"
    env = runner.child_environment(threads=1)
    env.update(PYTHONPATH=str(ROOT / "src"), SFE_ACCOUNTS=str(accounts_file), SFE_CONFIG_DIR=str(tmp_path / "user"),
               SFE_PROJECT=str(tmp_path / "project"))
    values = _values("Save and test", app_folder=str(tmp_path / "app"))
    run = tools.tool_run_folder("0.2", values)
    saved = tools.calls("0.2", values)[0]  # the test call would reach the provider: Show state instead
    calls = [saved, tools.calls("0.2", _values("Show state", app_folder=str(tmp_path / "app")))[0]]
    runner.write_request(run, "0.2", values, calls, tools.CONTRACT)
    seen: list[str] = []
    secrets = {number: {tools.SECRET_ENV: CANARY} for number in tools.secret_calls("0.2", values)}
    prefix = runner.command_line(sys.executable, [], run_dir=run, progress="events", threads=1)
    outcome = runner.run_calls(calls, prefix, lambda kind, text: seen.append(text), run_dir=run, env=env,
                               secrets=secrets, tool="0.2")
    assert outcome.code == 0, seen
    assert any("saved but not tested" in text for text in seen) and secrets == {}
    files = [path for folder in (Path(run), tmp_path / "user") for path in folder.rglob("*") if path.is_file()]
    assert {path.name for path in files} >= {"request.json", "run.log", "summary.json", "set.json", "progress.jsonl"}
    for path in [*files, accounts_file]:
        raw = path.read_bytes()
        assert CANARY.encode() not in raw and CANARY.encode("utf-16-le") not in raw, path
    assert all(CANARY not in text for text in seen) and CANARY not in json.dumps(calls)
    assert "password = dpapi:" in accounts_file.read_text(encoding="utf-8")
    found = Accounts(accounts_file, environ={"SFE_PROJECT": str(tmp_path / "project")}).get("pt-dgt")
    assert found is not None and found.secret == CANARY  # the same Windows user reads it back
