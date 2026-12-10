"""The command tree of the CLI: its groups, the old names, the module form and the error exits."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import typer
import typer.main
from typer.testing import CliRunner

from structure_from_embeddings.base.errors import ConfigError, DataError, MissingDependencyError
from structure_from_embeddings.cli import app
from structure_from_embeddings.cli.legacy import (
    FLAT_EVALUATE_MESSAGE,
    REMOVED,
    RENAMED,
    RENAMED_OPTIONS,
    RenamedOptions,
    SfeGroup,
)
from structure_from_embeddings.data.tables import TABLES

from .helpers import plain

SRC = Path(__file__).resolve().parents[2] / "src"
PACKAGE = SRC / "structure_from_embeddings"
# every command of each group (D1); the root holds these groups and version
GROUPS = {
    "data": {"landscapes", "add", "build", "baselines", "features", "yearly", "covariates", "fuels",
             "reference", "burned", "sample", "download-dgt", "years", "plan", "propose", "providers"},
    "evaluate": {"structure", "update", "hazard", "trajectory", "spatial", "attribution", "fuels", "hazard-heads"},
    "map": {"train", "test", "models", "predict", "train-update", "update", "hazard", "forest-table"},
    "figures": {"curve", "layers", "prediction", "scaling", "scaling-regions", "map-age", "attribution",
                "model-heads", "landscape-maps", "study-area", "hazard-maps", "hazard-landscapes",
                "update-plane", "update-maps", "map-sheet"},
    "config": {"init", "show", "set", "check", "accounts"},
}


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0 and result.output.startswith("structure-from-embeddings ")


def test_command_groups_list_every_command() -> None:
    root = typer.main.get_command(app)
    assert set(root.commands) == {*GROUPS, "version"}
    shown = plain(CliRunner().invoke(app, ["--help"], terminal_width=200).output)
    for name in (*GROUPS, "version"):
        assert re.search(rf"\b{re.escape(name)}\b", shown), name
    for group, commands in GROUPS.items():
        assert set(root.commands[group].commands) == commands, (group, set(root.commands[group].commands) ^ commands)
        result = CliRunner().invoke(app, [group, "--help"], terminal_width=200)
        assert result.exit_code == 0, result.output
        for name in commands:
            assert re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", plain(result.output)), (group, name)
    assert set(root.commands["data"].commands["providers"].commands) == {"list", "show", "add-local", "fetch"}
    assert set(root.commands["config"].commands["accounts"].commands) == {"list", "set", "test", "remove"}
    assert set(root.commands["evaluate"].commands["hazard-heads"].commands) == {
        "prepare", "build-baselines", "yearly-embeddings", "fit", "report", "compare", "confirm",
        "transfer", "intervals"}


def test_data_and_figures_list_their_products_first_and_mark_their_research() -> None:
    root = typer.main.get_command(app)
    research = {"data": {"baselines", "sample", "features", "yearly", "covariates", "fuels", "reference",
                         "burned", "download-dgt"},
                "figures": GROUPS["figures"] - {"map-sheet"}}
    for group, names in research.items():
        listed = list(root.commands[group].commands)
        marked = [name for name in listed if (root.commands[group].commands[name].help or "").startswith("Research:")]
        assert set(marked) == names, group
        assert listed[-len(names):] == marked, group  # after every product command
    shown = plain(CliRunner().invoke(app, ["figures", "--help"], terminal_width=200).output)
    assert shown.index("map-sheet") < shown.index("curve")


def test_renamed_commands_name_their_new_path() -> None:
    for old, new in RENAMED.items():
        result = CliRunner().invoke(app, [old, "--help"])
        assert result.exit_code == 2, (old, result.output)
        assert f"`{old}` is now `sfe {new}`." in plain(result.output), old
        assert CliRunner().invoke(app, [*new.split(), "--help"]).exit_code == 0, new


def test_renamed_options_run_as_their_new_names_and_no_help_shows_them(monkeypatch) -> None:
    import typer.rich_utils

    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 240)  # rich laid out wide enough to show long options
    root = typer.main.get_command(app)
    for command, renamed in RENAMED_OPTIONS.items():
        group, name = command.split()
        target = root.commands[group].commands[name]
        assert isinstance(target, RenamedOptions) and target.renamed == renamed, command
        options = {opt for param in target.params for opt in (*param.opts, *param.secondary_opts)}
        shown = plain(CliRunner().invoke(app, [group, name, "--help"], terminal_width=200).output)
        for old, new in renamed.items():
            assert new in options and old not in options, (command, old)
            assert new in shown and not re.search(rf"(?<![\w-]){re.escape(old)}(?![\w-])", shown), (command, old)


def test_removed_commands_name_the_version() -> None:
    assert set(REMOVED) == {"evaluate-susceptibility", "download-burned", "poster-figures"}
    for name, message in REMOVED.items():
        result = CliRunner().invoke(app, [name])
        assert result.exit_code == 2, (name, result.output)
        assert plain(message) in plain(result.output), name
        assert "removed in 0.3.0" in message and "before-removals" not in message


def test_flat_evaluate_points_to_evaluate_structure() -> None:
    for args in (["north", "centre"], ["--experiments", "within"]):
        result = CliRunner().invoke(app, ["evaluate", *args])
        assert result.exit_code == 2, result.output
        assert FLAT_EVALUATE_MESSAGE in plain(result.output)
    assert CliRunner().invoke(app, ["evaluate", "--help"]).exit_code == 0
    assert CliRunner().invoke(app, ["evaluate", "structure", "--help"]).exit_code == 0


def test_tables_name_commands_that_exist() -> None:
    for spec in TABLES.values():
        assert CliRunner().invoke(app, [*spec.command.split(), "--help"]).exit_code == 0, spec.command


def test_package_errors_exit_with_the_code_of_their_class() -> None:
    probe = typer.Typer(cls=SfeGroup)
    errors = {"config": ConfigError("bad option"), "data": DataError("no table"),
              "extra": MissingDependencyError("torch", "nn", "the net model"), "other": ValueError("bad value")}

    def raising(error: Exception):
        def command() -> None:
            raise error

        return command

    for name, error in errors.items():
        probe.command(name)(raising(error))
    results = {name: CliRunner().invoke(probe, [name]) for name in errors}
    assert {name: result.exit_code for name, result in results.items()} == {
        "config": 2, "data": 3, "extra": 2, "other": 1,
    }
    assert "no table" in results["data"].output
    assert isinstance(results["other"].exception, ValueError)  # not a package error: its traceback stays


def test_module_form_runs() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [env.get("PYTHONPATH")])])
    completed = subprocess.run(
        [sys.executable, "-m", "structure_from_embeddings.cli", "version"],
        capture_output=True, text=True, env=env, timeout=120, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("structure-from-embeddings ")


def _strings(path: Path) -> list[tuple[int, str]]:
    """Every string constant of a module (docstrings and the literal parts of f-strings included)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [(node.lineno, node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)]


def test_no_source_names_an_old_command() -> None:
    old_names = sorted({*RENAMED, *REMOVED})
    everywhere = [re.compile(rf"`sfe {re.escape(old)}(?![\w-])") for old in old_names]
    everywhere += [re.compile(rf"\bsee {re.escape(old)}(?![\w-])") for old in old_names]
    in_cli = [re.compile(rf"`{re.escape(old)}(`| --)") for old in old_names]
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative == "cli/legacy.py":
            continue
        rules = everywhere + (in_cli if relative.startswith("cli/") else [])
        for line, text in _strings(path):
            found += [f"{relative}:{line}: {rule.pattern}" for rule in rules if rule.search(text)]
    assert not found, found
