"""Write ``docs/CLI.md``, the reference of every ``sfe`` command, from the command tree.

    python scripts/cli_reference.py          # rewrite docs/CLI.md
    python scripts/cli_reference.py --check  # exit 1 when docs/CLI.md is not current

The reference walks the Click tree that Typer builds (``typer.main.get_command``)
and reads each parameter's option strings, type, default and flags as
attributes, so it works with the Click copy that Typer bundles and with
Click itself. ``tests/test_docs.py::test_cli_reference_is_current`` fails
when a command changes and this file was not run again.
"""

from __future__ import annotations

import sys
import types
import typing
from collections.abc import Iterator
from pathlib import Path, PurePath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "CLI.md"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# the names of 5.2: the annotation of a Typer parameter, or the name of a Click type
TYPE_NAMES = {"int": "int", "integer": "int", "float": "float", "str": "str", "text": "str",
              "Path": "Path", "path": "Path", "bool": "bool", "boolean": "bool"}
OLD_NAMES_HEADING = "## Old command names"


def _cell(text: str) -> str:
    """``text`` on one line of a Markdown table."""
    return " ".join(text.split()).replace("|", "\\|")


def _annotation_name(annotation: Any) -> str:
    """The type of an annotation without ``Optional`` and ``list``: ``Path | None`` and ``list[Path]`` are Path."""
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        inner = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return _annotation_name(inner[0]) if len(inner) == 1 else " or ".join(map(_annotation_name, inner))
    if origin in (list, tuple):
        return _annotation_name(typing.get_args(annotation)[0])
    name = annotation.__name__ if isinstance(annotation, type) else str(annotation)
    return TYPE_NAMES.get(name, name)


def _type(param: Any) -> str:
    if getattr(param, "is_flag", False):
        return "flag"
    descriptor = getattr(param, "type_descriptor", None)
    if descriptor is not None:
        name = _annotation_name(descriptor.annotation)
    else:
        name = TYPE_NAMES.get(param.type.name, param.type.name)
    if getattr(param, "multiple", False):
        name += ", repeatable"
    return name


def _value(value: Any) -> str:
    if isinstance(value, PurePath):
        value = value.as_posix()
    return f'`"{value}"`' if value == "" else f"`{value}`"


def _default(param: Any) -> str:
    if param.required:
        return "required"
    shown = getattr(param, "show_default", None)
    if isinstance(shown, str):
        return _cell(shown)
    default = param.default
    if getattr(param, "is_flag", False):
        return "on" if default else "off"
    if default is None or (isinstance(default, (list, tuple)) and not default):
        return "none"
    if isinstance(default, (list, tuple)):
        return ", ".join(_value(item) for item in default)
    return _value(default)


def _is_argument(param: Any) -> bool:
    return not param.opts[0].startswith("-")


def _argument_name(param: Any) -> str:
    name = param.name.upper()
    many = param.nargs == -1
    text = f"{name}..." if many else name
    return text if param.required else f"[{text}]"


def _options(param: Any) -> str:
    return ", ".join(f"`{opt}`" for opt in [*param.opts, *param.secondary_opts])


def _help(command: Any) -> str:
    return (command.help or "").split("\f")[0].strip()


def _commands(group: Any, path: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Every command under ``group`` in the order of the group's help, with its path."""
    for name, command in group.commands.items():
        if isinstance(getattr(command, "commands", None), dict):
            yield from _commands(command, (*path, name))
        else:
            yield (*path, name), command


def _command_section(path: tuple[str, ...], command: Any) -> list[str]:
    arguments = [p for p in command.params if _is_argument(p)]
    usage = " ".join(["sfe", *path, *map(_argument_name, arguments)])
    lines = [f"### `sfe {' '.join(path)}`", "", f"`{usage} [OPTIONS]`", ""]
    if _help(command):
        lines += [_help(command), ""]
    if command.params:
        lines += ["| Argument or option | Type | Default | Description |", "| --- | --- | --- | --- |"]
        for param in command.params:
            name = f"`{_argument_name(param)}`" if _is_argument(param) else _options(param)
            lines.append(f"| {name} | {_type(param)} | {_default(param)} | {_cell(getattr(param, 'help', None) or '')} |")
        lines.append("")
    return lines


def reference_text() -> str:
    """The text of ``docs/CLI.md`` for the command tree of this checkout."""
    import typer.main

    from structure_from_embeddings.base.errors import (
        Cancelled,
        ConfigError,
        DataError,
        ResourceError,
        SFEError,
    )
    from structure_from_embeddings.cli import app
    from structure_from_embeddings.cli.legacy import (
        FLAT_EVALUATE_MESSAGE,
        REMOVED,
        RENAMED,
        RENAMED_OPTIONS,
    )

    root = typer.main.get_command(app)
    lines = [
        "# Command reference",
        "",
        "Generated from the command tree by `scripts/cli_reference.py`; do not edit it by hand. After a change",
        "to a command, run `python scripts/cli_reference.py` and commit the result",
        "(`tests/test_docs.py::test_cli_reference_is_current` fails until then).",
        "",
        _help(root),
        "",
        "Every command takes `--help`. A default written in words is resolved when the command runs:",
        "`paths.data` and `paths.outputs` are the settings of [CONFIGURATION.md](CONFIGURATION.md).",
        "",
        "## Exit codes",
        "",
        "| Code | Meaning |",
        "| ---: | --- |",
        "| 0 | success |",
        f"| {SFEError.exit_code} | unexpected error: a programming error, printed with its traceback |",
        f"| {ConfigError.exit_code} | configuration or usage error: a bad option or setting, a missing optional "
        "dependency included (the message names the extra to install) |",
        f"| {DataError.exit_code} | data error: a missing or unreadable table, raster or model file, a batch "
        "in which a landscape failed included |",
        f"| {ResourceError.exit_code} | not enough disk or memory: the message gives what is needed and what is "
        "free |",
        f"| {Cancelled.exit_code} | cancelled through the run folder (`cancel.request`); the same command run "
        "again resumes |",
        "",
        "## Root options",
        "",
        "They go before the group: `sfe --run-dir out/map_run --progress events map predict ...`.",
        "",
        "| Option | Type | Default | Description |",
        "| --- | --- | --- | --- |",
        *(f"| {_options(param)} | {_type(param)} | {_default(param)} | {_cell(getattr(param, 'help', None) or '')} |"
          for param in root.params if param.opts[0] != "--help"),
        "",
        "## Commands",
        "",
    ]
    groups = {name: command for name, command in root.commands.items()
              if isinstance(getattr(command, "commands", None), dict)}
    for name, command in root.commands.items():
        if name in groups:
            listed = ", ".join(f"`{' '.join(path[1:])}`" for path, _ in _commands(command, (name,)))
            lines.append(f"- `sfe {name}`: {_help(command)} {listed}.")
        else:
            lines.append(f"- `sfe {name}`: {_help(command)}")
    lines.append("")
    for name, command in root.commands.items():
        if name not in groups:
            lines += _command_section((name,), command)
    for name, group in groups.items():
        lines += [f"## `sfe {name}`", "", _help(group), ""]
        for path, command in _commands(group, (name,)):
            lines += _command_section(path, command)
    lines += [
        OLD_NAMES_HEADING,
        "",
        "The flat names of 0.2 and of the development snapshots of 0.3.0 exit with code 2 and a message.",
        "",
        "### Renamed",
        "",
        "Each prints `` `<old>` is now `sfe <new>`. `` and runs nothing; the options are unchanged, except",
        "`--overwrite` of `data reference` and `data download-dgt`, which is now `--force`.",
        "",
        "| Typed | Now |",
        "| --- | --- |",
        *(f"| `{old}` | `sfe {new}` |" for old, new in RENAMED.items()),
        "",
        f"`sfe evaluate` followed by landscape names or options: {_cell(FLAT_EVALUATE_MESSAGE)}",
        "",
        "### Renamed options",
        "",
        "Each still runs as its new name, with a deprecation note on standard error; no help shows it.",
        "",
        "| Command | Typed | Now |",
        "| --- | --- | --- |",
        *(f"| `sfe {command}` | `{old}` | `{new}` |"
          for command, renamed in RENAMED_OPTIONS.items() for old, new in renamed.items()),
        "",
        "### Removed",
        "",
        "Commands removed in 0.3.0, before the first public release, answer with a message.",
        "",
        "| Typed | Message |",
        "| --- | --- |",
        *(f"| `{name}` | {_cell(message)} |" for name, message in REMOVED.items()),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    text = reference_text()
    if argv == ["--check"]:
        current = REFERENCE.read_text(encoding="utf-8") if REFERENCE.is_file() else ""
        if current != text:
            print(f"{REFERENCE} is not current; run python scripts/cli_reference.py")
            return 1
        print(f"{REFERENCE} is current")
        return 0
    if argv:
        print(__doc__)
        return 2
    REFERENCE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {REFERENCE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
