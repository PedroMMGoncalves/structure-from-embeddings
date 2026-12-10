"""The names of 0.2 and the development snapshots: flat commands, renamed options, and what answers them.

``SfeGroup``, the root group, sends a renamed command to its new path and a
removed one to its removal note, ends a command that raised a package
error with the exit code of the error's class (4 for ``ResourceError``, 5 for
``Cancelled``), and closes the job of the run folder that the root options
opened. ``EvaluateGroup`` sends the
flat ``sfe evaluate NAMES --experiments ...`` form to ``sfe evaluate
structure``. Both fail through ``ctx.fail``, the usage error (exit 2) of the
Click copy that Typer runs on, so this module does not import ``click``.
A command made with ``renamed_options`` runs an old option name of
``RENAMED_OPTIONS`` as its new name, with a deprecation note on standard
error; the old name is in no help.
"""

from __future__ import annotations

from typing import Any

import typer
from typer.core import TyperCommand, TyperGroup

from ..base.errors import SFEError

RENAMED = {
    "landscapes": "data landscapes",
    "add-landscape": "data add",
    "build": "data build",
    "build-baselines": "data baselines",
    "build-features": "data features",
    "build-yearly": "data yearly",
    "build-covariates": "data covariates",
    "build-fuels": "data fuels",
    "build-reference": "data reference",
    "build-burned": "data burned",
    "sample-landscapes": "data sample",
    "download-dgt": "data download-dgt",
    "evaluate-update": "evaluate update",
    "evaluate-hazard": "evaluate hazard",
    "evaluate-trajectory": "evaluate trajectory",
    "evaluate-spatial": "evaluate spatial",
    "evaluate-attribution": "evaluate attribution",
    "evaluate-fuels": "evaluate fuels",
    "train": "map train",
    "predict": "map predict",
    "train-update": "map train-update",
    "update-map": "map update",
}
REMOVED = {
    "evaluate-susceptibility": (
        "`evaluate-susceptibility` was removed in 0.3.0: fire-occurrence ranking is outside the scope; "
        "structural hazard is scored by `sfe evaluate hazard`."
    ),
    "download-burned": (
        "`download-burned` was removed in 0.3.0; `sfe data burned --layers` reads the ICNF layers downloaded "
        "before."
    ),
    "poster-figures": (
        "`poster-figures` was removed in 0.3.0: its four figures are drawn by `sfe figures scaling-regions`, "
        "`map-age`, `attribution` and `model-heads`."
    ),
}
# the options renamed in 0.3.0, by command: still run under their old name, which no help shows
RENAMED_OPTIONS = {
    "data build": {"--keep-laz": "--keep-point-clouds"},
    "map forest-table": {"--field": "--forest-field"},
}
FLAT_EVALUATE_MESSAGE = (
    "`sfe evaluate` is now a group: the structure experiments run with `sfe evaluate structure` "
    "(same arguments and options)."
)


class SfeGroup(TyperGroup):
    """The root group: old names answered with their new path, package errors with their exit code."""

    def resolve_command(self, ctx: typer.Context, args: list[str]) -> Any:  # type: ignore[override]
        if args and args[0] in RENAMED:
            ctx.fail(f"`{args[0]}` is now `sfe {RENAMED[args[0]]}`.")
        if args and args[0] in REMOVED:
            ctx.fail(REMOVED[args[0]])
        return super().resolve_command(ctx, args)

    def invoke(self, ctx: typer.Context) -> Any:  # type: ignore[override]
        from ..base.jobs import close_job

        try:
            return super().invoke(ctx)
        except SFEError as exc:
            typer.secho(str(exc), err=True, fg=typer.colors.RED)
            raise typer.Exit(code=exc.exit_code) from exc
        finally:
            close_job()  # the run folder's lock, watcher and end event (--run-dir, --progress events)


class EvaluateGroup(TyperGroup):
    """``sfe evaluate``: a token that is not one of its commands (nor ``--help``) is the flat form."""

    def parse_args(self, ctx: typer.Context, args: list[str]) -> list[str]:  # type: ignore[override]
        if args and args[0] not in self.commands and args[0] not in ctx.help_option_names:
            ctx.fail(FLAT_EVALUATE_MESSAGE)
        return super().parse_args(ctx, args)


class RenamedOptions(TyperCommand):
    """A command that runs the old names of its options (``renamed``, old to new) as the new ones, with a note."""

    renamed: dict[str, str] = {}

    def parse_args(self, ctx: typer.Context, args: list[str]) -> list[str]:  # type: ignore[override]
        given = []
        for index, arg in enumerate(args):
            if arg == "--":  # what follows is not an option
                given += args[index:]
                break
            name, equals, value = arg.partition("=")
            if name in self.renamed:
                if not ctx.resilient_parsing:
                    typer.secho(f"warning: {name} is deprecated; use {self.renamed[name]}", err=True,
                                fg=typer.colors.YELLOW)
                arg = self.renamed[name] + equals + value
            given.append(arg)
        return super().parse_args(ctx, given)


def renamed_options(command: str) -> type[TyperCommand]:
    """The command class of ``command`` (``"map forest-table"``): its ``RENAMED_OPTIONS`` run as their new names."""
    return type("RenamedOptions", (RenamedOptions,), {"renamed": dict(RENAMED_OPTIONS[command])})
