"""The Typer objects of the command line, the root callback and ``sfe version``.

``sfe data`` and ``sfe figures`` hold product and research commands: they
list the product commands first, and a research command says so at the
start of its help (``RESEARCH``), so that the line between the two
(SPEC_v1 1.3) shows in the command line itself.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import typer
from typer.core import TyperGroup

from .. import __version__
from .common import use_temp_folder
from .legacy import EvaluateGroup, SfeGroup

RESEARCH = "Research:"  # the start of the help of a research command in a group of products and research


class ProductsFirstGroup(TyperGroup):
    """A group that lists its product commands first, then those whose help starts with ``RESEARCH``."""

    def __init__(self, **attrs: Any) -> None:
        super().__init__(**attrs)
        research = {name for name, command in self.commands.items() if (command.help or "").startswith(RESEARCH)}
        self.commands = dict(sorted(self.commands.items(), key=lambda item: item[0] in research))  # stable


app = typer.Typer(cls=SfeGroup, no_args_is_help=True, add_completion=False)
data_app = typer.Typer(cls=ProductsFirstGroup, help="Landscapes and their per-cell tables.", no_args_is_help=True)
evaluate_app = typer.Typer(
    cls=EvaluateGroup, help="Experiments and tests behind the documented results.", no_args_is_help=True
)
map_app = typer.Typer(help="Model files and map products.", no_args_is_help=True)
figures_app = typer.Typer(
    cls=ProductsFirstGroup, help="Figures from saved runs and maps, one PNG each.", no_args_is_help=True
)
config_app = typer.Typer(help="Layered settings and credentials; the check of a machine.", no_args_is_help=True)
providers_app = typer.Typer(
    help="LiDAR providers: the shipped entries, your own and your local point clouds.", no_args_is_help=True
)
accounts_app = typer.Typer(
    help="Accounts of the LiDAR providers: one each, encrypted in your user profile.", no_args_is_help=True
)
hazard_heads_app = typer.Typer(
    help=f"{RESEARCH} the battery of hazard heads for groups 3 and 4 (closed and low stands): prepare the base, "
         "fit the variants, write the tables.",
    no_args_is_help=True,
)
for sub, name in ((data_app, "data"), (evaluate_app, "evaluate"), (map_app, "map"),
                  (figures_app, "figures"), (config_app, "config")):
    app.add_typer(sub, name=name)
data_app.add_typer(providers_app, name="providers")
config_app.add_typer(accounts_app, name="accounts")
evaluate_app.add_typer(hazard_heads_app, name="hazard-heads")


class Progress(StrEnum):
    """How a run reports its progress: the usual text, or also one ``@@sfe`` JSON line per event."""

    text = "text"
    events = "events"


@app.callback()
def _setup(
    run_dir: Path | None = typer.Option(
        None, "--run-dir",
        help="run folder: lock, progress.jsonl, unit states for resume, cancel.request; a rerun with the same "
             "values skips the finished units",
    ),
    progress: Progress = typer.Option(
        Progress.text, "--progress", help="text, or events: also one '@@sfe {json}' line per event on stdout"
    ),
    threads: int | None = typer.Option(
        None, "--threads", min=1,
        help="threads of every numeric library (OMP, MKL, OpenBLAS, numexpr, GDAL, torch, LAZ) "
             "[default: the threads of `sfe config set`, else as the environment sets them]",
    ),
) -> None:
    """structure-from-embeddings: canopy structure and structural fire hazard from satellite embeddings and LiDAR."""
    from ..base.jobs import apply_threads, open_job

    if threads is not None:
        apply_threads(threads)
    else:
        _saved_threads()
    use_temp_folder()
    if run_dir is not None or progress is Progress.events:
        open_job(run_dir, events=progress is Progress.events)


def _saved_threads() -> None:
    """The threads of the user settings, for the variables the environment leaves unset."""
    from ..base.errors import ConfigError
    from ..base.jobs import apply_threads
    from ..base.settings import load_run_settings

    try:
        saved = load_run_settings().threads
    except ConfigError:
        return  # an unreadable settings file is reported by the commands that read it
    if saved is not None:
        apply_threads(saved, override=False)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(f"structure-from-embeddings {__version__}")
