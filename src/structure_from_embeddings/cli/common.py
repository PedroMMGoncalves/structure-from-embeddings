"""What the commands share: options, parsers, default folders, the batch runner and the temp folder."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import typer

from ..base.errors import ConfigError, DataError, MissingDependencyError
from ..base.settings import load_paths
from ..data.landscapes import DEFAULT_REGISTRY, Landscape

REGISTRY_OPTION = typer.Option(
    [DEFAULT_REGISTRY], "--registry", help="landscape registry (YAML); repeat to merge several"
)
DATA_ROOT_OPTION = typer.Option(
    None, "--data-root", help="folder holding one folder per landscape", show_default="paths.data"
)
FORCE_OPTION = typer.Option(False, "--force", help="rebuild even when the table exists")
PROJECT_ROOT_HELP = ("project folder whose config/local holds the project's settings and credentials "
                     "[default: SFE_PROJECT, else the working directory]")
JSON_OUT_OPTION = typer.Option(
    None, "--json-out", help="write the outputs, a short summary, the warnings and the limits of the run as JSON"
)
JSON_OUT_SCHEMA = 1
SUMMARY_LINES = 6  # at most this many summary lines in the JSON result
RESTART_OPTION = typer.Option(
    False, "--force", help="with --run-dir: forget what the run folder kept of earlier runs and start again"
)
RESULT_UNIT = "result"  # the unit of a command that is resumed as a whole: its result
# the help of --forest-field and --forest-table in every command that takes them, and their defaults where the
# shipped mapping tables fill a gap (data.forest.resolve_mapping)
FOREST_FIELD_HELP = "field of --forest with the forest types"
FOREST_TABLE_HELP = "CSV value,hazard_type[,label] from the field's values to hazard types (sfe map forest-table writes one)"
SHIPPED_FIELD = " [default: the field a shipped mapping table declares]"
SHIPPED_TABLE = " [default: the shipped table that declares the field]"
# the context inputs of a model folder (data.context): sfe map train asks for them, sfe map predict may replace
# their sources
INPUTS_OPTION = typer.Option(
    "", "--inputs", help="context inputs beside the embeddings: study (those of the retained model, with --model "
                         "temporal) or a comma list of ctx, type, fire, terrain, years; none when empty"
)
BURNED_OPTION = typer.Option(
    None, "--burned", help="burned areas for the fire inputs: a polygon layer with a year field (--burned-field), or "
                           "a folder of zipped burned-area layers, one per period (ardida_<period>.zip)"
)
BURNED_FIELD_OPTION = typer.Option(None, "--burned-field", help="field of --burned with the year of each fire")
DEM_HELP = "terrain model for the terrain inputs: copernicus (Copernicus DEM GLO-30, read online) or a raster file"


def write_json_items(
    path: Path | None,
    *,
    command: str,
    items: Sequence[Any],
    summary: Sequence[str],
    warnings: Sequence[str] = (),
    status: str = "success",
) -> None:
    """Write the JSON result of a list command (``--json-out``): the result fields plus ``items``.

    The toolbox reads these files as its list caches
    (``<workspace>/cache/lists/<name>.json``); nothing is written when
    ``path`` is None.
    """
    if path is None:
        return
    from ..base.files import write_json_atomic

    write_json_atomic(path, {
        "schema": JSON_OUT_SCHEMA, "command": command, "status": status, "outputs": {},
        "summary": list(summary)[:SUMMARY_LINES], "warnings": list(warnings), "limits": [], "test": None,
        "items": list(items),
    })


def replay_finished(
    command: str,
    arguments: Mapping[str, Any],
    json_out: Path | None,
    *,
    force: bool,
    inputs: Mapping[str, Path | None] | None = None,
    stamps: Mapping[str, Any] | None = None,
) -> bool:
    """With ``--run-dir``: compare this request with the run folder's, and reuse a finished result.

    The stamps are the arguments (without ``--json-out`` and ``--force``), the
    sha256 of each file of ``inputs`` and ``stamps``. When the command
    finished earlier with the same stamps and its outputs are unchanged, its
    summary is printed, its ``--json-out`` written again and True returned;
    otherwise False, and the command runs (other stamps with a finished
    result: ConfigError naming the keys, exit 2; ``force`` starts again).
    """
    from ..base.files import input_stamp
    from ..base.jobs import current

    job = current()
    if job.folder is None:
        return False
    recorded = {key: value for key, value in arguments.items() if key not in ("json_out", "force")}
    recorded.update({f"{key} sha256": input_stamp(path) for key, path in (inputs or {}).items()})
    recorded.update(stamps or {})
    job.resume(command, recorded, force=force)
    record = job.finished(command, RESULT_UNIT)
    if record is None:
        return False
    result = record["result"]
    job.log(f"`{command}` finished in an earlier run with the same values; its outputs are kept")
    for line in result.get("summary", []):
        typer.echo(line)
    write_json_out(json_out, command=command, outputs=result.get("outputs", {}), summary=result.get("summary", []),
                   warnings=result.get("warnings", []), limits=result.get("limits", []), test=result.get("test"))
    return True


def finish_command(
    command: str,
    json_out: Path | None,
    *,
    outputs: Mapping[str, Path],
    summary: Sequence[str],
    warnings: Sequence[str] = (),
    limits: Sequence[str] = (),
    test: Mapping[str, Any] | None = None,
) -> None:
    """Write the ``--json-out`` result; with ``--run-dir``, also mark the command finished with that result."""
    from ..base.jobs import current

    write_json_out(json_out, command=command, outputs=outputs, summary=summary, warnings=warnings, limits=limits,
                   test=test)
    existing = {key: Path(path) for key, path in outputs.items() if Path(path).is_file()}
    job = current()
    for key, path in existing.items():
        job.output(key, path)
    job.finish(command, RESULT_UNIT, existing.values(), result={
        "outputs": {key: str(path) for key, path in existing.items()}, "summary": list(summary)[:SUMMARY_LINES],
        "warnings": list(warnings), "limits": list(limits), "test": dict(test) if test else None,
    })


def write_json_out(
    path: Path | None,
    *,
    command: str,
    outputs: Mapping[str, Path],
    summary: Sequence[str],
    warnings: Sequence[str] = (),
    limits: Sequence[str] = (),
    test: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write the result of a command that succeeded as JSON (``--json-out``); nothing when ``path`` is None.

    Only outputs that exist are listed; ``extra`` adds keys after the
    standard ones (the landscape names of ``data add --aoi``). The file is
    written as ``<name>.part`` and renamed, so a reader never sees half of it.
    """
    if path is None:
        return
    payload = {
        "schema": JSON_OUT_SCHEMA,
        "command": command,
        "status": "success",
        "outputs": {key: str(value) for key, value in outputs.items() if Path(value).is_file()},
        "summary": list(summary)[:SUMMARY_LINES],
        "warnings": list(warnings),
        "limits": list(limits),
        "test": dict(test) if test else None,
        **(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    part.replace(path)


def default_data_root(value: Path | None) -> Path:
    """``value``, else ``paths.data`` from the settings (``data`` in the project folder unless set).

    Resolved when the command runs, inside its ``try``: an unreadable settings
    file is a ConfigError (exit 2).
    """
    return value if value is not None else load_paths().data


def default_output(value: Path | None, name: str) -> Path:
    """``value``, else ``<paths.outputs>/<name>`` (``outputs`` in the project folder unless set)."""
    return value if value is not None else load_paths().outputs / name


def settings_workspace(*, required: bool) -> Path | None:
    """The workspace of the user settings (``sfe config set``); ConfigError when ``required`` and none is set."""
    from ..base.settings import load_run_settings

    workspace = load_run_settings().workspace
    if workspace is None and required:
        raise ConfigError("no workspace is set: run `sfe config set --workspace FOLDER` (tool 0.1) first")
    return None if workspace is None else Path(workspace)


def product_manifest(output: Path) -> Path:
    """The manifest of a single-file product: ``<stem>.manifest.json`` beside it (``map.tif``: ``map.manifest.json``)."""
    return output.with_name(f"{output.stem}.manifest.json")


def default_of(function: Callable[..., Any], name: str) -> Any:
    """The default of ``function``'s parameter ``name``: a fixed value that a run's manifest records."""
    return inspect.signature(function).parameters[name].default


def comma_list(text: str) -> list[str]:
    """The non-empty, stripped items of a comma list, in order (``"a, ,b"`` -> ``["a", "b"]``)."""
    return [part.strip() for part in text.split(",") if part.strip()]


def parse_bbox(text: str) -> tuple[float, float, float, float]:
    """``min_lon,min_lat,max_lon,max_lat`` as four floats; a ConfigError otherwise."""
    try:
        parts = [float(v) for v in text.split(",")]
    except ValueError as exc:
        raise ConfigError(f"--bbox is not four numbers: {exc}") from exc
    if len(parts) != 4:
        raise ConfigError("--bbox must be min_lon,min_lat,max_lon,max_lat")
    return (parts[0], parts[1], parts[2], parts[3])


def year_range(text: str) -> list[int]:
    """``"2017-2024"`` -> the years from 2017 to 2024, ``"2019"`` -> ``[2019]``; a ConfigError otherwise."""
    first, _, last = text.partition("-")
    try:
        return list(range(int(first), int(last or first) + 1))
    except ValueError as exc:
        raise ConfigError(f"--years must be first-last, e.g. 2017-2024, not {text!r}") from exc


def cap(value: int) -> int | None:
    """A cell cap of the command line: 0 means every cell (None)."""
    return value or None


def run_batch(
    chosen: Sequence[Landscape],
    step: Callable[[Landscape], object],
    *,
    command: str,
    skip: Callable[[Landscape], str | None] | None = None,
    log: Callable[[str], None] = typer.echo,
) -> None:
    """Run ``step`` on each landscape in order; one that fails does not stop the others.

    ``skip(landscape)`` returns a message to print instead of running the
    step, or None. A failure (any Exception) is printed in red on stderr as
    ``<name>: <type>: <message>``; at the end a DataError names every
    landscape that failed (exit 3). A missing optional package stops the
    batch at once (exit 2): it would fail every landscape the same way.
    """
    failed: list[str] = []
    for landscape in chosen:
        message = skip(landscape) if skip is not None else None
        if message is not None:
            log(message)
            continue
        try:
            step(landscape)
        except MissingDependencyError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported, the others still run
            typer.secho(f"{landscape.name}: {type(exc).__name__}: {exc}", err=True, fg=typer.colors.RED)
            failed.append(landscape.name)
    if failed:
        raise DataError(f"{command} failed for: {', '.join(failed)}")


def use_temp_folder() -> None:
    """Point joblib's spill folder at ``paths.temp`` from the settings, when one is set.

    Parallel fits write their training tables to a temporary folder, several
    GB at a time. Where the system temporary folder is unusable (Microsoft
    Store Python) that is the working directory, which may be a small or
    synced disk. ``JOBLIB_TEMP_FOLDER`` in the environment still wins.
    """
    if os.environ.get("JOBLIB_TEMP_FOLDER"):
        return
    try:
        temp = load_paths().temp
    except ConfigError:
        return
    if temp:
        Path(temp).mkdir(parents=True, exist_ok=True)
        os.environ["JOBLIB_TEMP_FOLDER"] = str(temp)

