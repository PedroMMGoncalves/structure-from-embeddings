"""`sfe config`: the settings and credentials templates, the resolved settings, the run settings and the check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from ..base.errors import ConfigError
from .common import JSON_OUT_OPTION, PROJECT_ROOT_HELP, write_json_items, write_json_out
from .groups import config_app

if TYPE_CHECKING:
    from ..base.machine import Row

LISTS_FOLDER = ("cache", "lists")  # <workspace>/cache/lists: the list caches the toolbox dialogs read


@config_app.command("init")
def config_init(
    scope: str = typer.Option("user", "--scope", help="user (recommended) or local"),
    force: bool = typer.Option(False, "--force", help="overwrite existing templates"),
    project_root: Path | None = typer.Option(None, "--project-root", help=PROJECT_ROOT_HELP),
) -> None:
    """Create settings.toml and credentials.toml templates.

    The default scope is the user profile (`%APPDATA%\\structure-from-embeddings` on Windows),
    outside the git checkout. `--scope local` writes `config/local/` and is
    gitignored.
    """
    from ..base.settings import init_config

    try:
        paths = init_config(scope=scope, project_root=project_root, force=force)
    except ConfigError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc
    for path in paths:
        typer.echo(str(path))
    typer.secho(
        "Credentials file: fill only [dgt] username/password. Never commit it.",
        fg=typer.colors.YELLOW,
    )


@config_app.command("show")
def config_show(
    project_root: Path | None = typer.Option(None, "--project-root", help=PROJECT_ROOT_HELP),
) -> None:
    """Print resolved settings and the credential source (password redacted)."""
    from ..base.settings import load_settings

    settings = load_settings(project_root=project_root)
    typer.echo(json.dumps(settings.redacted(), indent=2, default=str))


@config_app.command("set")
def config_set(
    workspace: Path | None = typer.Option(
        None, "--workspace", help="folder for caches, landscapes, models and run folders; made when missing"
    ),
    threads: int | None = typer.Option(None, "--threads", min=1, help="threads per process of every numeric library"),
    device: str | None = typer.Option(None, "--device", help="auto, cpu or cuda"),
    disk_reserve_gb: float | None = typer.Option(
        None, "--disk-reserve-gb", min=0.0, help="disk space to keep free, GB; work that would use it is refused"
    ),
    keep_point_clouds: bool | None = typer.Option(
        None, "--keep-point-clouds/--no-keep-point-clouds", help="keep downloaded point clouds after a build"
    ),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Save the workspace and the run settings in the user settings file; its other lines stay.

    Only the options given change. The workspace is made when missing and
    must be writable; its `cache/lists` folder holds the lists the toolbox
    dialogs read.
    """
    from ..base.machine import writable
    from ..base.settings import DEVICES, load_run_settings, save_run_settings

    if device is not None and device not in DEVICES:
        raise ConfigError(f"--device must be one of {', '.join(DEVICES)}, not {device!r}")
    if workspace is not None:
        workspace = workspace.expanduser().resolve()
        try:
            workspace.joinpath(*LISTS_FOLDER).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigError(f"Workspace {workspace} is not writable ({exc.strerror or exc})") from exc
        if not writable(workspace):
            raise ConfigError(f"Workspace {workspace} is not writable")
    changes = {"workspace": workspace, "threads": threads, "device": device, "disk_reserve_gb": disk_reserve_gb,
               "keep_point_clouds": keep_point_clouds}
    path = save_run_settings(changes) if any(value is not None for value in changes.values()) else None
    saved = load_run_settings()
    lines = [
        f"settings file: {path}" if path is not None else "nothing changed",
        f"workspace: {saved.workspace or '(not set)'}",
        f"threads per process: {saved.threads or '(not set)'}; device: {saved.device}",
        f"disk reserve: {saved.disk_reserve_gb:g} GB; keep point clouds: {'yes' if saved.keep_point_clouds else 'no'}",
    ]
    for line in lines:
        typer.echo(line)
    write_json_out(json_out, command="config set", outputs={"settings": path} if path is not None else {},
                   summary=lines)


@config_app.command("check")
def config_check(
    online: bool = typer.Option(
        False, "--online", help="also one request per embedding source and per provider index (nothing downloaded)"
    ),
    toolbox_contract: int | None = typer.Option(
        None, "--toolbox-contract", help="the contract of the toolbox that asks; another one than the package's "
                                         "is an error"
    ),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Check this machine: Python, package, extras, torch and the GPU, the family auto picks, workspace, disk, threads.

    Each row is OK, a warning or an error, with its fix. One row lists
    the LiDAR providers, and one per provider that needs an account gives
    the state of that account (no request). With --online, one request per
    embedding source and one HEAD per provider index. Exit 2 when a row is
    an error (wrong toolbox contract, no workspace or one that is not
    writable, a provider entry that cannot be read); warnings inform. With
    --json-out, the rows are its items.
    """
    from ..base.machine import (
        Row,
        exit_code,
        extra_rows,
        gpu_facts,
        gpu_rows,
        package_row,
        python_row,
        threads_row,
        workspace_rows,
    )
    from ..base.settings import load_run_settings

    saved = load_run_settings()
    facts = gpu_facts()
    rows = [python_row(), package_row(toolbox_contract), *extra_rows(), *gpu_rows(facts, saved.device)]
    rows.append(Row("Default model family", "ok", _auto_family(bool(facts["cuda"]), saved.device)))
    rows += workspace_rows(saved.workspace, saved.disk_reserve_gb)
    rows.append(threads_row(saved.threads))
    rows.append(_providers_row(saved.workspace))
    rows += _account_rows(saved.workspace)
    if online:
        rows += _online_rows()
        rows += _provider_reach_rows(saved.workspace)
    for row in rows:
        typer.echo(row.text())
    counts = {state: sum(row.state == state for row in rows) for state in ("ok", "warning", "error")}
    summary = [f"{counts['ok']} rows OK, {counts['warning']} warnings, {counts['error']} errors"]
    code = exit_code(rows)
    write_json_items(json_out, command="config check", items=[row.as_dict() for row in rows], summary=summary,
                     warnings=[f"{row.name}: {row.value}. Fix: {row.fix}" for row in rows if row.state == "warning"],
                     status="error" if code else "success")
    if code:
        raise ConfigError("; ".join(f"{row.value}: {row.fix}" for row in rows if row.state == "error"))


def _auto_family(cuda: bool, device: str) -> str:
    """The family `auto` will pick (``methods.families.registry.choose_default``) on this machine and device."""
    from ..methods.families.registry import choose_default

    chosen = choose_default(cuda and device != "cpu")
    why = "the device is cpu" if cuda and device == "cpu" else ("a CUDA GPU is present" if cuda else "no CUDA GPU")
    return f"auto will pick {chosen} ({why})"


def _providers_row(workspace: Path | None) -> Row:
    """The LiDAR providers the tools can use (no request): their ids, or the entry that cannot be read."""
    from ..base.machine import Row
    from ..catalog.providers import load_providers

    try:
        providers = load_providers(workspace)
    except ConfigError as exc:
        return Row("LiDAR providers", "error", str(exc), "correct or remove the entry file it names")
    verified = sum(1 for provider in providers if provider.verified)
    return Row("LiDAR providers", "ok", f"{len(providers)}: {', '.join(p.id for p in providers)}; "
                                       f"{verified} verified online")


def _account_rows(workspace: Path | None) -> list[Row]:
    from .account_commands import account_rows

    return list(account_rows(workspace))


def _provider_reach_rows(workspace: Path | None) -> list[Row]:
    """One HEAD per provider index that is not local (sfe config check --online)."""
    from ..base.machine import Row
    from ..catalog import reach
    from ..catalog.providers import load_providers

    try:
        providers = load_providers(workspace)
    except ConfigError:
        return []  # the providers row says why
    rows = []
    for provider_id, url in reach.provider_endpoints(providers):
        if url is None:
            rows.append(Row(f"Reach {provider_id}", "warning", "its index names nothing to ask for: not tried",
                            "check the entry's index"))
            continue
        state, text = reach.probe(url)
        fix = "" if state == "ok" else "check the network, the proxy (HTTPS_PROXY) or the firewall"
        rows.append(Row(f"Reach {provider_id}", state, text, fix))
    return rows


def _online_rows() -> list[Row]:
    from ..base.machine import Row
    from ..catalog.reach import embedding_endpoints, reach

    rows: list[Row] = []
    for source, url in embedding_endpoints():
        if url is None:
            rows.append(Row(f"Reach {source}", "warning", "its reader is not installed: not tried",
                            "install the extra of this embedding source"))
            continue
        state, text = reach(url)
        fix = "" if state == "ok" else "check the network, the proxy (HTTPS_PROXY) or the firewall"
        rows.append(Row(f"Reach {source}", state, text, fix))
    return rows
