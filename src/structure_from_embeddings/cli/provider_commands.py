"""``sfe data providers``: the LiDAR provider registry, local point clouds and the fetch of tiles (tool 1.3)."""

from __future__ import annotations

from pathlib import Path

import typer

from ..base.errors import ConfigError
from .common import (
    JSON_OUT_OPTION,
    comma_list,
    settings_workspace,
    write_json_items,
    write_json_out,
)
from .groups import providers_app


def _class_numbers(text: str, option: str) -> list[int]:
    try:
        values = [int(part) for part in comma_list(text)]
    except ValueError as exc:
        raise ConfigError(f"{option} must be whole numbers separated by commas, not {text!r}") from exc
    if any(not 0 <= value <= 255 for value in values):
        raise ConfigError(f"{option} holds a class outside 0-255: {text!r}")
    return values


@providers_app.command("list")
def list_providers(json_out: Path | None = JSON_OUT_OPTION) -> None:
    """List the LiDAR providers: the shipped entries and those of the workspace, highest priority first."""
    from ..catalog.providers import load_providers

    providers = load_providers(settings_workspace(required=False))
    for provider in providers:
        surveys = ", ".join(f"{s.id} {s.years_text()}" for s in provider.surveys)
        verified = f"verified {provider.verified}" if provider.verified else "not verified online"
        typer.echo(f"{provider.id:20s} {provider.priority:>4d}  {provider.access['type']:8s} {provider.grid_crs:11s} "
                   f"{surveys}  ({verified})  {provider.name}")
    counts = {origin: sum(1 for p in providers if p.origin == origin and not p.local) for origin in ("shipped", "user")}
    local = sum(1 for p in providers if p.local)
    summary = [f"{len(providers)} providers: {counts['shipped']} shipped, {counts['user']} of the user, {local} local",
               f"{sum(1 for p in providers if p.verified)} verified online"]
    write_json_items(json_out, command="data providers list", items=[p.summary() for p in providers], summary=summary)


@providers_app.command("show")
def show_provider(
    provider_id: str = typer.Argument(..., metavar="ID", help="provider id, e.g. pt-dgt"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Show one provider entry: its surveys and indexes, access, CRS, classes, licence and coverage."""
    from ..catalog.indexes import readable_offline
    from ..catalog.providers import find_provider, licence_text, load_providers
    from ..lidar.blocks import ClassRule

    provider = find_provider(load_providers(settings_workspace(required=False)), provider_id)
    item = provider.summary()
    item["classification"] = {key: list(value) if isinstance(value, tuple) else value
                              for key, value in provider.classification.items()}
    rule = ClassRule.from_entry(provider.classification)
    item["coverage"] = provider.coverage
    item["tiles_offline"] = {survey.id: readable_offline(survey) for survey in provider.surveys}
    lines = [f"{provider.id}: {provider.name} ({provider.origin}, {provider.path})",
             f"priority {provider.priority}; access {provider.access['type']}"
             + (f" (account {provider.access['account']})" if provider.access.get("account") else "")
             + f"; {'verified ' + provider.verified if provider.verified else 'not verified online'}",
             f"point clouds {provider.format} in {provider.crs}; grid {provider.grid_crs}; ground classes "
             f"{list(rule.ground)}, vegetation {list(rule.vegetation)}, excluded {list(rule.exclude)}"]
    for survey in provider.surveys:
        offline = "listed offline" if readable_offline(survey) else "listed by a request (sfe data providers fetch)"
        lines.append(f"survey {survey.id} {survey.years_text()}: {survey.kind} index, {offline}")
    lines.append(f"licence {licence_text(provider.licence.get('name'))}; attribution {provider.attribution}")
    for line in lines:
        typer.echo(line)
    write_json_items(json_out, command="data providers show", items=[item], summary=lines[:6])


@providers_app.command("add-local")
def add_local_command(
    name: str = typer.Argument(..., help="3-40 lower-case letters, digits or '-', a letter or digit at both ends; "
                                         "the provider id is local-NAME"),
    folder: Path = typer.Option(..., "--folder", help="folder of LAS, LAZ or COPC files, read in place"),
    recursive: bool = typer.Option(False, "--recursive", help="also the files of its subfolders"),
    crs: str | None = typer.Option(
        None, "--crs", help="projected CRS of the files, in metres, as EPSG:n [default: from the headers]"
    ),
    year: int | None = typer.Option(None, "--year", help="flight year [default: from the GPS time of the points]"),
    ground: str = typer.Option("2", "--ground", help="ground classes, separated by commas"),
    exclude: str = typer.Option("7,18", "--exclude", help="classes to leave out (noise, overlap), separated by commas"),
    force: bool = typer.Option(False, "--force", help="replace the local entry of this name, e.g. after the folder "
                                                      "changed"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Register a folder of your own point clouds as the provider local-NAME of the workspace.

    The header of every file gives its footprint, written to
    `<workspace>/providers/local-NAME_index.gpkg`, and the entry
    `local-NAME.yaml`. Local entries serve their footprints before any other
    provider. The files are never changed, moved or deleted.
    """
    from ..base.jobs import current
    from ..catalog.local import add_local

    workspace = settings_workspace(required=True)
    assert workspace is not None  # required above
    current().progress("add-local", 0, 1, f"reading the headers in {folder}")
    added = add_local(name, folder, workspace, recursive=recursive, crs=crs, year=year,
                      ground=_class_numbers(ground, "--ground"), exclude=_class_numbers(exclude, "--exclude"),
                      force=force, log=typer.echo)
    current().progress("add-local", 1, 1, "written")
    first, last = added.years
    summary = [f"{added.provider.id}: {added.files} files, {added.points:,} points, {added.km2:,.2f} km2 of "
               f"footprints, {added.crs}",
               f"years {first if first == last else f'{first}-{last}'} "
               f"({'given' if year is not None else 'from GPS time'})",
               f"wrote {added.entry} and {added.index}"]
    for line in summary:
        typer.echo(line)
    for line in added.warnings:
        typer.echo(f"warning: {line}")
    write_json_out(json_out, command="data providers add-local", outputs={"entry": added.entry, "index": added.index},
                   summary=summary, warnings=added.warnings)


@providers_app.command("fetch")
def fetch_command(
    provider_id: str = typer.Argument(..., metavar="ID", help="provider id (sfe data providers list)"),
    bbox: str = typer.Option(..., "--bbox", help="min_lon,min_lat,max_lon,max_lat in EPSG:4326"),
    survey: str = typer.Option("latest", "--survey", help="survey id of the provider, or latest"),
    max_download_gb: float = typer.Option(
        20.0, "--max-download-gb", min=0.0, help="the most to download, GB; above it the fetch is refused (exit 4)"
    ),
    allow_above_budget: bool = typer.Option(
        False, "--allow-above-budget", help="download even when the total is above --max-download-gb"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="list the tiles and their size; nothing is downloaded"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Fetch the point-cloud tiles of a provider that meet a box into the workspace, verified and resumable.

    The tiles come from the provider's index (read online when it needs a
    request, and kept for 30 days in `<workspace>/cache/index`) and go to
    `<workspace>/lidar/<provider>/<survey>`, where every landscape finds
    them. A rerun skips the files already there and resumes a transfer that
    stopped. A provider with accounts logs in once (0.2 Manage Accounts). The disk
    above the reserve of `sfe config set` and `--max-download-gb` are checked
    before the first byte (exit 4); tiles that fail are named (exit 3).
    Local entries are read in place: nothing is fetched.
    """
    from ..base.accounts import Accounts
    from ..base.errors import DataError, ResourceError
    from ..base.jobs import current
    from ..base.settings import load_run_settings
    from ..catalog.account_check import session_for
    from ..catalog.budget import GB, Budget, check_download_cap
    from ..catalog.fetch import Fetcher, store_folder
    from ..catalog.indexes import find_tiles, index_cache
    from ..catalog.providers import find_provider, load_providers
    from .common import parse_bbox

    workspace = settings_workspace(required=True)
    assert workspace is not None  # required above
    box = parse_bbox(bbox)
    provider = find_provider(load_providers(workspace), provider_id)
    chosen = provider.survey(survey)
    job = current()
    job.progress("fetch", 0, 1, f"listing the tiles of {provider.id} {chosen.id}")
    accounts = Accounts(workspace=workspace)
    session = None if provider.local else session_for(provider, accounts)
    tiles = find_tiles(provider, chosen, box, cache=index_cache(workspace), session=session, check=job.check)
    if not tiles:
        raise DataError(f"No tile of {provider.id} survey {chosen.id} meets the box {bbox}")
    fetcher = Fetcher(provider, workspace, session=session, budget=Budget(load_run_settings().disk_reserve_gb),
                      relogin=lambda: session_for(provider, accounts, fresh=True), check=job.check, log=typer.echo)
    need = fetcher.need_bytes(tiles)
    folder = Path(tiles[0].source).parent if provider.local else store_folder(workspace, provider, chosen.id)
    lines = [f"{provider.id} {chosen.id}: {len(tiles)} tiles meet the box; {need / GB:.2f} GB to download",
             f"store: {folder}"]
    if dry_run:
        for tile in tiles:
            size = "?" if tile.bytes is None else f"{tile.bytes / 1e6:.1f} MB"
            typer.echo(f"{tile.name}  {size}  {tile.source}")
    else:
        check_download_cap(need, max_download_gb, allowed=allow_above_budget)
        report = fetcher.fetch(tiles, progress=lambda done, total, text: job.progress("tiles", done, total, text))
        counts = {status: sum(1 for r in report.results if r.status == status)
                  for status in ("ok", "kept", "local", "failed", "stopped")}
        lines.append(f"{counts['ok']} fetched, {counts['kept']} already in the store, {counts['local']} local, "
                     f"{counts['failed']} failed; {report.downloaded_bytes / GB:.2f} GB downloaded")
        if report.stopped == "disk":
            raise ResourceError(f"{report.detail} ({len(report.usable)} of {len(tiles)} tiles are in the store)")
        if report.failed:
            names = ", ".join(f"{r.tile.name} ({r.error})" for r in report.failed[:5])
            raise DataError(f"{len(report.failed)} of {len(tiles)} tiles failed: {names}; run again to retry them")
    for line in lines:
        typer.echo(line)
    write_json_out(json_out, command="data providers fetch", outputs={}, summary=lines)
