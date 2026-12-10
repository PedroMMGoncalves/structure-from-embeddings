"""The data commands of the products: the landscape registry and its lists, adding and building landscapes,
proposing landscapes in a study area and planning it (tools 1.1, 1.2 and 1.4)."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import typer

from ..base.errors import ConfigError, DataError
from ..data.landscapes import DEFAULT_REGISTRY, Landscape, choose, load_registry
from .common import (
    DATA_ROOT_OPTION,
    FORCE_OPTION,
    FOREST_FIELD_HELP,
    FOREST_TABLE_HELP,
    JSON_OUT_OPTION,
    PROJECT_ROOT_HELP,
    REGISTRY_OPTION,
    comma_list,
    default_data_root,
    parse_bbox,
    run_batch,
    settings_workspace,
    write_json_items,
    write_json_out,
)
from .groups import data_app
from .legacy import renamed_options

NAME_FIELD = "name"  # the field `data add --aoi` reads names from when none is given and the layer has it
LANDSCAPES_KEY = "landscapes"  # the names of the landscapes in the JSON result of `data add --aoi`


def result_names(path: Path | None) -> list[str]:
    """The landscape names of the JSON result of `data add --aoi` (its list landscapes), or of a list result (items)."""
    if path is None:
        return []
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"--names-from {path} is not a readable JSON result: {exc}") from exc
    names = loaded.get(LANDSCAPES_KEY) if isinstance(loaded, dict) else None
    if names is None and isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
        names = [item.get("name") for item in loaded["items"] if isinstance(item, dict)]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ConfigError(f"--names-from {path} names no landscapes (a list `{LANDSCAPES_KEY}`)")
    return list(names)


@data_app.command("landscapes")
def list_landscapes(
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """List the registered landscapes and whether their table is built."""
    data_root = default_data_root(data_root)
    entries = load_registry(registry)
    items = []
    built_count = 0
    for landscape in entries.values():
        is_built = landscape.table_path(data_root).is_file()
        built_count += is_built
        built = "built" if is_built else "not built"
        box = ", ".join(f"{v:.3f}" for v in landscape.bbox)
        typer.echo(f"{landscape.name:12s} {landscape.year}  [{box}]  {built:9s}  {landscape.label}")
        items.append({"name": landscape.name, "year": landscape.year, "bbox": list(landscape.bbox),
                      "built": is_built, "label": landscape.label, "test_only": landscape.test_only})
    write_json_items(json_out, command="data landscapes", items=items,
                     summary=[f"{len(items)} landscapes, {built_count} built"])


@data_app.command("years")
def list_years(json_out: Path | None = JSON_OUT_OPTION) -> None:
    """List the embedding years: the years a map can be made for and a landscape can be paired with."""
    from ..base.constants import EMBEDDING_YEARS

    years = list(EMBEDDING_YEARS)
    for year in years:
        typer.echo(str(year))
    write_json_items(json_out, command="data years", items=years,
                     summary=[f"{len(years)} embedding years, {years[0]}-{years[-1]}"])


@data_app.command("add")
def add_landscape_command(
    name: str | None = typer.Argument(
        None, help="short name: lower-case letters, digits or '_'; with --aoi, the name of the whole layer"
    ),
    year: int | None = typer.Option(
        None, "--year", help="LiDAR flight year; with --aoi, optional: the provider's index or survey gives it, "
                             "and the build takes it from the points"
    ),
    bbox: str = typer.Option(
        "", "--bbox", help="min_lon,min_lat,max_lon,max_lat in WGS84; optional with --laz-dir"
    ),
    label: str = typer.Option("", "--label", help="display name"),
    laz_dir: Path | None = typer.Option(
        None, "--laz-dir", help="folder of LAS/LAZ files you downloaded (any survey)"
    ),
    crs: str = typer.Option(
        "", "--crs", help="projected CRS of those files, in metres, as EPSG:n; read from them if absent"
    ),
    test_only: bool = typer.Option(
        False, "--test-only", help="never train on this landscape; only test on it"
    ),
    min_returns: int = typer.Option(
        0, "--min-returns", help="returns a cell needs to be scored; 0 keeps the default of 2000"
    ),
    registry: Path = typer.Option(DEFAULT_REGISTRY, "--registry", help="registry file to append to"),
    aoi: Path | None = typer.Option(
        None, "--aoi", help="polygon layer: one landscape per feature (--name-field), or the whole layer as NAME, "
                            "gridded from the point clouds of the provider registry"
    ),
    aoi_layer: str | None = typer.Option(None, "--aoi-layer", help="layer of --aoi [default: the first]"),
    name_field: str | None = typer.Option(
        None, "--name-field", help="with --aoi: the field of the landscape names [default: name, when the layer has it]"
    ),
    provider: str = typer.Option("auto", "--provider", help="with --aoi: a provider id, or auto: every provider"),
    survey: str = typer.Option("latest", "--survey", help="with --aoi: a survey id of the provider, or latest"),
    data_root: Path | None = DATA_ROOT_OPTION,
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Register a new landscape, or the landscapes of a polygon layer (--aoi).

    Without --laz-dir it is a landscape covered by the Portuguese national
    LiDAR, downloaded by `sfe data build`. With --laz-dir it uses the point
    clouds in that folder; the box and the CRS are read from the files when
    not given. With --aoi each feature is a landscape, split where it crosses
    providers or surveys (`<name>_<provider>`), with its polygon, provider
    and survey; `sfe data build` grids it from the provider's point clouds.
    A box is refused when its grid overlaps or touches that of a registered
    landscape: the built grid of one that --data-root holds (a Portuguese
    landscape is built on whole tiles, past its box), else the grid of its box.
    """
    from ..data.landscapes import add_landscape, point_cloud_box

    if aoi is not None:
        if bbox or laz_dir is not None or crs:
            raise ConfigError("--aoi takes the polygons of a layer: leave out --bbox, --laz-dir and --crs")
        add_from_aoi(aoi=aoi, aoi_layer=aoi_layer, name=name, name_field=name_field, provider=provider,
                     survey=survey, year=year, label=label, registry=registry, test_only=test_only,
                     min_returns=min_returns, json_out=json_out)
        return
    if name is None or year is None:
        raise ConfigError("give the landscape NAME and --year (or --aoi with a polygon layer)")
    box: tuple[float, float, float, float] | None = parse_bbox(bbox) if bbox else None
    source = "dgt"
    if laz_dir is not None:
        source = "local"
        box, crs = point_cloud_box(laz_dir, crs, box, typer.echo)
    if box is None:
        raise ConfigError("give --bbox, or --laz-dir to take the box from the files")
    landscape = add_landscape(
        registry,
        name,
        box,
        year,
        label or None,
        source=source,
        laz_dir=laz_dir,
        crs=crs or None,
        test_only=test_only,
        min_returns=min_returns or None,
        data_root=default_data_root(data_root),
    )
    role = "test-only " if landscape.test_only else ""
    typer.echo(
        f"registered {role}{landscape.name} ({landscape.label}, {landscape.year}) in {registry}"
    )
    write_json_out(json_out, command="data add", outputs={"registry": registry},
                   summary=[f"registered {landscape.name} in {registry}"])


@data_app.command("build", cls=renamed_options("data build"))
def build(
    names: list[str] = typer.Argument(None, help="landscape names; all when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    force: bool = FORCE_OPTION,
    project_root: Path | None = typer.Option(None, "--project-root", help=PROJECT_ROOT_HELP),
    names_from: Path | None = typer.Option(
        None, "--names-from", help="also the landscapes named in this JSON result of `sfe data add --aoi`"
    ),
    max_download_gb: float = typer.Option(
        20.0, "--max-download-gb", min=0.0,
        help="provider landscapes: the most to download, GB; above it the build is refused (exit 4)",
    ),
    allow_above_budget: bool = typer.Option(
        False, "--allow-above-budget", help="download even when the total is above --max-download-gb"
    ),
    keep_point_clouds: bool | None = typer.Option(
        None, "--keep-point-clouds/--no-keep-point-clouds",
        help="keep the downloaded point clouds (the 2 m terrain and surface and the 10 m counts are kept by "
             "every build) [default: for provider landscapes the setting of `sfe config set`, for the others no]",
    ),
    from_providers: bool = typer.Option(
        False, "--from-providers",
        help="grid every landscape from the point clouds of the provider registry by the one rule of "
             "lidar/blocks.py (mean ground return, highest first return) on the grid of its box, also the DGT "
             "landscapes, which otherwise keep the grid of the published DGT terrain tiles",
    ),
    cell_sizes: str = typer.Option(
        "40,20,10", "--cell-sizes",
        help="the cell sizes of the tables, of 10, 20 and 40 m: the 40 m table is built in every case, and the "
             "20 and 10 m tables named are made in the same run from the products the 40 m build keeps, without "
             "the point clouds, in <data-root>/cells_20m and cells_10m [default: all three; 40 for the 40 m "
             "table alone]",
    ),
    laz_root: Path | None = typer.Option(
        None, "--laz-root",
        help="DGT landscapes: read the point clouds from <laz-root>/<name> (the files that overlap the "
             "landscape's grid) instead of downloading them; they are never deleted",
    ),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Download LiDAR and embeddings and build the analysis table of each landscape.

    A landscape that fails is reported and the others still run; the command
    then exits with an error naming the failures. Landscapes added with
    `sfe data add --aoi` (and every landscape with --from-providers) are
    gridded from the point clouds of their provider: the tiles are listed,
    fetched into `<workspace>/lidar`, verified, gridded in 1 km blocks that a
    rerun resumes, and released unless kept; `<data-root>/landscapes.gpkg`
    gives their status. Without --force a built landscape is kept only when it
    was built by the rules of the package; one built under an earlier rule (or
    with no record of its rules) is built again, downloading its point clouds
    again where they were released, and the log says why. The table it
    replaces (also with --force) is kept beside it as table_40m_legacy.csv
    (then _legacy_2, ...), with its rule record; the rasters are not kept
    (the build writes those of the new rule in their place). Its side tables are set aside the same way (moved to
    their legacy names) so that their commands build them again: those of
    the terrain at once, those of the cells' values only (baselines, extra
    features, yearly embeddings) on another grid or when they miss a cell of
    the new table; the log names them.
    A table is vouched for only by the record of the build that wrote it:
    without --from-providers a table built from the provider registry is
    skipped, and the log says so (use --from-providers, or --force to build
    it from the landscape's own source, which keeps it as above); a table
    with the records of both builds is built again. Every build keeps what
    can be extracted from the point clouds (DATA.md, kept products); a table
    missing, or built again, is made from them when they follow the rules,
    with no point cloud, download or login, and --force reads the point
    clouds again (they must be there, or downloaded again); by
    default (--cell-sizes 40,20,10) the tables of 20 and 10 m cells are then
    made from them in the same run, in the data roots <data-root>/cells_20m
    and cells_10m, and a landscape without kept products is skipped there.
    """
    from ..data.build import BOTH_RECORDS, build_landscape, earlier_rule, rules_record
    from ..data.point_targets import read_build
    from ..data.tables import (
        CELL_SIZES_M,
        DEFAULT_CELL_M,
        keep_earlier_table,
        refuse_other_cell_size,
        set_aside_side_tables,
    )
    from ..lidar.blocks import GRID_RULE

    data_root = default_data_root(data_root)
    try:
        sizes = sorted({float(text) for text in comma_list(cell_sizes)}, reverse=True)
    except ValueError as exc:
        raise typer.BadParameter(f"the cell sizes are 10, 20 or 40 (m), not {cell_sizes}",
                                 param_hint="--cell-sizes") from exc
    if not sizes or any(size not in CELL_SIZES_M for size in sizes):
        raise typer.BadParameter(f"the cell sizes are 10, 20 or 40 (m), not {cell_sizes}", param_hint="--cell-sizes")
    refuse_other_cell_size(data_root, "data build keeps its products in the data root of the 40 m tables")
    wanted = [*(names or []), *result_names(names_from)]
    chosen = choose(load_registry(registry, data_root=data_root), wanted or None)
    through = [ls for ls in chosen if ls.source == "provider" or from_providers]
    old = [ls for ls in chosen if not (ls.source == "provider" or from_providers)]

    def skip(landscape: Landscape) -> str | None:
        table = landscape.table_path(data_root)
        if not table.is_file():
            return None
        built = read_build(landscape.directory(data_root))
        plain = rules_record(landscape, data_root)
        if built is not None and built.get("status") == "built" and plain is not None:
            replaced(landscape, {"build.json": built, "rules.json": plain}, BOTH_RECORDS,
                     f"built under an earlier rule ({BOTH_RECORDS}): building it again", same_grid=False)
            return None
        if built is not None and built.get("status") == "built":  # its build.json vouches for it, not rules.json
            if not force:
                rule = built.get("grid_rule")
                earlier = "" if rule == GRID_RULE else f" under an earlier grid rule ({rule!r}, now {GRID_RULE!r})"
                return (f"{landscape.name}: table built from the provider registry{earlier}, skipped (use "
                        "--from-providers, or --force to build it from its own source)")
            replaced(landscape, built, "a table built from the provider registry, replaced with --force",
                     "built from the provider registry: replaced with --force", same_grid=False)
            return None
        why = earlier_rule(landscape, data_root)
        if why is None:  # the rules of the package: kept, or built again the same with --force
            return None if force else f"{landscape.name}: table exists, skipped (use --force to rebuild)"
        replaced(landscape, plain, why, f"built under an earlier rule ({why}): building it again", same_grid=True)
        return None

    def replaced(landscape: Landscape, record: dict[str, Any] | None, why: str, said: str, *, same_grid: bool) -> None:
        """Keep the table about to be built again, set aside its side tables, and say where they went."""
        kept = keep_earlier_table(landscape.table_path(data_root), record, why)
        typer.echo(f"{landscape.name}: {said}; the earlier table is kept as {kept}")
        aside = set_aside_side_tables(landscape.directory(data_root), record, why, same_grid=same_grid)
        if aside:
            typer.echo(f"{landscape.name}: side tables of the earlier table set aside: "
                       f"{', '.join(str(path) for path in aside)}")

    # one bad landscape (missing data, a server error after retries) must
    # not stop a batch of hundreds; the error is reported, after the tables
    # of the other cell sizes of the landscapes that did build
    failed: set[str] = set()

    def build(landscape: Landscape) -> Path:
        try:
            return build_landscape(landscape, data_root, project_root=project_root,
                                   keep_laz=bool(keep_point_clouds), laz_root=laz_root, force=force, log=typer.echo)
        except Exception:
            failed.add(landscape.name)
            raise

    earlier: DataError | None = None
    try:
        if old or not through:
            run_batch(old, build, command="data build", skip=skip)
    except DataError as exc:
        earlier = exc
    if through:
        try:
            build_provider_landscapes(
                through, registry=registry, data_root=data_root, max_download_gb=max_download_gb,
                allow_above_budget=allow_above_budget, keep=keep_point_clouds, force=force, json_out=json_out,
                earlier=earlier, failed=failed,
            )
        except DataError as exc:
            earlier = exc
    elif earlier is None:
        write_json_out(json_out, command="data build", outputs={},
                       summary=[f"{len(old)} landscape(s) built or kept in {data_root}"])
    from ..data import cell_tables

    for size in (s for s in sizes if s != DEFAULT_CELL_M):
        def make(landscape: Landscape, size: float = size) -> Path:
            return cell_tables.build_cell_table(landscape, data_root, size, log=typer.echo)

        def kept(landscape: Landscape, size: float = size) -> str | None:
            return cell_tables.cell_table_skip(landscape, data_root, size, force=force, log=typer.echo)

        try:
            run_batch([ls for ls in chosen if ls.name not in failed], make, command="data build", skip=kept)
        except DataError as exc:
            earlier = exc if earlier is None else DataError(f"{earlier}; {exc}")
    if earlier is not None:
        raise earlier


def add_from_aoi(*, aoi: Path, aoi_layer: str | None, name: str | None, name_field: str | None, provider: str,
                 survey: str, year: int | None, label: str, registry: Path, test_only: bool, min_returns: int,
                 json_out: Path | None) -> None:
    """``data add --aoi``: register the landscapes of a polygon layer, split across providers."""
    from ..base.jobs import current
    from ..catalog.providers import load_providers
    from ..data.user_landscapes import add_from_layer
    from ..geo.area import read_features

    job = current()
    job.progress("add", 0, 2, f"reading {aoi}")
    if name is None and name_field is None:
        layer, _crs, _features = read_features(aoi, aoi_layer)
        import pyogrio

        fields = [str(f) for f in pyogrio.read_info(aoi, layer=layer)["fields"]]
        if NAME_FIELD not in fields:
            raise ConfigError(f"give a landscape NAME for the whole layer, or --name-field (the fields of {layer}: "
                              f"{', '.join(fields) or 'none'})")
        name_field = NAME_FIELD
    providers = load_providers(settings_workspace(required=False))
    done = add_from_layer(aoi, registry, providers, layer=aoi_layer, name=name, name_field=name_field,
                          provider_id=provider, survey=survey, year=year, label=label or None, test_only=test_only,
                          min_returns=min_returns or None)
    job.progress("add", 2, 2, "registered")
    by_provider: dict[str, int] = {}
    for landscape in (*done.added, *done.kept):
        key = f"{landscape.provider} {landscape.survey}"
        by_provider[key] = by_provider.get(key, 0) + 1
    summary = [f"{len(done.added)} landscape(s) added to {registry}, {len(done.kept)} registered already",
               "by survey: " + ", ".join(f"{key} {count}" for key, count in by_provider.items()),
               "names: " + ", ".join(done.names[:12]) + (" ..." if len(done.names) > 12 else "")]
    for line in summary:
        typer.echo(line)
    for line in done.warnings:
        typer.echo(f"warning: {line}")
        job.warning(line)
    write_json_out(json_out, command="data add", outputs={"registry": registry}, summary=summary,
                   warnings=done.warnings, extra={LANDSCAPES_KEY: done.names})


def _registry_files(registry: Sequence[Path], names: Sequence[str]) -> dict[str, Path]:
    """The registry file of each named landscape."""
    from ..data.landscapes import load_registry

    found: dict[str, Path] = {}
    for path in registry:
        for name in load_registry(path):
            if name in names:
                found[name] = Path(path)
    return found


def build_provider_landscapes(chosen: Sequence[Landscape], *, registry: Sequence[Path], data_root: Path,
                              max_download_gb: float, allow_above_budget: bool, keep: bool | None, force: bool,
                              json_out: Path | None, earlier: Exception | None = None,
                              failed: set[str] | None = None) -> None:
    """``data build`` of landscapes gridded from the provider registry (``data.provider_build``); the names
    of those that failed are added to ``failed``."""
    from ..base.accounts import Accounts
    from ..base.jobs import current
    from ..base.settings import load_run_settings
    from ..catalog.budget import GB
    from ..catalog.providers import load_providers
    from ..data.landscapes import load_registry, set_registered_year
    from ..data.provider_build import Batch, write_status

    settings = load_run_settings()
    workspace = settings_workspace(required=True)
    assert workspace is not None  # required above
    job = current()
    keeping = settings.keep_point_clouds if keep is None else keep
    batch = Batch(data_root, workspace, load_providers(workspace), accounts=Accounts(workspace=workspace),
                  max_download_gb=max_download_gb, allow_above_budget=allow_above_budget, keep=keeping, force=force,
                  reserve_gb=settings.disk_reserve_gb, check=job.check,
                  progress=lambda phase, done, total, text: job.progress(phase, done, total, text), log=typer.echo)
    every = [ls for path in registry for ls in load_registry(path).values() if ls.source == "provider"]
    try:
        report = batch.run(chosen)
    except BaseException:
        with contextlib.suppress(Exception):  # the status of what is there; never hiding the error itself
            if every:
                write_status(data_root, every)
        raise
    status = write_status(data_root, every, report) if every else None
    files = _registry_files(registry, [item.landscape.name for item in report.planned])
    for item in report.named("built"):
        year = (item.record or {}).get("year")
        path = files.get(item.landscape.name)
        if year is not None and path is not None and int(year) != item.landscape.year and \
                item.landscape.year_from != "given":
            set_registered_year(path, item.landscape.name, int(year))
            typer.echo(f"{item.landscape.name}: year {year} from the points written to {path}")
    for warning in report.warnings:
        typer.echo(f"warning: {warning}")
        job.warning(warning)
    built, kept = report.named("built"), report.named("kept")
    skipped, failed_items = report.named("skipped"), report.named("failed")
    summary = [f"{len(built)} of {len(report.planned)} landscape(s) built, {len(kept)} built earlier, "
               f"{len(skipped)} skipped, {len(failed_items)} failed",
               f"{report.downloaded / GB:.2f} GB downloaded; point clouds {'kept' if keeping else 'released'}"]
    summary += [f"{item.landscape.name}: {item.detail}" for item in failed_items[:3]]
    for line in summary:
        typer.echo(line)
    if failed_items or earlier is not None:
        names = [item.landscape.name for item in failed_items]
        if failed is not None:
            failed.update(names)
        detail = "; ".join(f"{item.landscape.name}: {item.detail}" for item in failed_items[:5])
        text = (f"data build failed for: {', '.join(names)}" + (f" ({detail})" if detail else "")
                + "; a rerun resumes from the tiles fetched and the landscapes built")
        if earlier is not None:
            text = f"{earlier}; {text}" if names else str(earlier)
        raise DataError(text)
    outputs = {"status": status} if status is not None else {}
    write_json_out(json_out, command="data build", outputs=outputs, summary=summary, warnings=report.warnings,
                   extra={LANDSCAPES_KEY: [item.landscape.name for item in report.planned]})


@data_app.command("propose")
def propose_command(
    aoi: Path = typer.Option(..., "--aoi", help="polygon layer of the study area"),
    aoi_layer: str | None = typer.Option(None, "--aoi-layer", help="layer of --aoi [default: the first]"),
    n: int = typer.Option(
        12, "--n", help="number of landscapes, 1 to 100; tool 1.2 asks for 3 or more, the landscapes the "
                        "unseen-landscape test of a model needs"
    ),
    size_km: float = typer.Option(2.0, "--size-km", help="side of the squares in km, 0.4 to 5, a multiple of 0.04"),
    seed: int = typer.Option(2027, "--seed", min=0, help="seed of the random draw"),
    prefix: str | None = typer.Option(None, "--prefix", help="first part of the landscape names, written in "
                                                             "lower case with '_' [default: the layer name of --aoi]"),
    forest: Path | None = typer.Option(None, "--forest", help="forest polygon layer, with --forest-field and "
                                                              "--forest-table"),
    forest_layer: str | None = typer.Option(None, "--forest-layer", help="layer of --forest [default: the first]"),
    forest_field: str | None = typer.Option(None, "--forest-field", help=FOREST_FIELD_HELP),
    forest_table: Path | None = typer.Option(None, "--forest-table", help=FOREST_TABLE_HELP),
    min_forest: float = typer.Option(0.5, "--min-forest", help="least share of a square's cells in a forest type"),
    registry: Path | None = typer.Option(
        None, "--registry", help="landscape registry whose landscapes the squares keep 1 km away from (tool 1.2: "
                                 "the workspace's)"),
    data_root: Path | None = typer.Option(
        None, "--data-root", help="folder of the built landscapes of --registry, whose built grids are then used"),
    output: Path = typer.Option(..., "--output", help="GeoPackage to write (layer landscapes)"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Propose LiDAR landscapes inside a study area: squares on the 40 m lattice, each inside one survey.

    The squares are drawn at random with the seed, wholly inside the area and
    inside the part of one provider's survey (where its tiles are, when its
    index is on disk), at least 1 km apart, and with at least --min-forest of
    their cells in a forest type when a forest layer is given, and 1 km away
    from the landscapes of --registry, if given. The output is a
    polygon layer to edit and then build with `sfe data add --aoi` and `sfe
    data build`. Nothing is downloaded and no request is made.
    """
    from ..base.jobs import current
    from ..catalog.providers import load_providers
    from ..data.propose import proposal_summary, propose, read_forest, write_proposal
    from ..geo.area import read_area
    from ..methods.hazard import GROUPS

    given = [value is not None for value in (forest, forest_field, forest_table)]
    if any(given) and not all(given):
        raise ConfigError("--forest, --forest-field and --forest-table go together: give all three, or none")
    if forest_layer is not None and forest is None:
        raise ConfigError("--forest-layer goes with --forest")
    job = current()
    job.progress("propose", 0, 3, "reading the study area")
    area = read_area(aoi, aoi_layer)
    woods = None
    if forest is not None and forest_field is not None and forest_table is not None:
        woods = read_forest(forest, forest_layer, forest_field, forest_table, set(GROUPS), min_forest)
    avoid = list(load_registry(registry, warn=False).values()) if registry is not None and registry.is_file() else []
    job.progress("propose", 1, 3, "drawing the squares")
    proposal = propose(area, load_providers(settings_workspace(required=False)), n=n, size_km=size_km, seed=seed,
                       forest=woods, prefix=prefix, avoid=avoid, data_root=data_root)
    job.progress("propose", 2, 3, "writing the landscapes")
    written = write_proposal(proposal, output)
    job.progress("propose", 3, 3, "written")
    summary = [*proposal_summary(proposal, n, size_km), f"wrote {written}"]
    for line in summary:
        typer.echo(line)
    for line in proposal.warnings:
        typer.echo(f"warning: {line}")
        job.warning(line)
    write_json_out(json_out, command="data propose", outputs={"landscapes": written}, summary=summary,
                   warnings=proposal.warnings)


@data_app.command("plan")
def plan_command(
    aoi: Path = typer.Option(..., "--aoi", help="polygon layer of the study area (GeoPackage, shapefile, file "
                                                "geodatabase)"),
    aoi_layer: str | None = typer.Option(None, "--aoi-layer", help="layer of --aoi [default: the first]"),
    years: str = typer.Option("", "--years", help="years to map, separated by commas [default: the latest "
                                                  "embedding year]"),
    crs: str = typer.Option(
        "auto", "--crs", help="grid CRS, projected in metres, or auto: the grid CRS of the provider with the largest "
                              "share, else the UTM zone of the centre"
    ),
    output: Path = typer.Option(..., "--output", help="GeoPackage to write, with the layers parts, tiles and "
                                                      "uncovered"),
    json_out: Path | None = JSON_OUT_OPTION,
) -> None:
    """Plan a study area: which providers serve it, with what share and years, what LiDAR it would download.

    Nothing is downloaded and no request is made: tiles are listed where the
    index is on disk (local folders, the shipped tile lists), and sizes come
    from the index or from the entry's nominal bytes per km2.
    """
    from ..base.jobs import current
    from ..catalog.providers import load_providers
    from ..data.plan import make_plan, plan_summary, write_plan
    from ..geo.area import read_area

    try:
        wanted = [int(part) for part in comma_list(years)]
    except ValueError as exc:
        raise ConfigError(f"--years must be years separated by commas, not {years!r}") from exc
    job = current()
    job.progress("plan", 0, 3, "reading the study area")
    area = read_area(aoi, aoi_layer)
    providers = load_providers(settings_workspace(required=False))
    job.progress("plan", 1, 3, "looking up the providers and their tiles")
    plan = make_plan(area, providers, wanted, crs=crs)
    job.progress("plan", 2, 3, "writing the plan")
    written = write_plan(plan, output)
    job.progress("plan", 3, 3, "written")
    summary = [*plan_summary(plan), f"wrote {written}"]
    for line in summary:
        typer.echo(line)
    for line in plan.warnings:
        typer.echo(f"warning: {line}")
    write_json_out(json_out, command="data plan", outputs={"plan": written}, summary=summary, warnings=plan.warnings)
