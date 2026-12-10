"""``sfe evaluate hazard-heads``: the battery of hazard heads for groups 3 and 4 (research).

    sfe evaluate hazard-heads prepare | build-baselines | yearly-embeddings | fit | report | compare | confirm
                              | transfer | intervals

Every command works in one folder (``--work``, default
``<paths.outputs>/hazard_heads``) and reads the variants file
(``--variants``, default the one shipped with the package). Only
``prepare`` reads landscapes: from the roots of ``[hazard_heads]`` in
``settings.toml`` or of its options (docs/HAZARD.md, "Hazard heads").
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from ..base.errors import ConfigError
from .common import comma_list, default_output
from .groups import hazard_heads_app

if TYPE_CHECKING:
    import pandas as pd

CORE_STEPS = ("panel", "pool", "base", "full", "traj", "traj-full", "fine")
STEPS = (*CORE_STEPS, "trajpast", "trajpast-full", "transfer", "trajpast-transfer", "nav", "baselines",
         "baselines-full", "seq", "seq-full", "targeted-reference", "targeted-burned", "targeted", "targeted-traj",
         "targeted-trajpast", "targeted-seq", "bt", "ct", "targeted-shares")
# the file whose presence marks a step done (in the work folder or a base folder); targeted-reference and
# targeted-burned always run (each skips the landscapes that have their table)
STEP_OUTPUT = {"panel": "meta.parquet", "pool": "reserve_meta.parquet", "base": "b_meta.parquet",
               "full": "c_meta.parquet", "traj": "b_traj.npy", "traj-full": "c_traj.npy", "fine": "f_meta.parquet",
               "trajpast": "b_trajpast.npy", "trajpast-full": "c_trajpast.npy", "transfer": "t_meta.parquet",
               "trajpast-transfer": "t_trajpast.npy", "nav": "bn_meta.parquet", "baselines": "b_baselines.npy",
               "baselines-full": "c_baselines.npy", "seq": "b_seq.npy", "seq-full": "c_seq.npy",
               "targeted": "tg_meta.parquet", "targeted-traj": "tg_traj.npy", "targeted-trajpast": "tg_trajpast.npy",
               "targeted-seq": "tg_seq.npy", "bt": "bt_meta.parquet", "ct": "ct_meta.parquet",
               "targeted-shares": "targeted_shares.csv"}
YEARLY_STEPS = {"traj", "traj-full", "trajpast", "trajpast-full", "transfer", "trajpast-transfer", "seq", "seq-full",
                "targeted-traj", "targeted-trajpast", "targeted-seq"}
DATA_ROOT_OPTION = typer.Option(
    [], "--data-root", help="folder of built landscapes; repeat for several, searched in order",
    show_default="[hazard_heads] data_roots, else paths.data")
REFERENCE_ROOT_OPTION = typer.Option(
    None, "--reference-root", help="folder of <name>/reference_40m.parquet, burned_40m.csv and baselines_40m.csv",
    show_default="[hazard_heads] reference_root, else the first data root")
YEARLY_ROOT_OPTION = typer.Option(
    [], "--yearly-root", help="folder of <name>/embeddings_10m_<year>.npz; repeat for several, searched in order",
    show_default="[hazard_heads] yearly_root")
WORK_OPTION = typer.Option(None, "--work", help="the folder of the base, the predictions and the tables",
                           show_default="paths.outputs/hazard_heads")
VARIANTS_OPTION = typer.Option(None, "--variants", help="variants file (YAML)",
                               show_default="the variants.yaml of the package")
TABLE_WARNING = ("hazard groups of LiDAR-derived structure; all targets are LiDAR-derived, no field validation; "
                 "many heads compared on the same panel folds: the best row is optimistic by selection")


def _work(work: Path | None) -> Path:
    return default_output(work, "hazard_heads")


def _write_csv(table: pd.DataFrame, path: Path) -> Path:
    from ..base.files import atomic_path

    with atomic_path(path) as part:
        table.to_csv(part)
    return path


def _echo_table(table: pd.DataFrame) -> None:
    typer.echo(table.to_string(float_format="{:.3f}".format))


@hazard_heads_app.command("prepare")
def prepare_command(
    work: Path | None = WORK_OPTION,
    steps: str = typer.Option(",".join(CORE_STEPS), "--steps",
                              help=f"comma list of: {', '.join(STEPS)}; run in this order"),
    data_root: list[Path] = DATA_ROOT_OPTION,
    reference_root: Path | None = REFERENCE_ROOT_OPTION,
    yearly_root: list[Path] = YEARLY_ROOT_OPTION,
    variants: Path | None = VARIANTS_OPTION,
    store_folder: Path | None = typer.Option(
        None, "--store-folder", help="where the large files of the steps traj*, trajpast*, seq*, targeted*, bt and ct go",
        show_default="the work folder"),
    workers: int = typer.Option(3, "--workers", min=1, help="threads decoding the yearly files (step seq)"),
    disk_floor: float = typer.Option(50.0, "--disk-floor", min=0.0,
                                     help="free space in GiB the steps seq* leave on the disk of the store folder"),
    cos: Path | None = typer.Option(None, "--cos", help="COS 2025 GeoPackage (step targeted-reference)",
                                    show_default="<reference root>/raw/cos/cos2025v1.gpkg"),
    burned_layers: Path | None = typer.Option(
        None, "--burned-layers", help="folder of the ICNF burned-area layers (step targeted-burned)",
        show_default="<reference root>/raw/icnf_areas_ardidas"),
    force: bool = typer.Option(False, "--force", help="redo a step whose output exists"),
) -> None:
    """Prepare the base: panel, reserve pool, bases b_ (150 reserve landscapes) and c_ (all), trajectories, 10 m.

    Further steps: transfer (the base t_ of the transfer regions and its
    trajectories), nav (the diagnostic base bn_: b_ and the Navarra cells of
    t_), baselines and baselines-full (Sentinel-2 and ETH height of b_ and
    c_, from the baselines tables of build-baselines); trajpast,
    trajpast-full and trajpast-transfer (the trajectory of the years up to
    the survey of b_, c_ and t_); seq and seq-full (the yearly sequences of
    b_ and c_ for the temporal head); targeted-reference, targeted-burned,
    targeted, targeted-traj, targeted-trajpast, targeted-seq, bt, ct and
    targeted-shares (the targeted landscapes of #104: their reference and
    burned tables, the base tg_, its trajectories and sequences, the bases
    bt_ = b_ + tg_ and ct_ = c_ + tg_, and their shares of closed and low
    cells against the random reserve). The retained head is the temporal
    head on ct_. A step whose output exists is skipped unless --force is
    given.
    """
    from ..data.burned import default_burned_layers
    from ..data.landcover import default_cos_path
    from ..experiments.hazard_heads.base import RESERVE
    from ..experiments.hazard_heads.baselines import join_baselines
    from ..experiments.hazard_heads.prepare import prepare_base, prepare_panel, prepare_pool
    from ..experiments.hazard_heads.prepare_extra import prepare_fine, prepare_traj
    from ..experiments.hazard_heads.roots import base_file, resolve_roots
    from ..experiments.hazard_heads.targeted import (
        concat_bases,
        prepare_targeted,
        prepare_targeted_burned,
        prepare_targeted_reference,
        targeted_shares,
    )
    from ..experiments.hazard_heads.temporal import prepare_seq
    from ..experiments.hazard_heads.transfer import prepare_nav, prepare_transfer
    from ..experiments.hazard_heads.variants import load_catalogue

    chosen = comma_list(steps)
    unknown = [s for s in chosen if s not in STEPS]
    if unknown or not chosen:
        raise ConfigError(f"--steps must be a comma list of {', '.join(STEPS)}, not {steps!r}")
    catalogue = load_catalogue(variants)
    roots = resolve_roots(data_root, reference_root, yearly_root)
    if YEARLY_STEPS & set(chosen):
        roots.require_yearly()
    folder = _work(work)
    folder.mkdir(parents=True, exist_ok=True)
    runs: dict[str, Callable[[], object]] = {
        "panel": lambda: prepare_panel(folder, roots, catalogue, typer.echo),
        "pool": lambda: prepare_pool(folder, roots, catalogue, typer.echo),
        "base": lambda: prepare_base(folder, roots, catalogue, RESERVE, "b_", typer.echo),
        "full": lambda: prepare_base(folder, roots, catalogue, 0, "c_", typer.echo),
        "traj": lambda: prepare_traj(folder, roots, "b_", typer.echo),
        "traj-full": lambda: prepare_traj(folder, roots, "c_", typer.echo),
        "fine": lambda: prepare_fine(folder, roots, catalogue, typer.echo),
        "transfer": lambda: prepare_transfer(folder, roots, catalogue, typer.echo),
        "nav": lambda: prepare_nav(folder, log=typer.echo),
        "baselines": lambda: join_baselines(folder, roots, catalogue, "b_", typer.echo),
        "baselines-full": lambda: join_baselines(folder, roots, catalogue, "c_", typer.echo),
        "trajpast": lambda: prepare_traj(folder, roots, "b_", typer.echo, past_only=True, store_folder=store_folder),
        "trajpast-full": lambda: prepare_traj(folder, roots, "c_", typer.echo, past_only=True,
                                              store_folder=store_folder),
        "trajpast-transfer": lambda: prepare_traj(folder, roots, "t_", typer.echo, past_only=True,
                                                  store_folder=store_folder),
        "seq": lambda: prepare_seq(folder, roots, "b_", store_folder, workers, disk_floor, log=typer.echo),
        "seq-full": lambda: prepare_seq(folder, roots, "c_", store_folder, workers, disk_floor, log=typer.echo),
        "targeted-reference": lambda: prepare_targeted_reference(roots, cos or default_cos_path(roots.reference),
                                                                 log=typer.echo),
        "targeted-burned": lambda: prepare_targeted_burned(
            roots, burned_layers or default_burned_layers(roots.reference), log=typer.echo),
        "targeted": lambda: prepare_targeted(folder, roots, store_folder=store_folder, log=typer.echo),
        "targeted-traj": lambda: prepare_traj(folder, roots, "tg_", typer.echo, store_folder=store_folder),
        "targeted-trajpast": lambda: prepare_traj(folder, roots, "tg_", typer.echo, past_only=True,
                                                  store_folder=store_folder),
        "targeted-seq": lambda: prepare_seq(folder, roots, "tg_", store_folder, workers, disk_floor, log=typer.echo),
        "bt": lambda: concat_bases(folder, store_folder=store_folder, log=typer.echo),
        "ct": lambda: concat_bases(folder, "c_", "tg_", "ct_", store_folder=store_folder, log=typer.echo),
        "targeted-shares": lambda: _write_csv(targeted_shares(folder, log=typer.echo), folder / "targeted_shares.csv"),
    }
    for step in [s for s in STEPS if s in chosen]:
        places = [base_file(folder, STEP_OUTPUT[step])] if step in STEP_OUTPUT else []
        if store_folder is not None and step in STEP_OUTPUT:
            places.append(store_folder / STEP_OUTPUT[step])
        done = any(place.exists() for place in places)
        if done and not force:
            typer.echo(f"{step}: {STEP_OUTPUT[step]} exists, skipped")
            continue
        runs[step]()
    typer.echo(f"prepared {folder}")


@hazard_heads_app.command("build-baselines")
def build_baselines_command(
    work: Path | None = WORK_OPTION,
    lane: int = typer.Option(0, "--lane", min=0, help="this process takes every --lanes-th landscape from --lane"),
    lanes: int = typer.Option(1, "--lanes", min=1, help="processes sharing the landscapes"),
    height_map_cache: Path | None = typer.Option(
        None, "--height-map-cache", help="folder of the ETH height-map tiles", show_default="<data root>/raw/eth_chm"),
    data_root: list[Path] = DATA_ROOT_OPTION,
    reference_root: Path | None = REFERENCE_ROOT_OPTION,
    variants: Path | None = VARIANTS_OPTION,
) -> None:
    """Build baselines_40m.csv (Sentinel-2, ETH 2020 height) of the reserve landscapes of the bases b_ and c_.

    The tables are written beside each landscape's main table, in the first
    data root that holds it (the work of `sfe data baselines`, over several
    roots); a table that exists is kept. Start several processes with
    --lane 0..n-1 --lanes n; STOP_BASELINES in the work folder stops them.
    A height-map tile the server answers with an empty file leaves the
    height columns of its cells missing; a landscape that fails is listed
    and the others go on. Then run prepare --steps baselines,baselines-full.
    """
    from ..experiments.hazard_heads.baselines import build_baseline_tables
    from ..experiments.hazard_heads.roots import resolve_roots
    from ..experiments.hazard_heads.variants import load_catalogue

    if lane >= lanes:
        raise ConfigError(f"--lane must be below --lanes ({lanes}), not {lane}")
    catalogue = load_catalogue(variants)
    roots = resolve_roots(data_root, reference_root)
    failed = build_baseline_tables(_work(work), roots, catalogue, lane=lane, lanes=lanes,
                                   height_map_cache=height_map_cache, log=typer.echo)
    typer.echo(f"lane {lane} of {lanes}: failed {len(failed)} ({' '.join(failed)})")


@hazard_heads_app.command("fit")
def fit_command(
    names: list[str] = typer.Argument(None, help="variants to fit; none: take every variant left, as a worker"),
    work: Path | None = WORK_OPTION,
    variants: Path | None = VARIANTS_OPTION,
) -> None:
    """Fit variants by name, or, without names, take every variant nobody has fitted or claimed.

    Every fit waits until the memory the variant needs (gb, default 14)
    plus 4 GiB is free, and none starts while the work folder holds
    STOP_BATTERY. A worker claims a variant (claims/<name>); several workers
    may share one work folder. Network variants need torch (the nn extra).
    """
    from ..experiments.hazard_heads.variants import load_catalogue
    from ..experiments.hazard_heads.work import fit_named, run_worker

    catalogue = load_catalogue(variants)
    folder = _work(work)
    if names:
        for name in names:
            catalogue.spec(name)  # every name is checked before the first fit
        for name in names:
            if fit_named(folder, name, catalogue, log=typer.echo) is None and catalogue.spec(name).get("kind") != "derived":
                return
        return
    done = run_worker(folder, catalogue, log=typer.echo)
    typer.echo(f"fitted: {', '.join(done) or 'none'}")


def _write_table(folder: Path, name: str, command: str, table: pd.DataFrame, read: list[Path],
                 config: dict[str, object]) -> None:
    from ..base.files import atomic_path
    from ..base.runs import open_run

    with open_run(folder / f"{name}.manifest.json", command=command, config=config,
                  warnings=[TABLE_WARNING]) as run:
        for path in read:
            run.add_input(path.stem, path)
        with atomic_path(run.path(f"{name}.csv")) as part:
            table.to_csv(part)
    _echo_table(table)
    typer.echo(f"wrote {folder / f'{name}.csv'}")


@hazard_heads_app.command("report")
def report_command(
    work: Path | None = WORK_OPTION,
    variants: Path | None = VARIANTS_OPTION,
) -> None:
    """Write battery.csv: the measures of the reference and of every variant fitted, on the panel test."""
    from ..experiments.hazard_heads.report import battery_table
    from ..experiments.hazard_heads.variants import load_catalogue

    catalogue = load_catalogue(variants)
    folder = _work(work)
    table, read = battery_table(folder, catalogue, typer.echo)
    _write_table(folder, "battery", "evaluate hazard-heads report", table, read, {"variants": str(catalogue.path)})


@hazard_heads_app.command("confirm")
def confirm_command(
    work: Path | None = WORK_OPTION,
    variants: Path | None = VARIANTS_OPTION,
    table_only: bool = typer.Option(False, "--table-only", help="write confirm.csv from the runs that exist; fit none"),
) -> None:
    """Fit the confirmation runs that are missing, then write confirm.csv (held-out reserve landscapes)."""
    from ..experiments.hazard_heads.report import confirm_table
    from ..experiments.hazard_heads.variants import load_catalogue
    from ..experiments.hazard_heads.work import run_confirm

    catalogue = load_catalogue(variants)
    folder = _work(work)
    if not table_only:
        run_confirm(folder, catalogue, log=typer.echo)
    table, read = confirm_table(folder, catalogue, typer.echo)
    _write_table(folder, "confirm", "evaluate hazard-heads confirm", table, read, {"variants": str(catalogue.path)})


@hazard_heads_app.command("compare")
def compare_command(
    work: Path | None = WORK_OPTION,
    variants: Path | None = VARIANTS_OPTION,
    draws: int = typer.Option(2000, "--draws", min=100, help="bootstrap draws of whole landscapes"),
) -> None:
    """Write compare.csv and compare_pairs.csv: seed means of named rows on the panel test, and paired intervals.

    The rows (label: runs whose predictions are averaged) and the pairs
    (first minus second, landscape-block bootstrap) are the compare section
    of the variants file; a row with a missing run is left out.
    """
    from ..experiments.hazard_heads.report import compare_tables
    from ..experiments.hazard_heads.variants import load_catalogue

    catalogue = load_catalogue(variants)
    folder = _work(work)
    table, pairs, read = compare_tables(folder, catalogue, draws, typer.echo)
    config: dict[str, object] = {"variants": str(catalogue.path), "draws": draws}
    _write_table(folder, "compare", "evaluate hazard-heads compare", table, read, config)
    _write_table(folder, "compare_pairs", "evaluate hazard-heads compare", pairs, read, config)


@hazard_heads_app.command("yearly-embeddings")
def yearly_embeddings_command(
    registry: list[Path] = typer.Option(..., "--registry", help="landscape registry (YAML); repeat for several"),
    only: str = typer.Option("", "--only", help="comma list of landscapes; empty: every landscape of the registries"),
    check: bool = typer.Option(False, "--check", help="read the flight year again and compare it; write nothing"),
    data_root: list[Path] = DATA_ROOT_OPTION,
    yearly_root: list[Path] = YEARLY_ROOT_OPTION,
) -> None:
    """Keep the embeddings of every year 2017-2025 at 10 m beside the flight year, into the first yearly root.

    For each landscape whose flight-year embeddings are kept under a data
    root (embeddings_10m.npz), the other years are read on the same grid and
    written to <yearly root>/<name>/embeddings_10m_<year>.npz; a year the
    source does not have is recorded as missing_<year>.txt. A rerun skips
    what exists; one landscape and year at a time; <yearly root>/STOP or less
    than 40 GB free stops the run. Run several processes on disjoint --only
    lists, as many as the providers allow.
    """
    from ..data.landscapes import load_registry
    from ..data.yearly_grids import keep_yearly_embeddings
    from ..experiments.hazard_heads.roots import resolve_roots

    roots = resolve_roots(data_root, yearly=yearly_root)
    out = roots.require_yearly()[0]
    chosen = set(comma_list(only))
    landscapes = [ls for reg in registry for name, ls in load_registry(reg).items() if not chosen or name in chosen]
    written = keep_yearly_embeddings(landscapes, roots.data, out, check=check, log=typer.echo)
    typer.echo(f"wrote {written} yearly files into {out}")


@hazard_heads_app.command("transfer")
def transfer_command(
    work: Path | None = WORK_OPTION,
    variants: Path | None = VARIANTS_OPTION,
    table_only: bool = typer.Option(False, "--table-only", help="write transfer.csv from the runs that exist; fit none"),
) -> None:
    """Fit the transfer runs that are missing, then write transfer.csv (structure measures by transfer region).

    A transfer run trains on Portugal and is scored on the base t_ (Spain,
    Navarra, the Canary Islands); a run whose training holds a landscape of
    t_ is refused unless marked diagnostic, and its rows say so.
    """
    from ..experiments.hazard_heads.transfer import transfer_table
    from ..experiments.hazard_heads.variants import load_catalogue
    from ..experiments.hazard_heads.work import run_transfer

    catalogue = load_catalogue(variants)
    folder = _work(work)
    if not table_only:
        run_transfer(folder, catalogue, log=typer.echo)
    table, read = transfer_table(folder, catalogue, typer.echo)
    _write_table(folder, "transfer", "evaluate hazard-heads transfer", table, read, {"variants": str(catalogue.path)})


@hazard_heads_app.command("intervals")
def intervals_command(
    work: Path | None = WORK_OPTION,
    variants: Path | None = VARIANTS_OPTION,
    tables: str = typer.Option("panel,confirm", "--tables", help="comma list of: panel, confirm"),
    draws: int = typer.Option(2000, "--draws", min=100, help="bootstrap draws of whole landscapes"),
) -> None:
    """Write intervals_panel.csv and intervals_confirm.csv: landscape-block bootstrap of the main rows.

    A table whose section in the variants file lists pairs of rows also
    writes intervals_<table>_pairs.csv: the paired intervals of the first row
    of each pair minus the second.
    """
    from ..experiments.hazard_heads.intervals import confirm_intervals, panel_intervals
    from ..experiments.hazard_heads.variants import load_catalogue

    catalogue = load_catalogue(variants)
    folder = _work(work)
    chosen = comma_list(tables)
    makers = {"panel": panel_intervals, "confirm": confirm_intervals}
    unknown = [t for t in chosen if t not in makers or t not in catalogue.intervals]
    if unknown or not chosen:
        raise ConfigError(f"--tables must name tables of the variants file ({', '.join(catalogue.intervals)}), "
                          f"not {tables!r}")
    config: dict[str, object] = {"variants": str(catalogue.path), "draws": draws}
    for name in chosen:
        table, pairs, read = makers[name](folder, catalogue, draws, typer.echo)
        _write_table(folder, f"intervals_{name}", "evaluate hazard-heads intervals", table, read, config)
        if not pairs.empty:
            _write_table(folder, f"intervals_{name}_pairs", "evaluate hazard-heads intervals", pairs, read, config)
