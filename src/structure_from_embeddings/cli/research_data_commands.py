"""The data commands of the research: baselines, pool draws, extra features, yearly embeddings, covariates,
fuel strata, the COS reference, the burned areas and the DGT download of the documented results."""

from __future__ import annotations

import contextlib
import itertools
import json
from pathlib import Path

import typer

from ..base.errors import ConfigError, DataError, SFEError
from ..base.manifest import write_error_manifest, write_manifest
from ..data.landscapes import Landscape, choose, load_registry
from ..data.regions import INDEX_REGIONS
from ..data.tables import TABLES, refuse_other_cell_size
from .common import (
    DATA_ROOT_OPTION,
    FORCE_OPTION,
    PROJECT_ROOT_HELP,
    REGISTRY_OPTION,
    comma_list,
    default_data_root,
    parse_bbox,
    run_batch,
    year_range,
)
from .groups import data_app


@data_app.command("baselines")
def build_baselines_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    force: bool = FORCE_OPTION,
    height_map_cache: Path | None = typer.Option(
        None, "--height-map-cache", help="folder of the ETH height-map tiles", show_default="<data-root>/raw/eth_chm"),
) -> None:
    """Research: Add the Sentinel-2 and public height-map baselines for built landscapes.

    Downloads the ETH 2020 canopy-height tiles (about 400 MB each, two for
    mainland Portugal) to the height-map cache on first use. A tile the server
    answers with an empty or unreadable file is not kept, and the cells it
    covers get no height-map value.
    """
    from ..data.baselines import BASELINE_TABLE, build_baselines

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the Sentinel-2 and height baselines")
    reg = load_registry(registry)
    # an unbuilt landscape is skipped, and an error when named
    chosen = choose(reg, names) if names else choose(reg, None, data_root, built=True)

    def skip(landscape: Landscape) -> str | None:
        built = landscape.table_path(data_root).is_file()
        if built and (landscape.directory(data_root) / BASELINE_TABLE).is_file() and not force:
            return f"{landscape.name}: baselines exist, skipped (use --force to rebuild)"
        return None

    def step(landscape: Landscape) -> None:
        if not landscape.table_path(data_root).is_file():
            raise DataError(f"{landscape.name}: not built; run `sfe {TABLES['main'].command}` first")
        build_baselines(landscape, data_root, height_map_cache=height_map_cache, log=typer.echo)

    run_batch(chosen, step, command="data baselines", skip=skip)


@data_app.command("sample")
def sample_landscapes_command(
    n: int = typer.Option(..., "--n", help="number of landscapes to draw"),
    output: Path = typer.Option(..., "--output", help="registry to write, e.g. configs/landscapes_pool.yaml"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    seed: int = typer.Option(2027, "--seed"),
    min_wildland: float = typer.Option(0.5, "--min-wildland", help="least share of wild cover"),
    panel_gap_km: float = typer.Option(5.0, "--panel-gap-km", help="least distance to existing boxes"),
    region: str = typer.Option(
        "portugal", "--region",
        help="portugal (COS + DGT survey), or a region with listed tiles and WorldCover: "
        + ", ".join(INDEX_REGIONS),
    ),
    laz_index: str | None = typer.Option(None, "--laz-index", help="override the region's tile list"),
    box_size: float = typer.Option(
        1.0, "--box-size", help="box size relative to the standard 0.05 x 0.045 degrees (e.g. 0.5 on islands)"
    ),
    max_candidates: int | None = typer.Option(
        None, "--max-candidates", help="boxes to try before stopping [default: 40 per box asked]"
    ),
    prefix: str | None = typer.Option(
        None, "--prefix", help="first letters of the names, to keep a second draw apart from the first"
    ),
    force: bool = typer.Option(False, "--force", help="overwrite the output registry"),
) -> None:
    """Research: Draw random landscapes for the scaling test and write them to a new registry.

    The boxes avoid every landscape in the given registries. The output is
    never overwritten without --force: the boxes must stay fixed once scored.
    """
    from ..data.sampling import draw_pool

    data_root = default_data_root(data_root)
    draw_pool(
        n, output, registry, data_root, seed=seed, min_wildland=min_wildland, panel_gap_km=panel_gap_km,
        region=region, laz_index=laz_index, box_size=box_size, max_candidates=max_candidates,
        prefix=prefix, force=force, log=typer.echo,
    )


@data_app.command("features")
def build_features_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    years_either_side: int = typer.Option(
        1, "--years-either-side", help="years before and after the flight for the multi-year mean"
    ),
    force: bool = FORCE_OPTION,
) -> None:
    """Research: Add within-cell spread and multi-year embeddings for built landscapes.

    A landscape that fails is reported and the others still run; the command
    then exits with an error naming the failures.
    """
    from ..data.features import EXTRA_TABLE, build_extra_features

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the extra features")
    reg = load_registry(registry)
    # an unbuilt landscape is skipped, and an error when named
    chosen = choose(reg, names) if names else choose(reg, None, data_root, built=True)

    def skip(landscape: Landscape) -> str | None:
        built = landscape.table_path(data_root).is_file()
        if built and (landscape.directory(data_root) / EXTRA_TABLE).is_file() and not force:
            return f"{landscape.name}: extra features exist, skipped"
        return None

    def step(landscape: Landscape) -> None:
        if not landscape.table_path(data_root).is_file():
            raise DataError(f"{landscape.name}: not built; run `sfe {TABLES['main'].command}` first")
        build_extra_features(landscape, data_root, years_either_side=years_either_side, log=typer.echo)

    run_batch(chosen, step, command="data features", skip=skip)


@data_app.command("yearly")
def build_yearly_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    years: str = typer.Option(..., "--years", help="first-last, e.g. 2017-2024"),
    force: bool = FORCE_OPTION,
) -> None:
    """Research: Read the embeddings of every year in a range on each landscape's grid."""
    from ..data.yearly import YEARLY_TABLE, build_yearly_embeddings

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the yearly embeddings")
    span = year_range(years)

    def skip(landscape: Landscape) -> str | None:
        if (landscape.directory(data_root) / YEARLY_TABLE).is_file() and not force:
            return f"{landscape.name}: yearly embeddings exist, skipped"
        return None

    # an unbuilt landscape is skipped silently, even when named
    run_batch(
        choose(load_registry(registry), names, data_root, built=True),
        lambda landscape: build_yearly_embeddings(landscape, data_root, span, log=typer.echo),
        command="data yearly",
        skip=skip,
    )


@data_app.command("covariates")
def build_covariates_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built non-pool ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    force: bool = FORCE_OPTION,
) -> None:
    """Research: Terrain, CHELSA climate and SoilGrids soil for every cell, for the attribution test."""
    from ..data.covariates import COVARIATE_TABLE, build_covariates

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the covariates")

    def skip(landscape: Landscape) -> str | None:
        if (landscape.directory(data_root) / COVARIATE_TABLE).is_file() and not force:
            return f"{landscape.name}: covariates exist, skipped"
        return None

    run_batch(
        choose(load_registry(registry), names, data_root, built=True, pool=False),
        lambda landscape: build_covariates(landscape, data_root, log=typer.echo),
        command="data covariates",
        skip=skip,
    )


@data_app.command("fuels")
def build_fuels_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built ones with point clouds when omitted"),
    laz_root: Path = typer.Option(..., "--laz-root", help="folder with one sub-folder of LAS/LAZ files per landscape"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
) -> None:
    """Research: Count fuel strata from the point clouds and classify the Prometheus fuel types."""
    from ..data.fuels import build_fuel_strata

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the fuel strata")
    chosen = [ls for ls in choose(load_registry(registry), names, data_root, built=True)
              if (laz_root / ls.name).is_dir()]
    if not chosen:
        raise DataError(f"no built landscape has a point-cloud folder under {laz_root}")
    run_batch(
        chosen,
        lambda landscape: build_fuel_strata(landscape, data_root, laz_root / landscape.name, log=typer.echo),
        command="data fuels",
    )


@data_app.command("reference")
def build_reference_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built Portuguese ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    cos: Path | None = typer.Option(None, "--cos", help="COS GeoPackage [default: <data-root>/raw/cos/cos2025v1.gpkg]"),
    force: bool = FORCE_OPTION,
) -> None:
    """Research: Dominant COS class and terrain per 40 m cell (reference_40m.parquet)."""
    from ..data.landcover import COS_CRS, REFERENCE_TABLE, build_reference, default_cos_path
    from ..geo.rasters import raster_folder_crs

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the COS reference")
    cos_path = cos or default_cos_path(data_root)
    chosen = choose(load_registry(registry), names, data_root, built=True)
    if not names:
        chosen = [ls for ls in chosen if raster_folder_crs(ls.directory(data_root)) == COS_CRS]
    if not force:
        chosen = [ls for ls in chosen if not (ls.directory(data_root) / REFERENCE_TABLE).is_file()]
    position = itertools.count(1)

    def step(landscape: Landscape) -> None:
        i = next(position)
        build_reference(landscape.directory(data_root), cos_path)
        typer.echo(f"{landscape.name}: wrote {REFERENCE_TABLE} ({i} of {len(chosen)})")

    run_batch(chosen, step, command="data reference")


@data_app.command("burned")
def build_burned_command(
    names: list[str] = typer.Argument(None, help="landscape names; all built Portuguese ones when omitted"),
    registry: list[Path] = REGISTRY_OPTION,
    data_root: Path | None = DATA_ROOT_OPTION,
    layers: Path | None = typer.Option(
        None, "--layers", help="folder of the ICNF burned-area layers (ardida_<period>.zip)",
        show_default="<data-root>/raw/icnf_areas_ardidas"),
    force: bool = FORCE_OPTION,
) -> None:
    """Research: Share of each 40 m cell burned in each year or period, from the ICNF layers (burned_40m.csv).

    The fire history of the hazard heads reads it (years before the survey
    only). The layers cover mainland Portugal (EPSG:3763): a grid in another
    CRS is refused, and without names only the Portuguese landscapes run.
    """
    from ..data.burned import (
        BURNED_CRS,
        BURNED_TABLE,
        build_burned,
        default_burned_layers,
        load_layers,
    )
    from ..geo.rasters import raster_folder_crs

    data_root = default_data_root(data_root)
    refuse_other_cell_size(data_root, "the burned areas")
    chosen = choose(load_registry(registry), names, data_root, built=True)
    if not names:
        chosen = [ls for ls in chosen if raster_folder_crs(ls.directory(data_root)) == BURNED_CRS]
    if not force:
        chosen = [ls for ls in chosen if not (ls.directory(data_root) / BURNED_TABLE).is_file()]
    if not chosen:
        typer.echo("nothing to build")
        return
    read = load_layers(layers or default_burned_layers(data_root))
    position = itertools.count(1)

    def step(landscape: Landscape) -> None:
        i = next(position)
        build_burned(landscape.directory(data_root), read)
        typer.echo(f"{landscape.name}: wrote {BURNED_TABLE} ({i} of {len(chosen)})")

    run_batch(chosen, step, command="data burned")


@data_app.command("download-dgt")
def download_dgt(
    bbox: str | None = typer.Option(
        None, "--bbox", help="min_lon,min_lat,max_lon,max_lat in WGS84; or use --aoi"
    ),
    aoi: Path | None = typer.Option(None, "--aoi", exists=True, dir_okay=False),
    output: Path = typer.Option(Path("dgt_data"), "--output"),
    collections: str = typer.Option("MDT-2m,MDS-2m", "--collections"),
    flat: bool = typer.Option(False, "--flat", help="one folder, no per-product subfolders"),
    force: bool = typer.Option(False, "--force", help="overwrite files that exist"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    area_name: str | None = typer.Option(None, "--area-name"),
    project_root: Path | None = typer.Option(None, "--project-root", help=PROJECT_ROOT_HELP),
) -> None:
    """Research: Download DGT CDD tiles for a WGS84 bbox or an AOI (layered credentials)."""
    if (bbox is None) == (aoi is None):
        raise typer.BadParameter("give --bbox or --aoi, not both")
    selected = tuple(comma_list(collections))
    if not selected:
        raise typer.BadParameter("--collections is empty")
    from ..catalog.dgt import DGT_CDD_BASE
    from ..catalog.dgt_client import DgtCddClient

    client = DgtCddClient(project_root=project_root)
    arguments = {
        "bbox": bbox,
        "aoi": aoi,
        "output": output,
        "collections": list(selected),
        "flat": flat,
        "force": force,
        "area_name": area_name,
    }
    config = {
        "base_url": DGT_CDD_BASE,
        "collections": list(selected),
        "flat": flat,
    }
    try:
        client.authenticate()
        if bbox is not None:
            result = client.download(
                parse_bbox(bbox),
                selected,
                output,
                area_name=area_name or "area",
                flat=flat,
                overwrite=force,
                dry_run=dry_run,
            )
        else:
            assert aoi is not None  # guaranteed by the bbox/aoi check above
            result = client.download_aoi(
                aoi,
                output,
                collections=selected,
                area_name=area_name,
                flat=flat,
                overwrite=force,
                dry_run=dry_run,
            )
    except (ConfigError, DataError, ValueError) as exc:
        # a failure to record the error must not hide the error itself
        with contextlib.suppress(Exception):
            write_error_manifest(
                Path(output) / "manifest.json",
                config=config,
                command="data download-dgt",
                arguments=arguments,
                exc=exc,
            )
        typer.secho(f"DGT download failed: {exc}", err=True, fg=typer.colors.RED)
        # a data error exits 3, a configuration error (or a bad value) 2
        raise typer.Exit(code=exc.exit_code if isinstance(exc, SFEError) else ConfigError.exit_code) from exc
    payload = result.to_dict()
    if not dry_run:
        root = Path(output)
        manifest_path = root / "manifest.json"
        output_files = {
            str(path.relative_to(root)): path
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        }
        warnings = []
        if result.failed:
            warnings.append(f"{result.failed} tile(s) failed")
        if result.missing:
            warnings.append(f"{result.missing} tile(s) missing on the CDD storage")
        write_manifest(
            manifest_path,
            config=config,
            inputs={},
            outputs=output_files,
            warnings=warnings,
            command="data download-dgt",
            arguments=arguments,
            status="success" if result.failed == 0 else "partial",
            extra=payload,
        )
        payload["manifest"] = str(manifest_path)
    typer.echo(json.dumps(payload, indent=2))
