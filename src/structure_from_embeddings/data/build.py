"""Build the analysis table of one landscape, end to end.

Three LiDAR sources are supported:

- ``dgt`` (default): the Portuguese national survey. Its published 2 m
  terrain (MDT) and surface (MDS) tiles are downloaded and mosaicked for
  their grid only: they come as two products (``AREA_OR_POINT`` Area: mean
  ground and about the mean first return; Point: lowest ground and highest
  first return), neither of which is the rule of the other sources. Terrain
  and surface are gridded from the survey's point clouds on that grid, by
  the rule of ``lidar.surfaces``, so the cell ids and every side table keep
  the grid. The point clouds are read from ``<laz_root>/<name>`` (the files
  that overlap the grid) when ``laz_root`` is given; otherwise they are
  downloaded, kept for the two passes (gridding, then counting) and deleted
  unless ``keep_laz``: only the counts are kept, about 6 GB of point cloud
  per landscape would otherwise stay on disk.
  ``dgt_tiles/terrain_products.json`` records each published tile's tag,
  the point clouds and the rule; a folder without it, or with another rule
  (such as one copied from a data root built over the published models), is
  gridded and counted again.
- ``local``: LAS/LAZ files already on disk, in the landscape's projected CRS.
  Terrain and surface models are gridded from the points themselves. This is
  the route for surveys that cannot be downloaded automatically, such as the
  Spanish national download centre, which is protected against scripted
  access.
- ``index``: tiles listed in a text file of direct download links (for
  example the Castilla y León portal). The tiles covering the box are
  downloaded and then handled like ``local`` files.

In both cases the canopy-height cell table is built, returns are counted per
cell and height layer, and AlphaEarth and TESSERA for the flight year are
averaged per cell. Every step is skipped when its output already exists and
was made by the rules of the package: ``targets/rules.json`` records the rule of
the terrain and surface and the counting rule of the table, rasters of a local
or index landscape made by another rule (or with no record) are gridded again,
and ``earlier_rule`` says why a built table must be built again. A table is
vouched for only by the records of the build that wrote it: this build
removes the ``build.json`` of a point build (``data.point_targets``) whose
table it replaces, and a point build removes the records of this one
(``RECORDS``, ``forget_records``); a table beside the records of both, left
by earlier versions, is vouched for by neither (``BOTH_RECORDS``).

What can be extracted from the point clouds is kept on the 10 m cells and
the 2 m and 1 m pixels (``data.products``, counted file by file in
``data.tile_counts``) with the embeddings at 10 m (``data.embedding_product``):
the table is made from the kept products, the counts of a cell the sums of
the histograms of its 10 m cells. The kept products are looked at first: a
build made again while they, the terrain and the surface follow the rules
uses them and reads no point cloud (no file listed, downloaded or read, no
login); ``force`` (``--force``) reads the point clouds again.

Output: ``<data_root>/<name>/table_40m.csv`` with the cell geometry, the LiDAR
targets and the 192 embedding columns, ``targets/rules.json`` and the kept
products (``data.products``, ``data.embedding_product``).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from ..base.errors import ConfigError, DataError
from ..base.files import read_json, write_json_atomic
from ..catalog.dgt import TERRAIN_COLLECTIONS
from ..geo.grid import CELL_SIZE_M, PIXEL_M, box_grid, grid_shape
from ..geo.rasters import mosaic, read_surfaces, surfaces_exist, write_raster
from ..lidar.layers import (
    COUNT_RULES,
    SUBCELLS,
    lost_first_bounds,
    lost_first_line,
    lost_first_message,
    sparse_first,
)
from ..lidar.surfaces import SURFACE_RULE
from .embedding_product import EMBEDDINGS_FILE, landscape_embeddings
from .landscapes import Landscape
from .products import (
    COUNT_CELL_M,
    PRODUCT_RULES,
    KeptProducts,
    product_cells,
    product_record,
    products_missing,
    read_products,
    save_products,
)
from .tables import set_aside_missing_cells, write_table
from .tile_counts import count_files

PRODUCTS_FILE = "terrain_products.json"  # in dgt_tiles: the published tiles' tags and the rule of the surfaces
SURFACE_FILES = ("mdt_2m.tif", "mds_2m.tif")  # terrain and surface, in the order of TERRAIN_COLLECTIONS
RULES_FILE = "rules.json"  # in targets/: the rules the rasters and the table of the landscape were built by
RETURNS_FILE = "returns.json"  # in targets/: the kept returns and the bound of those that lost their first
NO_RULES = "no record of the rules it was built by"
# a table beside the records of both builds (left by earlier code, which removed neither): neither can be trusted
BOTH_RECORDS = "the records of both builds (build.json and targets/rules.json): neither vouches for it"
# the records of this build, relative to the landscape folder: removed by a point build that replaces its table
RECORDS = (("targets", RULES_FILE), ("targets", RETURNS_FILE), ("dgt_tiles", PRODUCTS_FILE))


def forget_records(directory: Path) -> None:
    """Remove the records of this build from a landscape folder, whose table another build is replacing."""
    for parts in RECORDS:
        directory.joinpath(*parts).unlink(missing_ok=True)


def rules_record(landscape: Landscape, data_root: str | Path) -> dict[str, Any] | None:
    """The rule record of a built landscape (``targets/rules.json``), or None."""
    return read_json(landscape.directory(data_root) / "targets" / RULES_FILE)


def _record_rules(directory: Path, *, counted: bool) -> None:
    """Record the rules of the rasters (and, once the table is written, of its counts and its cell size) in
    ``targets/rules.json``."""
    record: dict[str, Any] = {"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES if counted else None}
    if counted:
        record["cell_size_m"] = CELL_SIZE_M
    write_json_atomic(directory / "targets" / RULES_FILE, record)


def earlier_rule(landscape: Landscape, data_root: str | Path) -> str | None:
    """Why the built table of a landscape follows an earlier rule than the package's; None when it does not.

    The rules are those of ``targets/rules.json``: the rule of the terrain
    and surface (``SURFACE_RULE``) and the counting rule (``COUNT_RULES``). A
    table without the record, built before the rules were recorded, counts
    as built under an earlier rule. A record that names another cell size
    than that of the data root (none: 40 m) does not vouch for the table
    either.
    """
    from .tables import root_cell_size  # noqa: PLC0415

    record = rules_record(landscape, data_root)
    if record is None:
        return NO_RULES
    reasons = []
    size, expected = float(record.get("cell_size_m") or CELL_SIZE_M), root_cell_size(data_root)
    if size != expected:
        reasons.append(f"cells of {size:g} m in a data root of {expected:g} m cells")
    if record.get("surface_rule") != SURFACE_RULE:
        reasons.append(f"terrain and surface by {record.get('surface_rule')!r}, now {SURFACE_RULE!r}")
    if record.get("count_rules") != COUNT_RULES:
        reasons.append(f"heights and layers by counting rule {record.get('count_rules')}, now {COUNT_RULES}")
    return "; ".join(reasons) or None


def _overlapping_files(
    name: str, folder: Path, bounds: tuple[float, float, float, float], log: Callable[[str], None]
) -> list[Path]:
    """The LAS/LAZ files in ``folder`` whose extent overlaps ``bounds`` (left, bottom, right, top).

    A folder may hold a whole island or region. Only the headers are read to
    decide, so a thousand tiles are screened in seconds and the few that
    matter are read in full. A file in another UTM zone has coordinates far
    from the grid and drops out here.
    """
    import laspy  # noqa: PLC0415

    from ..lidar.surfaces import point_cloud_files  # noqa: PLC0415

    if not folder.is_dir():
        raise DataError(f"{name}: the folder of its point clouds, {folder}, is not there")
    found = point_cloud_files(folder)  # one entry per file whatever the case of its extension
    if not found:
        raise DataError(f"{name}: no LAS/LAZ file in {folder}")
    left, bottom, right, top = bounds
    files = []
    for key in sorted(found):
        with laspy.open(found[key]) as reader:
            lo, hi = reader.header.mins, reader.header.maxs
        if lo[0] < right and hi[0] > left and lo[1] < top and hi[1] > bottom:
            files.append(found[key])
    if not files:
        raise DataError(
            f"{name}: none of the {len(found)} file(s) in {folder} overlaps the box; check the box and the CRS"
        )
    log(f"{name}: {len(files)} of {len(found)} file(s) overlap the box")
    return files


def _local_files(landscape: Landscape, log: Callable[[str], None]) -> list[Path]:
    """The files in ``laz_dir`` whose extent overlaps the landscape's grid."""
    if not landscape.laz_dir:
        raise ConfigError(f"{landscape.name}: a local landscape needs `laz_dir` in the registry")
    left, top, n_rows, n_cols = box_grid(landscape.bbox, landscape.crs)
    bounds = (left, top - n_rows * CELL_SIZE_M, left + n_cols * CELL_SIZE_M, top)
    return _overlapping_files(landscape.name, Path(landscape.laz_dir), bounds, log)


def _index_files(landscape: Landscape, directory: Path, log: Callable[[str], None]) -> list[Path]:
    from ..catalog.tile_index import download_tiles, read_index, select_tiles  # noqa: PLC0415

    if not landscape.laz_index:
        raise ConfigError(f"{landscape.name}: an index landscape needs `laz_index`")
    left, top, n_rows, n_cols = box_grid(landscape.bbox, landscape.crs)
    bounds = (left, top - n_rows * CELL_SIZE_M, left + n_cols * CELL_SIZE_M, top)
    urls = select_tiles(read_index(landscape.laz_index), bounds, landscape.tile_km)
    if not urls:
        raise DataError(
            f"{landscape.name}: no tile in the index covers the box; check the box and the CRS"
        )
    log(f"{landscape.name}: {len(urls)} tile(s) cover the box")
    return download_tiles(urls, directory / "lidar_tiles", log=log)


def _record_returns(directory: Path, name: str, total: dict[str, Any], fractions: Any,
                    log: Callable[[str], None]) -> None:
    """Write ``targets/returns.json``: the kept returns, the two bounds of those whose first return was dropped
    (``lidar.layers.lost_first_bounds``) with their counts, and the kept cells with few pixels of first return
    (``fractions``: the cells' ``first_return_fraction``)."""
    kept, by_class, numbered = total.get("kept", 0), total.get("by_class", {}), total.get("return_numbers", False)
    later, owned = total.get("later", 0), total.get("owned", 0)
    lower, upper = lost_first_bounds(kept, later, owned, by_class) if numbered else (None, None)
    sparse, sparse_message = sparse_first(name, fractions)
    write_json_atomic(directory / "targets" / RETURNS_FILE, {
        "kept_returns": kept,
        "later_returns": later,
        "later_owned_by_kept": owned,
        "lost_first_lower": lower,
        "lost_first_upper": upper,
        "lost_first_by_class": {str(value): count for value, count in sorted(by_class.items())},
        "return_numbers": numbered,
        "sparse_first": sparse,
    })
    counts = {"later": later, "owned": owned}
    for message in (lost_first_line(name, kept, by_class, numbered, **counts),
                    lost_first_message(name, kept, by_class, numbered, **counts), sparse_message):
        if message is not None:
            log(message)


def _laz_assets(landscape: Landscape, client: Any) -> dict[Any, Any]:
    assets = client.collect_assets(landscape.bbox, ["LAZ"])
    if not assets:
        raise DataError(f"{landscape.name}: no LAZ tile in the catalogue for this box")
    return dict(sorted(assets.items()))


def _fetch_laz(landscape: Landscape, client: Any, tiles: Path, key: Any, urls: Any) -> Path:
    """One LAZ tile of the catalogue in ``dgt_tiles/LAZ``, downloaded unless it is there already."""
    laz = tiles / "LAZ" / f"{key[1]}{key[2]}"
    if not laz.exists():
        status = client.download_assets({key: urls}, tiles / "LAZ", flat=True)
        if status.failed or not laz.exists():
            raise DataError(f"{landscape.name}: LAZ tile {key[1]} failed to download")
    return laz


def _dgt_point_clouds(
    landscape: Landscape,
    client: Any,
    tiles: Path,
    laz_root: Path | None,
    grid: tuple[float, float, int, int],
    log: Callable[[str], None],
) -> list[Path]:
    """The point clouds of a DGT landscape whose 2 m grid is ``(left, top, rows, columns)``.

    From ``<laz_root>/<name>``, the files that overlap the grid, when
    ``laz_root`` is given; else every LAZ tile of the catalogue for the box,
    downloaded into ``dgt_tiles/LAZ``.
    """
    left, top, n_rows, n_cols = grid
    if laz_root is not None:
        folder = Path(laz_root) / landscape.name
        if not folder.is_dir():
            raise DataError(f"{landscape.name}: no LAS/LAZ file in {folder} (no such folder)")
        bounds = (left, top - n_rows * PIXEL_M, left + n_cols * PIXEL_M, top)
        return _overlapping_files(landscape.name, folder, bounds, log)
    return [_fetch_laz(landscape, client, tiles, key, urls) for key, urls in _laz_assets(landscape, client).items()]


def _surfaces_follow_the_rule(directory: Path, tiles: Path) -> bool:
    """Whether a DGT landscape's terrain and surface were gridded from its points by ``SURFACE_RULE``."""
    record = read_json(tiles / PRODUCTS_FILE)
    return surfaces_exist(directory) and record is not None and record.get("rule") == SURFACE_RULE


def _grid_dgt_surfaces(
    landscape: Landscape,
    client: Any,
    directory: Path,
    tiles: Path,
    counts_dir: Path,
    laz_root: Path | None,
    log: Callable[[str], None],
) -> list[Path]:
    """Grid terrain and surface from the point clouds on the grid of the published terrain (module docstring).

    The published tiles are mosaicked, to temporary files of ``dgt_tiles``,
    for their grid and tags only; the record is removed first and written
    once the gridded models are in place, so a regrid that fails part way
    never leaves the published models, or a record that vouches for what
    is there. Counts made over the replaced terrain are removed. Returns the
    point clouds read.
    """
    import rasterio  # noqa: PLC0415

    from ..lidar.surfaces import surfaces_from_laz  # noqa: PLC0415

    (tiles / PRODUCTS_FILE).unlink(missing_ok=True)
    result = client.download(landscape.bbox, list(TERRAIN_COLLECTIONS), tiles, area_name=landscape.name)
    if result.failed:
        raise DataError(f"{landscape.name}: {result.failed} terrain tile(s) failed")
    mosaics = [tiles / f"published_{name}" for name in SURFACE_FILES]
    try:
        published = {collection: mosaic(tiles / collection, path, landscape.crs)
                     for collection, path in zip(TERRAIN_COLLECTIONS, mosaics, strict=True)}
        with rasterio.open(mosaics[0]) as terrain_mosaic, rasterio.open(mosaics[1]) as surface_mosaic:
            if terrain_mosaic.transform != surface_mosaic.transform or terrain_mosaic.shape != surface_mosaic.shape:
                raise DataError(f"{landscape.name}: the published terrain and surface mosaics are not on one grid")
            left, top, pixel_m = terrain_mosaic.transform.c, terrain_mosaic.transform.f, terrain_mosaic.transform.a
            n_rows, n_cols = terrain_mosaic.shape
    finally:
        for path in mosaics:
            path.unlink(missing_ok=True)
    if abs(pixel_m - PIXEL_M) > 1e-9:
        raise DataError(f"{landscape.name}: the published terrain has {pixel_m:g} m pixels, not {PIXEL_M:g} m")
    files = _dgt_point_clouds(landscape, client, tiles, laz_root, (left, top, n_rows, n_cols), log)
    log(f"{landscape.name}: gridding terrain and surface from {len(files)} point-cloud file(s) "
        "on the grid of the published terrain")
    terrain, surface = surfaces_from_laz(files, left=left, top=top, n_rows=n_rows, n_cols=n_cols)
    for array, name in zip((terrain, surface), SURFACE_FILES, strict=True):
        write_raster(array, directory / name, left=left, top=top, crs=landscape.crs)
    for stale in counts_dir.glob("*.npz"):
        stale.unlink()  # counted over the terrain just replaced; the kept products stay until the new are written
    write_json_atomic(tiles / PRODUCTS_FILE, {
        "rule": SURFACE_RULE,
        "published": published,
        "point_clouds": sorted(path.name for path in files),
        "point_cloud_source": "laz-root" if laz_root is not None else "catalogue",
    })
    return files


def _own_products(directory: Path, left: float, top: float, n_rows: int, n_cols: int) -> KeptProducts | None:
    """The kept products of this build of the landscape, when they follow the rules of the package and its
    grid: a build made again from them needs no point cloud (the caches of the files are gone by then)."""
    if products_missing(directory) is not None:
        return None
    record = product_record(directory) or {}
    grid = record.get("grid", {})
    if (record.get("survey", {}).get("made_by") != "data build"
            or (grid.get("left"), grid.get("top"), grid.get("rows"), grid.get("cols"))
            != (left, top, n_rows * SUBCELLS, n_cols * SUBCELLS)):
        return None
    return read_products(directory)


def _kept_returns(directory: Path) -> dict[str, Any] | None:
    """The counts of the returns that lost their first, as kept with the products; None when not kept."""
    found = (product_record(directory) or {}).get("returns")
    if not found:
        return None
    return {**found, "by_class": {int(k): int(v) for k, v in found.get("by_class", {}).items()}}


def survey_record(files: list[dict[str, Any]]) -> dict[str, Any]:
    """What the point clouds of a landscape said of themselves, for the record of its products."""
    def kinds(key: str) -> list[Any]:
        return sorted({str(f[key]) for f in files if f.get(key) is not None})

    attributes = sorted({a for f in files for a in f.get("attributes", [])})
    return {"files": len(files), "points": sum(int(f.get("points", 0)) for f in files),
            "point_formats": kinds("point_format"), "versions": kinds("version"), "gps_time": kinds("gps_time"),
            "attributes": attributes, "absent": [a for a in ("gps_time",) if not kinds(a)],
            "counted_on_the_whole_grid": [f.get("file") for f in files
                                          if str(f.get("window", "")).startswith("whole grid")]}


def _current_products(landscape: Landscape, data_root: str | Path, directory: Path, tiles: Path) -> KeptProducts | None:
    """The kept products of a landscape when they, its terrain and its surface follow the rules of the package:
    its table is then made from them, without its point clouds, a login or a download."""
    if landscape.source in ("local", "index"):
        current = surfaces_exist(directory) and (
            rules_record(landscape, data_root) or {}).get("surface_rule") == SURFACE_RULE
    else:
        current = _surfaces_follow_the_rule(directory, tiles)
    if not current:
        return None
    dtm, _dsm, left, top, pixel_m = read_surfaces(directory)
    return _own_products(directory, left, top, *grid_shape(dtm.shape, pixel_m))


def _count_points(landscape: Landscape, data_root: str | Path, directory: Path, *, client: Any,
                  project_root: Path | None, keep_laz: bool, laz_root: Path | None,
                  log: Callable[[str], None]) -> tuple[Any, list[Path]]:
    """Grid the terrain and surface where they are missing or of an earlier rule, count and extract the point
    clouds file by file, and keep the products (``save_products``); the counts and the files read."""
    tiles = directory / "dgt_tiles"
    counts_dir = directory / "targets" / "laz_counts"
    counts_dir.mkdir(parents=True, exist_ok=True)
    local = landscape.source in ("local", "index")
    if landscape.source == "index":
        files = _index_files(landscape, directory, log)
    else:
        files = _local_files(landscape, log) if local else []
    if local:
        surface_rule = (rules_record(landscape, data_root) or {}).get("surface_rule")
        if surfaces_exist(directory) and surface_rule != SURFACE_RULE:
            why = NO_RULES if surface_rule is None else f"{surface_rule!r}, now {SURFACE_RULE!r}"
            log(f"{landscape.name}: terrain and surface of an earlier rule ({why}): gridding them again")
            for stale in counts_dir.glob("*.npz"):
                stale.unlink()  # counted over the terrain about to be replaced (the products stay until replaced)
        if not surfaces_exist(directory) or surface_rule != SURFACE_RULE:
            from ..lidar.surfaces import surfaces_from_laz  # noqa: PLC0415

            left, top, n_rows, n_cols = box_grid(landscape.bbox, landscape.crs)
            block = round(CELL_SIZE_M / PIXEL_M)
            log(f"{landscape.name}: gridding terrain and surface from {len(files)} file(s)")
            terrain, surface = surfaces_from_laz(
                files, left=left, top=top, n_rows=n_rows * block, n_cols=n_cols * block
            )
            write_raster(terrain, directory / "mdt_2m.tif", left=left, top=top, crs=landscape.crs)
            write_raster(surface, directory / "mds_2m.tif", left=left, top=top, crs=landscape.crs)
            _record_rules(directory, counted=False)
    else:
        if client is None:
            from ..catalog.dgt_client import DgtCddClient  # noqa: PLC0415

            client = DgtCddClient(project_root=project_root)
            client.authenticate()
        if not _surfaces_follow_the_rule(directory, tiles):
            files = _grid_dgt_surfaces(landscape, client, directory, tiles, counts_dir, laz_root, log)
    dtm, _dsm, left, top, pixel_m = read_surfaces(directory)
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m)
    grid = {"dtm": dtm, "left": left, "top": top, "pixel_m": pixel_m, "n_rows": n_rows, "n_cols": n_cols,
            "subcells": SUBCELLS}
    if not local and laz_root is not None and not files:
        files = _dgt_point_clouds(landscape, client, tiles, laz_root, (left, top, *dtm.shape), log)
    if local or laz_root is not None:
        counts = count_files(landscape.name, files, counts_dir, grid, log)
    else:
        assets = list(_laz_assets(landscape, client).items())
        counts = count_files(
            landscape.name, [tiles / "LAZ" / f"{key[1]}{key[2]}" for key, _urls in assets], counts_dir, grid,
            log, fetch=lambda i: _fetch_laz(landscape, client, tiles, *assets[i]),
            release=None if keep_laz else lambda path: path.unlink(missing_ok=True))
    save_products(directory, counts.extraction, counts.pixels, left=left, top=top, crs=landscape.crs,
                  survey={**survey_record(counts.survey), "made_by": "data build"},
                  returns={**counts.lost, "by_class": {str(k): v for k, v in counts.lost.get("by_class", {}).items()}})
    return counts, files


def build_landscape(
    landscape: Landscape,
    data_root: str | Path,
    *,
    client: Any = None,
    project_root: Path | None = None,
    keep_laz: bool = False,
    laz_root: Path | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Build ``table_40m.csv`` for one landscape and return its path.

    Its kept products are looked at first: when they, its terrain and its
    surface follow the rules of the package, the table is made from them and
    from its kept embeddings, without the point clouds (no file is listed,
    downloaded or read, and no login asked); otherwise, and with ``force``
    (``--force``), the point clouds are read and the embeddings read again.
    ``laz_root``: of a DGT landscape, read the point clouds from
    ``<laz_root>/<name>`` instead of downloading them; the other sources
    name their files in the registry and ignore it.
    """
    from .point_targets import BUILD_FILE  # noqa: PLC0415

    directory = landscape.directory(data_root)
    kept = None if force else _current_products(landscape, data_root, directory, directory / "dgt_tiles")
    counts: Any = None
    files: list[Path] = []
    if kept is not None:
        log(f"{landscape.name}: its kept products follow the rules of the package: the table is made from them, "
            "without its point clouds")
    else:
        counts, files = _count_points(landscape, data_root, directory, client=client, project_root=project_root,
                                      keep_laz=keep_laz, laz_root=laz_root, log=log)
    dtm, dsm, left, top, pixel_m = read_surfaces(directory)
    n_rows, n_cols = grid_shape(dtm.shape, pixel_m)
    if counts is not None:
        kept = KeptProducts(counts.extraction, left, top, COUNT_CELL_M, COUNT_RULES, SURFACE_RULE, PRODUCT_RULES)
    assert kept is not None  # read, or counted just now
    cells = product_cells(landscape.name, dtm, dsm, kept, left=left, top=top, pixel_m=pixel_m)
    log(f"{landscape.name}: {len(cells)} cells on a {n_rows} x {n_cols} grid")
    lost = counts.lost if counts is not None else _kept_returns(directory)
    if lost is not None:  # counted now, or kept with the products (a build stopped before it wrote the record)
        _record_returns(directory, landscape.name, lost, cells["first_return_fraction"], log)
    embeddings = landscape_embeddings(directory / EMBEDDINGS_FILE, cells["row"].to_numpy(), cells["col"].to_numpy(),
                                      left=left, top=top, n_rows=n_rows, n_cols=n_cols, year=landscape.year,
                                      crs=landscape.crs, reuse=not force)
    table = pd.concat([cells.reset_index(drop=True), embeddings], axis=1)
    destination = landscape.table_path(data_root)
    (directory / BUILD_FILE).unlink(missing_ok=True)  # a point build's record vouches only for the table it wrote
    write_table(table, destination)
    _record_rules(directory, counted=True)
    set_aside_missing_cells(directory, table["cell_id"], log=log)
    for cache in (directory / "targets" / "laz_counts").glob("*.npz"):
        cache.unlink()  # the caches of the files duplicate the kept products once the table is written
    log(f"{landscape.name}: wrote {destination} ({table.shape[0]} rows, {table.shape[1]} columns)")
    if landscape.source == "index" and not keep_laz:
        # downloaded tiles are several GB per landscape; the counts and surfaces are kept
        for path in files:
            path.unlink(missing_ok=True)
    return destination


__all__ = ["BOTH_RECORDS", "NO_RULES", "RECORDS", "RULES_FILE", "build_landscape", "earlier_rule", "forget_records", "rules_record"]
