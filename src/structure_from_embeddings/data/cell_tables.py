"""Tables of 10 or 20 m cells, made from the kept products of a landscape without its point clouds (issue #93).

``sfe data build`` (``--cell-sizes 40,20,10``, the default) builds each
landscape at 40 m first where its table is missing or of an earlier rule
(from its point clouds, as always), then makes the tables of its 20 and 10 m
cells from the products that build keeps (``data.products``): the canopy
height, cover, support and first-return fraction from the 2 m rasters on the
smaller cells, the counts as the sums of the kept histograms, and the
embeddings from the kept 10 m grids (``data.embedding_product``: at 10 m the
native pixel, resampled to the grid of the landscape as for the 40 m mean; at
20 m the mean of four). The cell rules are those of the 40 m cells
(``lidar.layers.canopy_height_cells``: 80% of the pixels on the support, a
pixel with a first return, a height of at most 60 m); a cell of a provider
landscape is kept when its 40 m cell lies inside the polygon.

The table goes to the data root of its cell size, ``<data root>/cells_10m``
(``data.tables.cell_root``), as ``<name>/table_10m.parquet`` (360,000 rows
for a landscape of 36 km2 at 10 m: a columnar file, not text) with
``<name>/targets/rules.json``: the rules of the products, the cell size,
the folder of the products and the share of cells with few pixels of first
return (``sparse_first``). Its embedding columns are not stored a second
time: ``data.tables.read_main_table`` takes them from the grids the 40 m
build keeps (``data.embedding_product``), the values a stored column would
hold; without kept grids they are read and stored in the table. Kept
products of an earlier rule, or none (a landscape built before they were
kept), give no table: the landscape is built again at 40 m from its points.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..base.errors import DataError
from ..base.files import read_json, write_json_atomic
from .embedding_product import EMBEDDINGS_FILE
from .landscapes import Landscape
from .products import product_cells, products_missing, products_stamp, read_products
from .tables import (
    DEFAULT_CELL_M,
    cell_root,
    checked_cell_size,
    main_table_file,
    mark_cell_root,
    write_table,
)

RULES_FILE = "rules.json"  # in targets/ of the landscape folder of a data root of another cell size
OTHER_PRODUCTS = "made from other kept products or embeddings than those of the landscape now"


def cell_table_year(landscape: Landscape, products: Path) -> int:
    """The year of the embeddings of a landscape's tables: that of its point build (the majority year of its
    points, in ``build.json``), else the registered year."""
    record = read_json(products / "build.json") or {}
    return int(record["year"]) if record.get("status") == "built" and record.get("year") else int(landscape.year)


def build_cell_table(landscape: Landscape, data_root: str | Path, cell_m: float, *,
                     log: Callable[[str], None] = print) -> Path:
    """Make the table of ``cell_m`` cells of a landscape from its kept products in ``data_root``; its path.

    A DataError when the products are missing or of an earlier rule: the
    landscape is then built again at 40 m from its point clouds.
    """
    from ..geo.rasters import read_surfaces  # noqa: PLC0415
    from ..lidar.layers import sparse_first  # noqa: PLC0415
    from . import embeddings as embedding_readers  # noqa: PLC0415

    cell_m = checked_cell_size(cell_m)
    if cell_m == DEFAULT_CELL_M:
        raise ValueError("the 40 m table is made by the build itself")
    products = landscape.directory(data_root)
    why = products_missing(products)
    if why is not None:
        raise DataError(f"{landscape.name}: {why}; build it again at 40 m (`sfe data build {landscape.name} "
                        "--force`, which needs its point clouds)")
    counts = read_products(products)
    assert counts is not None  # products_missing found them
    dtm, dsm, left, top, pixel_m = read_surfaces(products)
    mask = None
    if landscape.shape:
        from .point_targets import landscape_grid  # noqa: PLC0415

        mask = landscape_grid(landscape).mask
    cells = product_cells(landscape.name, dtm, dsm, counts, left=left, top=top, pixel_m=pixel_m, cell_m=cell_m,
                          mask=mask)
    if len(cells) == 0:
        raise DataError(f"{landscape.name}: no cell of {cell_m:g} m could be scored from the kept products")
    factor = round(DEFAULT_CELL_M / cell_m)
    rows40, cols40 = counts.cells_40m
    year = cell_table_year(landscape, products)
    kept = products / EMBEDDINGS_FILE
    if kept.is_file():  # the embedding columns are read from the kept grids (data.tables.read_main_table)
        table = cells.reset_index(drop=True)
    else:  # no kept grids (a landscape built with faked readers): the columns are read and stored with it
        import pandas as pd  # noqa: PLC0415

        embeddings = embedding_readers.embedding_table(
            cells["row"].to_numpy(), cells["col"].to_numpy(), left=left, top=top, n_rows=rows40 * factor,
            n_cols=cols40 * factor, year=year, cell_m=cell_m, crs=landscape.crs)
        table = pd.concat([cells.reset_index(drop=True), embeddings.reset_index(drop=True)], axis=1)
    root = cell_root(data_root, cell_m)
    mark_cell_root(root, cell_m, products=data_root)
    destination = landscape.table_path(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sparse, warning = sparse_first(landscape.name, table["first_return_fraction"])
    if warning is not None:
        log(warning)
    write_table(table, destination)
    write_json_atomic(destination.parent / "targets" / RULES_FILE, {
        "surface_rule": counts.surface_rule, "count_rules": counts.count_rules, "cell_size_m": cell_m,
        "products": str(products), "year": year, "sparse_first": sparse,
        "embeddings": f"read from {kept} at {cell_m:g} m" if kept.is_file() else "in the table",
        "made_from": products_stamp(products),
    })
    log(f"{landscape.name}: wrote {destination} ({len(table)} cells of {cell_m:g} m, from the kept products)")
    return destination


def cell_table_skip(landscape: Landscape, data_root: str | Path, cell_m: float, *, force: bool,
                    log: Callable[[str], None] = print) -> str | None:
    """The message of a table of ``cell_m`` cells kept as it is, or None when it is to be made.

    Kept when its record names the rules of the package (without --force);
    one of an earlier rule is kept beside the new one as for the 40 m tables
    (``data.tables.keep_earlier_table``). A landscape without kept products
    is skipped, and the message says so.
    """
    from .build import earlier_rule, rules_record  # noqa: PLC0415
    from .tables import keep_earlier_table  # noqa: PLC0415

    if not landscape.table_path(data_root).is_file():  # its 40 m build failed, or skipped it for its year
        return f"{landscape.name}: no 40 m table: no table of {cell_m:g} m cells"
    missing = products_missing(landscape.directory(data_root))
    if missing is not None:
        return (f"{landscape.name}: {missing}: no table of {cell_m:g} m cells (build it again with --force, which "
                "needs its point clouds)")
    root = cell_root(data_root, cell_m)
    table = root / landscape.name / main_table_file(cell_m)
    if not table.is_file():
        return None
    why = earlier_rule(landscape, root)
    if why is None and (rules_record(landscape, root) or {}).get("made_from") != products_stamp(
            landscape.directory(data_root)):
        why = OTHER_PRODUCTS
    if why is None:
        return None if force else f"{landscape.name}: table of {cell_m:g} m cells exists, skipped (use --force to rebuild)"
    kept = keep_earlier_table(table, rules_record(landscape, root), why)
    log(f"{landscape.name}: table of {cell_m:g} m cells of an earlier rule ({why}): building it again; the earlier "
        f"table is kept as {kept}")
    return None


__all__ = ["build_cell_table", "cell_table_skip", "cell_table_year"]
