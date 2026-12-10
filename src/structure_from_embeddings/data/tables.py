"""The per-landscape tables: where each one lives, which command writes it, and how.

Every table of a built landscape sits in its folder (``<data_root>/<name>/``)
under the file name of ``TABLES``. ``require_table`` gives its path or says
which command to run first; ``write_table`` writes it through a ``.part``
file, so a stopped run never leaves a truncated table that a later run
would take as built.

The file suffix is the format (``.csv`` or ``.parquet``). The main table is
also ``Landscape.table_path``. ``keep_earlier_table`` keeps a table of an
earlier rule beside the one that replaces it (``<name>_legacy.csv``, then
``<name>_legacy_2.csv`` and so on, never overwritten). This module imports only the standard library
and ``base`` at module level (the command line reads it at start).

Tables of another cell size than 40 m (issue #93) live in a data root of
their own, ``<data root>/cells_10m`` or ``cells_20m`` (``cell_root``),
marked by ``cell_size.json`` with its cell size and the data root of the
kept products it was made from (``mark_cell_root``); an unmarked data root is
of 40 m cells. Its main table is ``table_10m.csv`` (``table_20m.csv``), and
the record of each table (``targets/rules.json``, or the ``build.json`` of a
provider landscape) names its cell size (none: 40 m). A table is read only
in a data root of its cell size (``require_table``), and side tables only on
40 m cells: they are refused elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ..base.errors import ConfigError, DataError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    import pandas as pd

    from .landscapes import Landscape


class TableSpec(NamedTuple):
    """The file of a per-landscape table and the command that writes it."""

    file: str
    command: str


TABLES = {
    "main": TableSpec("table_40m.csv", "data build"),
    "baselines": TableSpec("baselines_40m.csv", "data baselines"),
    "features": TableSpec("extra_40m.csv", "data features"),
    "covariates": TableSpec("covariates_40m.parquet", "data covariates"),
    "yearly": TableSpec("yearly_40m.parquet", "data yearly"),
    "fuels": TableSpec("fuel_strata_40m.csv", "data fuels"),
    "reference": TableSpec("reference_40m.parquet", "data reference"),
    "burned": TableSpec("burned_40m.csv", "data burned"),
}


DEFAULT_CELL_M = 40.0  # the cell size of the tables of an unmarked data root (geo.grid.CELL_SIZE_M)
CELL_SIZES_M = (10.0, 20.0, 40.0)  # the cell sizes a table is built at (data.products)
CELL_ROOT_FILE = "cell_size.json"  # in a data root of another cell size: its cell size and the products' root


def checked_cell_size(cell_m: float) -> float:
    """``cell_m`` as a float when it is one of ``CELL_SIZES_M``; a ValueError otherwise."""
    if float(cell_m) not in CELL_SIZES_M:
        raise ValueError(f"the cell size is {', '.join(f'{c:g}' for c in CELL_SIZES_M)} m, not {cell_m:g}")
    return float(cell_m)


def cell_root(data_root: str | Path, cell_m: float) -> Path:
    """The data root of the tables of ``cell_m`` made from the products of ``data_root``: itself at 40 m."""
    cell_m = checked_cell_size(cell_m)
    return Path(data_root) if cell_m == DEFAULT_CELL_M else Path(data_root) / f"cells_{cell_m:g}m"


def mark_cell_root(path: str | Path, cell_m: float, *, products: str | Path) -> Path:
    """Mark ``path`` as the data root of tables of ``cell_m`` made from the kept products of ``products``."""
    from ..base.files import write_json_atomic  # noqa: PLC0415

    record = Path(path) / CELL_ROOT_FILE
    record.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(record, {"cell_size_m": checked_cell_size(cell_m), "products": str(Path(products))})
    return record


def root_cell_size(data_root: str | Path) -> float:
    """The cell size of the tables of a data root: that of its ``cell_size.json``, else 40 m."""
    from ..base.files import read_json  # noqa: PLC0415

    record = read_json(Path(data_root) / CELL_ROOT_FILE)
    return DEFAULT_CELL_M if record is None else checked_cell_size(record["cell_size_m"])


def main_table_file(cell_m: float) -> str:
    """The file name of the main table of ``cell_m`` cells: ``table_40m.csv``, and the columnar
    ``table_20m.parquet`` and ``table_10m.parquet``."""
    cell_m = checked_cell_size(cell_m)
    return "table_40m.csv" if cell_m == DEFAULT_CELL_M else f"table_{cell_m:g}m.parquet"


def read_main_table(landscape: Landscape, data_root: str | Path) -> pd.DataFrame:
    """The main table of a landscape (``require_table``), with its embedding columns.

    A table of 10 or 20 m cells is a Parquet file whose embedding columns, when
    it has none, come from the grids its products keep at 10 m
    (``data.embedding_product.kept_embedding_table``): the values the build
    would have stored, the float32 values of the grids as float64 (those of
    the 40 m CSV are their decimal text, equal to within a part in 10^7). A
    table whose record names other products or embeddings than those of the
    landscape now is refused (``data.products.products_stamp``).
    """
    import pandas as pd  # noqa: PLC0415

    path = require_table(landscape, data_root, "main")
    if path.suffix == ".csv":
        found: pd.DataFrame = pd.read_csv(path)
        return found
    table = pd.read_parquet(path)
    from ..base.files import read_json  # noqa: PLC0415
    from .embedding_product import EMBEDDINGS_FILE, kept_embedding_table  # noqa: PLC0415
    from .products import products_stamp  # noqa: PLC0415

    record = read_json(landscape.directory(data_root) / "targets" / "rules.json") or {}
    products = Path(record.get("products", ""))
    if "products" in record and record.get("made_from") != products_stamp(products):  # a table the build made
        raise DataError(f"{landscape.name}: {path} was made from other kept products or embeddings than those of "
                        f"{products} now: make it again (`sfe data build {landscape.name}`)")
    embedding_columns = [column for column in table.columns if column.startswith(("ae_", "te_"))]
    if embedding_columns:  # stored with the table (faked readers): float64, as the 40 m CSV reads
        stored: pd.DataFrame = table.astype(dict.fromkeys(embedding_columns, "float64"))
        return stored
    embeddings = kept_embedding_table(products / EMBEDDINGS_FILE, table["row"].to_numpy(), table["col"].to_numpy(),
                                      root_cell_size(data_root))
    if embeddings is None:
        raise DataError(f"{landscape.name}: {path} takes its embeddings from {products / EMBEDDINGS_FILE}, which is "
                        "not there; build it again")
    joined: pd.DataFrame = pd.concat([table, embeddings.astype("float64")], axis=1)  # as the 40 m CSV reads
    return joined


def table_inputs(landscape: Landscape, data_root: str | Path) -> dict[str, Path]:
    """The files the main table of a landscape is read from (``read_main_table``), for the record of a run:
    the table under the landscape's name and, of a 10 or 20 m table that joins them, the kept embeddings
    under ``<name>/embeddings``."""
    from ..base.files import read_json  # noqa: PLC0415
    from .embedding_product import EMBEDDINGS_FILE  # noqa: PLC0415

    path = landscape.table_path(data_root)
    found = {landscape.name: path}
    record = read_json(landscape.directory(data_root) / "targets" / "rules.json") or {}
    if path.suffix == ".parquet" and "products" in record and str(record.get("embeddings", "")).startswith("read"):
        found[f"{landscape.name}/embeddings"] = Path(record["products"]) / EMBEDDINGS_FILE
    return found


def table_cell_size(landscape: Landscape, data_root: str | Path) -> float:
    """The cell size the main table of a landscape was built with: that of its record, else 40 m."""
    from ..base.files import read_json  # noqa: PLC0415

    folder = landscape.directory(data_root)
    for record in (folder / "targets" / "rules.json", folder / "build.json"):
        value = (read_json(record) or {}).get("cell_size_m")
        if value is not None:
            return float(value)
    return DEFAULT_CELL_M


def other_cell_sizes(landscapes: Iterable[Landscape], data_root: str | Path) -> dict[str, float]:
    """The landscapes whose main table is of another cell size than their data root, with that size."""
    expected = root_cell_size(data_root)
    sizes = {landscape.name: table_cell_size(landscape, data_root) for landscape in landscapes}
    return {name: size for name, size in sizes.items() if size != expected}


def refuse_other_cell_size(data_root: str | Path, what: str) -> None:
    """A ConfigError when ``data_root`` holds tables of another cell size than 40 m: ``what`` is built on 40 m
    cells only."""
    size = root_cell_size(data_root)
    if size != DEFAULT_CELL_M:
        raise ConfigError(f"{what}: on 40 m cells only, and {data_root} holds {size:g} m cells; give the data "
                          "root of the 40 m tables")


def require_table(landscape: Landscape, data_root: str | Path, table: str) -> Path:
    """Path of one table of a landscape; a DataError naming the command when it is missing.

    The main table is that of the cell size of the data root, and a
    ConfigError when its record names another cell size; a side table is
    refused in a data root of another cell size than 40 m.
    """
    size = root_cell_size(data_root)
    if table != "main" and size != DEFAULT_CELL_M:
        raise ConfigError(f"{landscape.name}: {TABLES[table].file}: side tables are built on 40 m cells only, and "
                          f"{data_root} holds {size:g} m cells")
    path = landscape.directory(data_root) / (main_table_file(size) if table == "main" else TABLES[table].file)
    if not path.is_file():
        raise DataError(f"{landscape.name}: {path} not found; run `sfe {TABLES[table].command}` first")
    built = table_cell_size(landscape, data_root) if table == "main" else size
    if built != size:
        raise ConfigError(f"{landscape.name}: a table of {built:g} m cells in {data_root}, a data root of {size:g} m "
                          "cells: a table is read only at the cell size it was built with")
    return path


def write_table(frame: pd.DataFrame, path: str | Path, **options: Any) -> Path:
    """Write ``frame`` to ``path`` (CSV or Parquet by suffix, without the index), atomically.

    The table is written to ``<path>.part`` and then renamed over ``path``,
    so the bytes are those of a direct write and a failure leaves no table.
    """
    path = Path(path)
    if path.suffix not in (".csv", ".parquet"):
        raise ValueError(f"a table is .csv or .parquet, not {path.name}")
    part = path.with_name(path.name + ".part")
    try:
        if path.suffix == ".csv":
            frame.to_csv(part, index=False, **options)
        else:
            frame.to_parquet(part, index=False, **options)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


LEGACY = "_legacy"  # the kept copies of a table: <stem>_legacy<suffix>, then <stem>_legacy_2<suffix>, ...


def keep_earlier_table(path: str | Path, record: dict[str, Any] | None, why: str) -> Path:
    """Copy a table built under an earlier rule beside it, before it is built again; return the copy's path.

    The copy is ``<stem>_legacy<suffix>`` (the name such copies already had),
    else the next free ``<stem>_legacy_<n><suffix>``: a kept copy is never
    overwritten, and a table already kept with the same bytes is not copied
    again. Beside it, ``<copy stem>.rules.json`` holds ``why`` and the rule
    record the table was built by (``record``; null without one). Rasters are
    not kept: every build writes those of its rule in their place.
    """
    import shutil  # noqa: PLC0415

    from ..base.files import atomic_path, write_json_atomic  # noqa: PLC0415
    from ..base.manifest import sha256_file  # noqa: PLC0415

    path = Path(path)
    digest = sha256_file(path)
    number = 1
    while True:
        kept = path.with_name(f"{path.stem}{LEGACY}{'' if number == 1 else f'_{number}'}{path.suffix}")
        if not kept.exists():
            break
        if sha256_file(kept) == digest:
            return kept
        number += 1
    with atomic_path(kept) as part:
        shutil.copyfile(path, part)
    write_json_atomic(kept.with_suffix(".rules.json"), {"reason": why, "record": record})
    return kept


SIDE_TABLES = tuple(key for key in TABLES if key != "main")
# the side tables of the cells' values only (embeddings and Sentinel-2 of each cell), not of the terrain: still
# right on the same grid while they hold every cell of the main table
CELL_VALUES = ("baselines", "features", "yearly")


def set_aside(path: str | Path, record: dict[str, Any] | None, why: str) -> Path:
    """Move a table out of the way under its legacy name (``keep_earlier_table``); its bytes are never lost."""
    kept = keep_earlier_table(path, record, why)
    Path(path).unlink()
    return kept


def set_aside_side_tables(directory: str | Path, record: dict[str, Any] | None, why: str, *,
                          same_grid: bool) -> list[Path]:
    """Set aside the side tables of a main table about to be built again (``why``), so that none is read, or
    skipped as built, with values of the earlier terrain and cells; return the paths they went to.

    ``record`` is the rule record of the main table they were built on. On
    the same grid (an earlier rule of the same build) the tables of the
    cells' values (``CELL_VALUES``) stay: ``set_aside_missing_cells`` checks
    them once the new table is written. On another grid every one goes.
    """
    kept = []
    for key in SIDE_TABLES:
        path = Path(directory) / TABLES[key].file
        if path.is_file() and not (same_grid and key in CELL_VALUES):
            kept.append(set_aside(path, record, f"the main table is built again: {why}"))
    return kept


def set_aside_missing_cells(directory: str | Path, cell_ids: Iterable[str], *,
                            log: Callable[[str], None] = print) -> list[Path]:
    """Set aside each table of the cells' values (``CELL_VALUES``) that misses a cell of the main table just
    written (``cell_ids``): its merges would drop those cells, or leave them empty, without a word."""
    import pandas as pd  # noqa: PLC0415

    wanted = set(cell_ids)
    kept = []
    for key in CELL_VALUES:
        path = Path(directory) / TABLES[key].file
        if not path.is_file():
            continue
        held = (pd.read_csv(path, usecols=["cell_id"]) if path.suffix == ".csv"
                else pd.read_parquet(path, columns=["cell_id"]))["cell_id"]
        missing = len(wanted - set(held))
        if missing:
            why = f"misses {missing:,} of the {len(wanted):,} cells of the main table built again"
            kept.append(set_aside(path, None, why))
            log(f"{Path(directory).name}: {path.name} misses {missing:,} of the {len(wanted):,} cells of the main "
                f"table: set aside as {kept[-1]}; run `sfe {TABLES[key].command}` to build it again")
    return kept


__all__ = [
    "CELL_ROOT_FILE",
    "CELL_SIZES_M",
    "CELL_VALUES",
    "DEFAULT_CELL_M",
    "LEGACY",
    "SIDE_TABLES",
    "TABLES",
    "TableSpec",
    "cell_root",
    "checked_cell_size",
    "keep_earlier_table",
    "main_table_file",
    "mark_cell_root",
    "other_cell_sizes",
    "refuse_other_cell_size",
    "read_main_table",
    "require_table",
    "root_cell_size",
    "set_aside",
    "table_inputs",
    "set_aside_missing_cells",
    "set_aside_side_tables",
    "table_cell_size",
    "write_table",
]
