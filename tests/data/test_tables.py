import json
from pathlib import Path

import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.baselines import BASELINE_TABLE
from structure_from_embeddings.data.burned import BURNED_TABLE
from structure_from_embeddings.data.covariates import COVARIATE_TABLE
from structure_from_embeddings.data.features import EXTRA_TABLE
from structure_from_embeddings.data.fuels import FUEL_TABLE
from structure_from_embeddings.data.landcover import REFERENCE_TABLE
from structure_from_embeddings.data.landscapes import TABLE_NAME, Landscape
from structure_from_embeddings.data.tables import TABLES, require_table, write_table
from structure_from_embeddings.data.yearly import YEARLY_TABLE

LANDSCAPE = Landscape("tiny", "Tiny", 2024, (-8.1, 40.0, -8.0, 40.1))


def test_tables_name_the_files_of_their_builders() -> None:
    files = {key: spec.file for key, spec in TABLES.items()}
    assert files == {
        "main": TABLE_NAME, "baselines": BASELINE_TABLE, "features": EXTRA_TABLE,
        "covariates": COVARIATE_TABLE, "yearly": YEARLY_TABLE, "fuels": FUEL_TABLE,
        "reference": REFERENCE_TABLE, "burned": BURNED_TABLE,
    }
    assert TABLES["main"].command == "data build" and TABLES["reference"].command == "data reference"


def test_require_table_gives_the_path_or_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="tiny: .*baselines_40m.csv not found; run `sfe data baselines` first"):
        require_table(LANDSCAPE, tmp_path, "baselines")
    (tmp_path / "tiny").mkdir()
    LANDSCAPE.table_path(tmp_path).write_text("cell_id\n", encoding="utf-8")
    assert require_table(LANDSCAPE, tmp_path, "main") == LANDSCAPE.table_path(tmp_path)


@pytest.mark.parametrize("name", ["table.csv", "table.parquet"])
def test_write_table_writes_the_bytes_of_a_direct_write(tmp_path: Path, name: str) -> None:
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"cell_id": ["a:r0:c0", "a:r0:c1"], "value": [0.25, 1.0 / 3.0]})
    direct = tmp_path / f"direct_{name}"
    if direct.suffix == ".csv":
        frame.to_csv(direct, index=False)
    else:
        frame.to_parquet(direct, index=False)
    written = write_table(frame, tmp_path / name)
    assert written == tmp_path / name
    assert written.read_bytes() == direct.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([direct.name, name])


def test_write_table_leaves_no_table_when_the_write_fails(tmp_path: Path) -> None:
    class Failing(pd.DataFrame):
        def to_csv(self, *args, **kwargs):
            Path(args[0]).write_text("half a tab", encoding="utf-8")
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        write_table(Failing({"a": [1]}), tmp_path / "table.csv")
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match=r"\.csv or \.parquet"):
        write_table(pd.DataFrame({"a": [1]}), tmp_path / "table.txt")


def test_an_earlier_table_is_kept_under_a_legacy_name_never_overwritten(tmp_path: Path) -> None:
    """Safeguard of the rebuild of a table of an earlier rule: the table is copied beside the new one as
    ``table_40m_legacy.csv`` (the name already in use for such copies), with its rule record and the reason in
    ``table_40m_legacy.rules.json``; a second earlier table takes the next free name, an identical one is not
    copied twice, and a copy already there is never overwritten."""
    from structure_from_embeddings.data.tables import keep_earlier_table

    table = tmp_path / "table_40m.csv"
    table.write_bytes(b"cell_id,height_p95\nx:r0:c0,8.0\n")
    first = keep_earlier_table(table, {"surface_rule": "old", "count_rules": 3}, "counting rule 3, now 5")
    assert first == tmp_path / "table_40m_legacy.csv" and first.read_bytes() == table.read_bytes()
    assert json.loads((tmp_path / "table_40m_legacy.rules.json").read_text(encoding="utf-8")) == {
        "reason": "counting rule 3, now 5", "record": {"surface_rule": "old", "count_rules": 3}}
    assert keep_earlier_table(table, None, "again") == first  # the same table: kept once
    table.write_bytes(b"cell_id,height_p95\nx:r0:c0,9.0\n")
    second = keep_earlier_table(table, None, "no record of the rules it was built by")
    assert second == tmp_path / "table_40m_legacy_2.csv" and b"9.0" in second.read_bytes()
    assert b"8.0" in first.read_bytes()  # the first kept copy is untouched
    assert json.loads((tmp_path / "table_40m_legacy_2.rules.json").read_text(encoding="utf-8"))["record"] is None


def test_the_side_tables_of_a_table_built_again_are_set_aside_never_deleted(tmp_path: Path) -> None:
    """Review R2-3: the side tables built on a main table that is built again go under the legacy names, with
    the reason and the main table's record. On the same grid (an earlier rule of the same build) those that
    hold only values of the cells (baselines, extra features, yearly embeddings) stay; on another grid all go."""
    from structure_from_embeddings.data.tables import set_aside_side_tables

    for name in (BASELINE_TABLE, EXTRA_TABLE, FUEL_TABLE):
        (tmp_path / name).write_bytes(b"cell_id\nx:r0:c0\n")
    for name in (COVARIATE_TABLE, YEARLY_TABLE, REFERENCE_TABLE):
        pd.DataFrame({"cell_id": ["x:r0:c0"]}).to_parquet(tmp_path / name)
    record = {"surface_rule": "old", "count_rules": 4}
    kept = set_aside_side_tables(tmp_path, record, "counting rule 4, now 5", same_grid=True)
    assert sorted(path.name for path in kept) == [
        "covariates_40m_legacy.parquet", "fuel_strata_40m_legacy.csv", "reference_40m_legacy.parquet"]
    assert not any((tmp_path / name).exists() for name in (COVARIATE_TABLE, FUEL_TABLE, REFERENCE_TABLE))
    assert all((tmp_path / name).is_file() for name in (BASELINE_TABLE, EXTRA_TABLE, YEARLY_TABLE))
    assert json.loads((tmp_path / "covariates_40m_legacy.rules.json").read_text(encoding="utf-8")) == {
        "reason": "the main table is built again: counting rule 4, now 5", "record": record}
    (tmp_path / FUEL_TABLE).write_bytes(b"cell_id\nx:r0:c1\n")  # built again on the earlier table
    kept = set_aside_side_tables(tmp_path, None, "a table built from the provider registry", same_grid=False)
    assert sorted(path.name for path in kept) == [
        "baselines_40m_legacy.csv", "extra_40m_legacy.csv", "fuel_strata_40m_legacy_2.csv",
        "yearly_40m_legacy.parquet"]
    assert (tmp_path / "fuel_strata_40m_legacy.csv").read_bytes() == b"cell_id\nx:r0:c0\n"  # never overwritten
    assert not [name for name in TABLES.values() if (tmp_path / name.file).exists()]


def test_a_side_table_that_misses_a_cell_of_the_table_just_written_is_set_aside(tmp_path: Path) -> None:
    """Review R2-3: a table of the cells' values built on the earlier cells may miss cells the new rule keeps;
    it is set aside once the new table is written, and one that holds every cell (or more) stays."""
    from structure_from_embeddings.data.tables import set_aside_missing_cells

    (tmp_path / BASELINE_TABLE).write_bytes(b"cell_id,s2\nx:r0:c0,1\nx:r0:c1,2\nx:r9:c9,3\n")
    (tmp_path / EXTRA_TABLE).write_bytes(b"cell_id,spread\nx:r0:c0,1\n")
    pd.DataFrame({"cell_id": ["x:r0:c1"]}).to_parquet(tmp_path / YEARLY_TABLE)
    (tmp_path / REFERENCE_TABLE).write_bytes(b"not read")  # not a table of the cells' values only
    lines: list[str] = []
    kept = set_aside_missing_cells(tmp_path, ["x:r0:c0", "x:r0:c1"], log=lines.append)
    assert sorted(path.name for path in kept) == ["extra_40m_legacy.csv", "yearly_40m_legacy.parquet"]
    assert (tmp_path / BASELINE_TABLE).is_file() and (tmp_path / REFERENCE_TABLE).is_file()
    assert json.loads((tmp_path / "extra_40m_legacy.rules.json").read_text(encoding="utf-8")) == {
        "reason": "misses 1 of the 2 cells of the main table built again", "record": None}
    assert any("extra_40m.csv misses 1 of the 2 cells of the main table: set aside as" in line for line in lines)


def test_a_data_root_of_another_cell_size_names_its_tables_by_it_and_refuses_side_tables(tmp_path: Path) -> None:
    """Issue #93: tables of 10 or 20 m cells live in a data root of their own, <data root>/cells_10m, marked
    with its cell size (cell_size.json); its main table is the columnar table_10m.parquet. Side tables are built on 40 m cells
    only and are refused there; an unmarked data root is of 40 m cells, as before."""
    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.data.landscapes import choose
    from structure_from_embeddings.data.tables import cell_root, mark_cell_root, root_cell_size

    root = tmp_path / "data"
    landscape = Landscape("north", "North", 2024, (-8.1, 41.0, -8.0, 41.1))
    assert root_cell_size(root) == 40.0 and cell_root(root, 40) == root
    assert landscape.table_path(root).name == TABLE_NAME == "table_40m.csv"
    ten = cell_root(root, 10)
    assert ten == root / "cells_10m"
    mark_cell_root(ten, 10, products=root)
    assert root_cell_size(ten) == 10.0
    assert json.loads((ten / "cell_size.json").read_text(encoding="utf-8")) == {
        "cell_size_m": 10.0, "products": str(root)}
    table = landscape.table_path(ten)
    assert table == ten / "north" / "table_10m.parquet"
    (table.parent / "targets").mkdir(parents=True)
    table.write_bytes(b"cell_id\nnorth:r0:c0\n")
    (table.parent / "targets" / "rules.json").write_bytes(json.dumps({"cell_size_m": 10.0}).encode())
    assert require_table(landscape, ten, "main") == table
    assert [ls.name for ls in choose({"north": landscape}, None, ten, built=True)] == ["north"]
    with pytest.raises(ConfigError, match=r"baselines_40m\.csv: side tables are built on 40 m cells only, and "
                                          r".*cells_10m holds 10 m cells"):
        require_table(landscape, ten, "baselines")
    with pytest.raises(ValueError, match="10, 20, 40 m, not 15"):
        cell_root(root, 15)


def test_a_main_table_is_read_only_at_the_cell_size_it_was_built_with(tmp_path: Path) -> None:
    """Issue #93: the record of a table (targets/rules.json, or build.json) names its cell size (none: 40 m);
    a table whose record names another cell size than its data root is refused, naming the landscapes."""
    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.data.tables import mark_cell_root, table_cell_size

    root = tmp_path / "cells_10m"
    mark_cell_root(root, 10, products=tmp_path)
    ten, forty = (Landscape(name, name, 2024, (-8.1, 41.0, -8.0, 41.1)) for name in ("ten", "forty"))
    for landscape, size in ((ten, 10.0), (forty, None)):
        folder = landscape.directory(root)
        (folder / "targets").mkdir(parents=True)
        landscape.table_path(root).write_bytes(b"cell_id\nx:r0:c0\n")
        if size is not None:
            (folder / "targets" / "rules.json").write_bytes(json.dumps({"cell_size_m": size}).encode())
    assert table_cell_size(ten, root) == 10.0 and table_cell_size(forty, root) == 40.0
    assert require_table(ten, root, "main") == ten.table_path(root)
    with pytest.raises(ConfigError, match=r"forty: a table of 40 m cells in .*cells_10m, a data root of 10 m cells"):
        require_table(forty, root, "main")


def test_the_inputs_of_a_table_name_the_kept_embeddings_it_joins(tmp_path: Path) -> None:
    """Review L8: a run records the files a table is read from: a 40 m table alone; a 10 or 20 m table and the
    kept embeddings it takes its embedding columns from, under <name>/embeddings."""
    from structure_from_embeddings.data.landscapes import Landscape
    from structure_from_embeddings.data.tables import cell_root, mark_cell_root, table_inputs

    landscape = Landscape("north", "North", 2024, (-8.1, 41.0, -8.0, 41.1))
    assert table_inputs(landscape, tmp_path) == {"north": tmp_path / "north" / "table_40m.csv"}
    root = cell_root(tmp_path, 10.0)
    mark_cell_root(root, 10.0, products=tmp_path)
    kept = tmp_path / "north" / "embeddings_10m.npz"
    (root / "north" / "targets").mkdir(parents=True)
    (root / "north" / "targets" / "rules.json").write_text(json.dumps(
        {"cell_size_m": 10.0, "products": str(tmp_path / "north"), "embeddings": f"read from {kept} at 10 m"}),
        encoding="utf-8")
    assert table_inputs(landscape, root) == {"north": root / "north" / "table_10m.parquet", "north/embeddings": kept}
