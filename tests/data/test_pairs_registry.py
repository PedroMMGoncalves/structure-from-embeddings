"""Which registry entries make a pair, what the pair is named, and each flight's own minimum of returns."""

import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.pairs import load_pairs

from ..conftest import synthetic_table

BOX = (-8.1, 40.0, -8.0, 40.1)


def _built(root, name: str, seed: int, sparse_rows: int = 0):
    """A built table; in its first ``sparse_rows`` grid rows a fifth of the returns (620 to 1500 per cell)."""
    table = synthetic_table(name, seed)
    sparse = table["row"] < sparse_rows
    counts = [c for c in table if c.startswith("n_all_")]
    table.loc[sparse, counts] = table.loc[sparse, counts] // 5
    (root / name).mkdir()
    table.to_csv(root / name / "table_40m.csv", index=False)


def test_pairs_are_named_after_the_new_flight_and_each_flight_keeps_its_own_minimum(tmp_path) -> None:
    _built(tmp_path, "a", 0)
    _built(tmp_path, "a_2017", 1, sparse_rows=10)  # 600 cells below 2000 returns in the old flight
    _built(tmp_path, "b", 2, sparse_rows=10)
    _built(tmp_path, "b_2017", 3)
    _built(tmp_path, "c_2017", 4)  # no new flight: no pair
    _built(tmp_path, "d", 5)  # its old flight is registered but not built: no pair
    registry = {
        "a": Landscape("a", "A", 2024, BOX), "a_2017": Landscape("a_2017", "A", 2017, BOX),
        "b": Landscape("b", "B", 2024, BOX, min_returns=500), "b_2017": Landscape("b_2017", "B", 2017, BOX),
        "c_2017": Landscape("c_2017", "C", 2017, BOX),
        "d": Landscape("d", "D", 2024, BOX), "d_2017": Landscape("d_2017", "D", 2017, BOX),
    }
    tables = load_pairs(registry, tmp_path, "_2017")
    assert [t["landscape"].iloc[0] for t in tables] == ["a", "b"]  # registry order, named after X
    a, b = tables
    assert len(a) == 3600 - 600  # the old flight's 2000 returns drop its sparse cells
    assert len(b) == 3600  # the new flight of b keeps its sparse cells at 500 returns
    assert a["new_cell_id"].iloc[0] == "a:r10:c0"  # cells of the new flight
    with pytest.raises(DataError, match="no built pair"):
        load_pairs(registry, tmp_path, "_2010")
