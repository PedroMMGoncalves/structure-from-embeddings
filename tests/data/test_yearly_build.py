"""The yearly embeddings of a landscape: the flight year from its table, the other years from the reader."""

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data import yearly
from structure_from_embeddings.data.embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS
from structure_from_embeddings.data.landscapes import Landscape

LANDSCAPE = Landscape("solo", "Solo", 2024, (-8.1, 40.0, -8.0, 40.1))
CELLS = [(1, 1), (0, 0), (1, 0), (0, 1)]  # a 2 x 2 grid of 40 m cells, in no grid order


def _workspace(root) -> pd.DataFrame:
    rows, cols = np.array(CELLS).T
    table = pd.DataFrame({"cell_id": [f"solo:r{r}:c{c}" for r, c in CELLS], "row": rows, "col": cols})
    values = 0.25 * (np.arange(len(CELLS))[:, None] + np.arange(len(yearly.YEARLY_BANDS))[None, :])
    table = pd.concat([table, pd.DataFrame(values, columns=list(yearly.YEARLY_BANDS))], axis=1)
    LANDSCAPE.directory(root).mkdir(parents=True)
    table.to_csv(LANDSCAPE.table_path(root), index=False)
    return table


def test_flight_year_columns_are_the_table_and_other_years_the_reader(tmp_path, monkeypatch) -> None:
    table = _workspace(tmp_path)
    read: list[int] = []

    def read_year(landscape, year, bounds, transform, height, width, retries, log):
        read.append(year)
        assert (height, width) == (8, 8)  # 10 m pixels, four to a cell side
        row, col = np.mgrid[0:height, 0:width] // 4
        cell = 100.0 * (year - 2000) + 10.0 * row + col  # each 40 m cell one value
        return (np.broadcast_to(cell, (len(ALPHAEARTH_COLUMNS), height, width)),
                np.broadcast_to(-cell, (len(TESSERA_COLUMNS), height, width)))

    monkeypatch.setattr(yearly, "read_grid", lambda directory: (1000.0, 5000.0, 2, 2))
    monkeypatch.setattr(yearly, "read_year", read_year)
    path = yearly.build_yearly_embeddings(LANDSCAPE, tmp_path, [2023, 2024], log=lambda _text: None)
    written = pd.read_parquet(path)
    assert read == [2023]  # the flight year is not read again
    assert list(written.columns) == ["cell_id", *yearly.year_columns(2023), *yearly.year_columns(2024)]
    assert list(written["cell_id"]) == list(table["cell_id"])
    flight = written[yearly.year_columns(2024)].to_numpy()
    assert np.array_equal(flight, table[list(yearly.YEARLY_BANDS)].to_numpy(np.float32))
    expected = np.array([100.0 * 23 + 10.0 * r + c for r, c in CELLS], np.float32)
    assert np.array_equal(written["y2023_ae_00"].to_numpy(), expected)
    assert np.array_equal(written["y2023_ae_63"].to_numpy(), expected)
    assert np.array_equal(written["y2023_te_000"].to_numpy(), -expected)


def test_a_year_without_embeddings_raises(tmp_path, monkeypatch) -> None:
    _workspace(tmp_path)
    monkeypatch.setattr(yearly, "read_grid", lambda directory: (1000.0, 5000.0, 2, 2))
    with pytest.raises(DataError, match="no embeddings for 2016"):
        yearly.build_yearly_embeddings(LANDSCAPE, tmp_path, [2016], log=lambda _text: None)
    assert not (LANDSCAPE.directory(tmp_path) / yearly.YEARLY_TABLE).exists()
