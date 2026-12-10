"""The embedding cache: cells of a tile per source, keyed on the lattice, reused only when all are there."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.data.embedding_cache import (
    CACHE_SOURCES,
    EmbeddingCache,
    cache_root,
    crs_folder,
    source_of,
)

pytest.importorskip("pyarrow")

COLUMNS = ["ae_00", "ae_01", "te_000"]


def _table(rows: np.ndarray, cols: np.ndarray, dtype: str = "float32") -> pd.DataFrame:
    return pd.DataFrame({name: (rows * 1000 + cols + 0.25 * i).astype(dtype) for i, name in enumerate(COLUMNS)})


def test_the_cache_lives_under_the_workspace_by_source_version_crs_year_and_tile(tmp_path: Path) -> None:
    assert cache_root(None) is None
    root = cache_root(tmp_path / "ws")
    assert root == tmp_path / "ws" / "cache" / "embeddings"
    cache = EmbeddingCache(root)
    assert cache.path("ae_", "EPSG:25830", 2024, "x600_y4700") == (
        root / "alphaearth" / "v1" / "EPSG_25830" / "2024" / "x600_y4700.parquet")
    assert cache.path("te_", "EPSG:3763", 2017, "x0_y0").parts[-5:] == (
        "tessera", "v1", "EPSG_3763", "2017", "x0_y0.parquet")
    wkt = crs_folder('PROJCS["custom",GEOGCS["x"]]')
    assert wkt.startswith("wkt-") and len(wkt) == 20 and wkt == crs_folder('PROJCS["custom",GEOGCS["x"]]')
    assert set(CACHE_SOURCES) == {"ae_", "te_"} and source_of("te_017") == "te_" and source_of("s2_red") is None


def test_cells_come_back_in_the_order_asked_with_their_values_and_dtypes(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path)
    rows, cols = np.array([-1250, -1250, -1249, -1249]), np.array([100, 101, 100, 101])
    table = _table(rows, cols)
    table.iloc[2] = np.nan  # a cell without data is cached as such
    written = cache.write("EPSG:3763", 2023, "x0_y50", rows, cols, table)
    assert [p.parent.parts[-4] for p in written] == ["alphaearth", "tessera"]
    order = np.array([3, 0, 2])
    found = cache.read("EPSG:3763", 2023, "x0_y50", rows[order], cols[order], COLUMNS)
    pd.testing.assert_frame_equal(found, table.iloc[order].reset_index(drop=True))
    assert found.dtypes.tolist() == [np.dtype("float32")] * 3
    only_one_source = cache.read("EPSG:3763", 2023, "x0_y50", rows, cols, ["te_000"])
    assert only_one_source.columns.tolist() == ["te_000"] and len(only_one_source) == 4
    with_float64 = _table(rows, cols, "float64")  # the dtype is kept as read: a cached run equals a fresh one
    cache.write("EPSG:3763", 2023, "x10_y50", rows, cols, with_float64)
    pd.testing.assert_frame_equal(cache.read("EPSG:3763", 2023, "x10_y50", rows, cols, COLUMNS), with_float64)


def test_a_cell_or_a_column_not_cached_is_a_miss(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path)
    rows, cols = np.array([0, 0]), np.array([0, 1])
    cache.write("EPSG:3763", 2023, "x0_y0", rows, cols, _table(rows, cols))
    assert cache.read("EPSG:3763", 2023, "x0_y0", np.array([0, 1]), np.array([0, 0]), COLUMNS) is None  # (1, 0)
    assert cache.read("EPSG:3763", 2023, "x0_y0", rows, cols, ["ae_00", "ae_02"]) is None  # a column not cached
    assert cache.read("EPSG:3763", 2023, "x0_y0", rows, cols, ["s2_red"]) is None  # no source: never cached
    assert cache.read("EPSG:3763", 2024, "x0_y0", rows, cols, COLUMNS) is None  # another year
    assert cache.read("EPSG:32629", 2023, "x0_y0", rows, cols, COLUMNS) is None  # another grid CRS
    assert cache.read("EPSG:3763", 2023, "x0_y0", rows, cols, COLUMNS) is not None


def test_the_cells_a_read_would_miss_are_found_from_the_keys_of_the_files(tmp_path: Path) -> None:
    """missing() is read()'s rule per cell: a read of the same cells gives None exactly when one is missing."""
    cache = EmbeddingCache(tmp_path)
    rows, cols = np.array([0, 0, 1]), np.array([0, 1, 0])
    cache.write("EPSG:3763", 2023, "t", rows, cols, _table(rows, cols))
    asked_rows, asked_cols = np.array([1, 0, 1, 0]), np.array([0, 1, 1, 0])  # (1, 1) is not cached
    assert cache.missing("EPSG:3763", 2023, "t", asked_rows, asked_cols).tolist() == [False, False, True, False]
    assert cache.read("EPSG:3763", 2023, "t", asked_rows, asked_cols, COLUMNS) is None
    assert not cache.missing("EPSG:3763", 2023, "t", rows, cols, COLUMNS).any()
    assert cache.read("EPSG:3763", 2023, "t", rows, cols, COLUMNS) is not None
    # a cell one source holds and the other lacks: missing for every source (None), held for that source's columns
    extra_rows, extra_cols = np.array([2]), np.array([0])
    cache.write("EPSG:3763", 2023, "t", extra_rows, extra_cols, _table(extra_rows, extra_cols)[["ae_00", "ae_01"]])
    assert cache.missing("EPSG:3763", 2023, "t", extra_rows, extra_cols).tolist() == [True]
    assert cache.missing("EPSG:3763", 2023, "t", extra_rows, extra_cols, ["ae_01"]).tolist() == [False]
    assert cache.read("EPSG:3763", 2023, "t", extra_rows, extra_cols, ["ae_01"]) is not None
    assert cache.read("EPSG:3763", 2023, "t", extra_rows, extra_cols, COLUMNS) is None
    # a column not cached, a column of no source, another year, an unreadable file: every cell is missing
    assert cache.missing("EPSG:3763", 2023, "t", rows, cols, ["ae_00", "ae_02"]).all()
    assert cache.missing("EPSG:3763", 2023, "t", rows, cols, ["s2_red"]).all()
    assert cache.missing("EPSG:3763", 2024, "t", rows, cols).all()
    cache.path("te_", "EPSG:3763", 2023, "t").write_bytes(b"not a parquet file")
    assert cache.missing("EPSG:3763", 2023, "t", rows, cols).all()
    assert not cache.missing("EPSG:3763", 2023, "t", rows, cols, ["ae_00"]).any()


def test_new_cells_are_added_and_cells_read_again_replace_the_old(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path)
    first_rows, first_cols = np.array([5, 5, 6]), np.array([1, 2, 1])
    cache.write("EPSG:3763", 2023, "t", first_rows, first_cols, _table(first_rows, first_cols))
    rows, cols = np.array([6, 7]), np.array([1, 1])
    again = _table(rows, cols) + 0.5
    cache.write("EPSG:3763", 2023, "t", rows, cols, again)
    every = cache.read("EPSG:3763", 2023, "t", np.array([5, 5, 6, 7]), np.array([1, 2, 1, 1]), COLUMNS)
    assert every is not None and len(every) == 4
    assert every.iloc[2].tolist() == again.iloc[0].tolist() and every.iloc[0].tolist() == _table(
        first_rows, first_cols).iloc[0].tolist()
    stored = pd.read_parquet(cache.path("ae_", "EPSG:3763", 2023, "t"))
    assert stored[["row", "col"]].values.tolist() == [[5, 1], [5, 2], [6, 1], [7, 1]]  # one row per cell, sorted
    import pyarrow.parquet as pq

    column = pq.ParquetFile(cache.path("te_", "EPSG:3763", 2023, "t")).metadata.row_group(0).column(2)
    assert column.path_in_schema == "te_000" and not any("DICTIONARY" in e for e in column.encodings)


def test_a_file_that_cannot_be_read_or_of_another_layout_counts_as_absent(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path)
    rows, cols = np.array([0]), np.array([0])
    cache.write("EPSG:3763", 2023, "t", rows, cols, _table(rows, cols))
    broken = cache.path("te_", "EPSG:3763", 2023, "t")
    broken.write_bytes(b"not a parquet file")
    assert cache.read("EPSG:3763", 2023, "t", rows, cols, COLUMNS) is None
    cache.write("EPSG:3763", 2023, "t", rows, cols, _table(rows, cols))  # written again in full
    assert cache.read("EPSG:3763", 2023, "t", rows, cols, COLUMNS) is not None
    other = EmbeddingCache(tmp_path, cell_m=20.0)  # another cell size: another lattice
    assert other.read("EPSG:3763", 2023, "t", rows, cols, COLUMNS) is None
    plain = cache.path("ae_", "EPSG:3763", 2023, "t")
    _table(rows, cols).assign(row=rows, col=cols).to_parquet(plain)  # no record of the cache's layout
    assert cache.read("EPSG:3763", 2023, "t", rows, cols, COLUMNS) is None
    assert not list(tmp_path.rglob("*.part"))
