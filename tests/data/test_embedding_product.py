"""Issue #93: the embeddings kept at their native 10 m, as codes and scales, give the grids back bit for bit."""

from __future__ import annotations

import numpy as np

from structure_from_embeddings.catalog.alphaearth import dequantize_embeddings
from structure_from_embeddings.data.embedding_product import (
    kept_embedding_table,
    pack_alphaearth,
    pack_tessera,
    save_embeddings,
    unpack_alphaearth,
    unpack_tessera,
)
from structure_from_embeddings.geo.grid import cell_means


def _grids(rng: np.random.Generator, rows: int = 12, cols: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Grids as the readers give them: AlphaEarth dequantised from int8 (-128 no data), TESSERA as int8 times a
    scale per pixel (the largest code 127; NaN scale no data)."""
    codes = rng.integers(-128, 128, (64, rows, cols))
    ae = dequantize_embeddings(codes).astype(np.float32)
    raw = rng.normal(0.0, 1.0, (128, rows, cols)).astype(np.float32)
    scale = (np.abs(raw).max(axis=0) / 127.0).astype(np.float32)
    te_codes = np.clip(np.rint(raw / scale), -127, 127).astype(np.int8)
    scale[0, :3] = np.nan  # no data
    te = te_codes.astype(np.float32) * np.where(np.isfinite(scale), scale, 0.0)
    te[:, ~np.isfinite(scale)] = np.nan
    return ae, te


def test_the_codes_give_the_grids_back_bit_for_bit_and_take_a_quarter_of_the_bytes() -> None:
    ae, te = _grids(np.random.default_rng(3))
    packed_ae, packed_te = pack_alphaearth(ae), pack_tessera(te)
    assert "ae" in packed_ae and packed_ae["ae"].dtype == np.int8
    assert packed_te["te"].dtype == np.int8 and packed_te["te_index"].size == 0  # every pixel exact
    assert np.array_equal(unpack_alphaearth(packed_ae), ae, equal_nan=True)
    assert np.array_equal(unpack_tessera(packed_te), te, equal_nan=True)


def test_values_the_codes_cannot_give_back_stay_float32() -> None:
    """Grids of other values (the fakes of the tests and of the harness) are kept as they are."""
    rng = np.random.default_rng(5)
    ae = rng.normal(0, 0.2, (64, 4, 5)).astype(np.float32)
    te = rng.normal(0, 1, (128, 4, 5)).astype(np.float32)
    packed_ae, packed_te = pack_alphaearth(ae), pack_tessera(te)
    assert "ae_float" in packed_ae and packed_te["te_index"].size > 0
    assert np.array_equal(unpack_alphaearth(packed_ae), ae) and np.array_equal(unpack_tessera(packed_te), te)


def test_the_kept_grids_read_back_from_their_file_as_they_were_read(tmp_path) -> None:
    """The grids kept on disk (whatever compresses them: bzip2 for the codes) read back as they were read,
    with their origin and year (review L9: the round trip is pinned, not the compressor)."""
    from structure_from_embeddings.data.embedding_product import read_embeddings

    ae, te = _grids(np.random.default_rng(2))
    path = save_embeddings(tmp_path / "embeddings_10m.npz", ae, te, left=0.0, top=0.0, year=2024)
    found = read_embeddings(path)
    assert found is not None and np.array_equal(found[0], ae, equal_nan=True)
    assert np.array_equal(found[1], te, equal_nan=True) and found[2] == {"left": 0.0, "top": 0.0, "year": 2024}


def test_the_tables_of_every_cell_size_come_from_the_kept_grids(tmp_path) -> None:
    ae, te = _grids(np.random.default_rng(9), rows=8, cols=8)
    path = save_embeddings(tmp_path / "embeddings_10m.npz", ae, te, left=0.0, top=0.0, year=2024)
    rows, cols = np.array([0, 1, 1]), np.array([1, 0, 1])
    for cell_m, factor in ((10.0, 1), (20.0, 2), (40.0, 4)):
        table = kept_embedding_table(path, rows, cols, cell_m)
        np.testing.assert_array_equal(table["ae_00"], cell_means(ae, rows, cols, factor)[:, 0])
        np.testing.assert_array_equal(table["te_127"], cell_means(te, rows, cols, factor)[:, -1])
    assert kept_embedding_table(tmp_path / "none.npz", rows, cols, 10.0) is None


def test_a_table_of_10_m_cells_takes_its_embeddings_from_the_kept_grids(tmp_path) -> None:
    """The 10 and 20 m tables keep their LiDAR columns in Parquet; their embedding columns come from the kept
    grids of the landscape when they are read (``read_main_table``), the values a stored column would hold."""
    import json

    import pandas as pd

    from structure_from_embeddings.data.landscapes import Landscape
    from structure_from_embeddings.data.tables import mark_cell_root, read_main_table

    products, root = tmp_path / "data", tmp_path / "data" / "cells_20m"
    landscape = Landscape("north", "North", 2024, (-8.1, 41.0, -8.0, 41.1))
    ae, te = _grids(np.random.default_rng(4), rows=8, cols=8)
    save_embeddings(products / "north" / "embeddings_10m.npz", ae, te, left=0.0, top=0.0, year=2024)
    mark_cell_root(root, 20, products=products)
    (root / "north" / "targets").mkdir(parents=True)
    from structure_from_embeddings.data.products import products_stamp

    (root / "north" / "targets" / "rules.json").write_text(json.dumps(
        {"cell_size_m": 20.0, "products": str(products / "north"), "made_from": products_stamp(products / "north")}),
        encoding="utf-8")
    pd.DataFrame({"cell_id": ["north:r0:c1", "north:r3:c2"], "row": [0, 3], "col": [1, 2]}).to_parquet(
        root / "north" / "table_20m.parquet", index=False)
    table = read_main_table(landscape, root)
    assert list(table.columns[:3]) == ["cell_id", "row", "col"] and table.shape[1] == 3 + 192
    np.testing.assert_array_equal(table["ae_00"], cell_means(ae, np.array([0, 3]), np.array([1, 2]), 2)[:, 0])
    np.testing.assert_array_equal(table["te_000"], cell_means(te, np.array([0, 3]), np.array([1, 2]), 2)[:, 0])
    # review L7: float64, as the 40 m CSV reads (the values of the float32 grids)
    assert {str(table[c].dtype) for c in table.columns if c.startswith(("ae_", "te_"))} == {"float64"}
