"""The embedding sources a product records for its map sheet."""

from __future__ import annotations

from structure_from_embeddings.data.attribution import EMBEDDING_SOURCES, embedding_record
from structure_from_embeddings.data.embeddings import (
    ALPHAEARTH_COLUMNS,
    EMBEDDING_PREFIXES,
    TESSERA_COLUMNS,
)


def test_every_embedding_prefix_has_a_source() -> None:
    assert set(EMBEDDING_SOURCES) == set(EMBEDDING_PREFIXES)


def test_the_record_counts_the_columns_of_each_source() -> None:
    record = embedding_record([*TESSERA_COLUMNS, *ALPHAEARTH_COLUMNS, "slope"])
    assert [(e["prefix"], e["columns"]) for e in record] == [("ae_", 64), ("te_", 128), (None, 1)]
    assert record[0]["licence"] == "CC BY 4.0" and record[1]["licence"] == "CC0"
    assert embedding_record(ALPHAEARTH_COLUMNS[:3]) == [{**EMBEDDING_SOURCES["ae_"], "prefix": "ae_", "columns": 3}]
    assert embedding_record([]) == []
