"""Who made the inputs of a product, and under which licence: the embedding sources the package reads.

A product records its embeddings (``embedding_record``) so that its map sheet
can name them and their licence. The sources are known by the prefix of
their columns (``data.embeddings``). The licences are those the source
repositories of the datasets state (docs/CREDITS.md).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

# by column prefix: the dataset, who produces it, and its licence as docs/CREDITS.md records it
EMBEDDING_SOURCES: dict[str, dict[str, str | None]] = {
    "ae_": {"source": "AlphaEarth Foundations Satellite Embedding", "by": "Google and Google DeepMind",
            "licence": "CC BY 4.0"},
    "te_": {"source": "TESSERA embeddings", "by": "University of Cambridge", "licence": "CC0"},
}


def embedding_record(columns: Iterable[str]) -> list[dict[str, Any]]:
    """The embedding sources of a model's input columns, in the order of ``EMBEDDING_SOURCES``, with their counts.

    Columns of no known source are counted under ``other`` (source None).
    """
    names = list(columns)
    found: list[dict[str, Any]] = []
    for prefix, source in EMBEDDING_SOURCES.items():
        count = sum(1 for name in names if name.startswith(prefix))
        if count:
            found.append({**source, "prefix": prefix, "columns": count})
    other = sum(1 for name in names if not name.startswith(tuple(EMBEDDING_SOURCES)))
    if other:
        found.append({"source": None, "by": None, "licence": None, "prefix": None, "columns": other})
    return found


__all__ = ["EMBEDDING_SOURCES", "embedding_record"]
