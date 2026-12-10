"""Constants shared by several layers, importable without numpy (the CLI reads them at start)."""

from __future__ import annotations

EMBEDDING_YEARS = range(2017, 2026)  # the years AlphaEarth and TESSERA cover, 2017-2025 inclusive
PT_TM06 = "EPSG:3763"  # ETRS89 / Portugal TM06: the CRS of the Portuguese landscapes and of COS
BUFFER_M = 500.0  # metres kept between every training cell and the cells a held-out test predicts

__all__ = ["BUFFER_M", "EMBEDDING_YEARS", "PT_TM06"]
