"""The embedding cache (SPEC_v1 5.3): the cell means of the embeddings of each tile, kept for any later run.

``<workspace>/cache/embeddings/<source>/<version>/<crs>/<year>/<tile>.parquet``
holds, for one embedding source, the cells of one tile that runs have read:
their indices on the cell lattice of the grid CRS (``row``, ``col``: the
cell's top and left edges divided by the cell size, so a cell has the same
key in every study area) and the cell means of the source's columns as
``data.embeddings.embedding_table`` gives them, NaN where the source has no
data there. A run whose cells of a tile are all in the cache, for every
source of its model's inputs, reads nothing for that tile; otherwise it reads
its cells and adds them to the files (``missing`` tells, from the keys alone,
which cells a read would lack). Files go through a part file; one that
cannot be read, or that another layout of the cache wrote, counts as absent
and is written again.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..base.files import atomic_path
from ..geo.grid import CELL_SIZE_M

CACHE_SCHEMA = 1
EMBEDDING_CACHE_FOLDER = ("cache", "embeddings")  # under the workspace
# by column prefix (data.embeddings): the source's folder and the version of its data
CACHE_SOURCES: dict[str, tuple[str, str]] = {"ae_": ("alphaearth", "v1"), "te_": ("tessera", "v1")}
META_KEY = b"sfe_embedding_cache"
_AUTHORITY_CODE = re.compile(r"^[A-Za-z]+:\d+$")


def cache_root(workspace: str | Path | None) -> Path | None:
    """``<workspace>/cache/embeddings``, or None without a workspace (nothing is cached)."""
    return None if workspace is None else Path(workspace).joinpath(*EMBEDDING_CACHE_FOLDER)


def crs_folder(crs: str) -> str:
    """The folder of a grid CRS: ``EPSG_25830`` for an authority code, ``wkt-<sha256>`` for a WKT."""
    if _AUTHORITY_CODE.match(crs.strip()):
        return crs.strip().replace(":", "_")
    return "wkt-" + hashlib.sha256(crs.encode("utf-8")).hexdigest()[:16]


def source_of(column: str) -> str | None:
    """The prefix of ``CACHE_SOURCES`` a column belongs to, or None."""
    return next((prefix for prefix in CACHE_SOURCES if column.startswith(prefix)), None)


def _keys(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """One int64 per cell from its lattice row and column (each within 31 bits, signed)."""
    return (np.asarray(rows, dtype=np.int64) << 32) | (np.asarray(cols, dtype=np.int64) & 0xFFFFFFFF)


class EmbeddingCache:
    """The cell means of the embeddings per source, grid CRS, year and tile, under ``root``."""

    def __init__(self, root: str | Path, cell_m: float = CELL_SIZE_M) -> None:
        self.root = Path(root)
        self.cell_m = float(cell_m)

    def cog_folder(self) -> Path:
        """``<root>/alphaearth/v1/cogs``: the AlphaEarth header index and bytes kept for later reads
        (``catalog.alphaearth_reader``), beside the cell means of the source."""
        source, version = CACHE_SOURCES["ae_"]
        return self.root / source / version / "cogs"

    def path(self, prefix: str, crs: str, year: int, tile: str) -> Path:
        source, version = CACHE_SOURCES[prefix]
        return self.root / source / version / crs_folder(crs) / str(int(year)) / f"{tile}.parquet"

    def _meta(self, prefix: str) -> dict[str, object]:
        source, version = CACHE_SOURCES[prefix]
        return {"schema": CACHE_SCHEMA, "source": source, "version": version, "cell_m": self.cell_m}

    def _load(self, path: Path, prefix: str, columns: Sequence[str] | None = None, *,
              keys_only: bool = False) -> pd.DataFrame | None:
        """The cached cells of one file: ``row``, ``col`` and ``columns`` (every column when None).

        None when the file is absent, unreadable, of another layout or
        without one of ``columns``. With ``keys_only`` only ``row`` and ``col``
        are read, once the file is known to hold ``columns``.
        """
        import pyarrow.parquet as pq  # noqa: PLC0415

        if not path.is_file():
            return None
        try:
            schema = pq.read_schema(path)
            meta = json.loads((schema.metadata or {}).get(META_KEY, b"{}"))
            if meta != self._meta(prefix) or not {"row", "col", *(columns or ())} <= set(schema.names):
                return None
            wanted = ["row", "col"] if keys_only else None if columns is None else ["row", "col", *columns]
            frame: pd.DataFrame = pq.read_table(path, columns=wanted).to_pandas()
        except (OSError, ValueError, TypeError):  # pyarrow's errors derive from these
            return None
        return frame

    @staticmethod
    def _sources(columns: Sequence[str] | None) -> list[str | None]:
        """The prefixes of ``CACHE_SOURCES`` that ``columns`` need (all of them for None; None for a column of none)."""
        return list(CACHE_SOURCES) if columns is None else list(dict.fromkeys(source_of(c) for c in columns))

    def missing(self, crs: str, year: int, tile: str, rows: np.ndarray, cols: np.ndarray,
                columns: Sequence[str] | None = None) -> np.ndarray:
        """Per cell at lattice ``rows`` and ``cols``, True where the cache cannot give its ``columns``.

        ``read`` applies the same rule and gives None exactly when one cell
        here is True. ``columns`` None asks for every source of the cache,
        whatever the columns of its files. Only the keys of the files are
        read, so a preflight can ask it of every tile of an area.
        """
        wanted = _keys(rows, cols)
        lacking = np.zeros(wanted.size, dtype=bool)
        for prefix in self._sources(columns):
            if prefix is None:
                return np.ones(wanted.size, dtype=bool)  # a column of no known source is never cached
            needed = None if columns is None else [column for column in columns if column.startswith(prefix)]
            frame = self._load(self.path(prefix, crs, year, tile), prefix, needed, keys_only=True)
            if frame is None:
                return np.ones(wanted.size, dtype=bool)
            lacking |= ~np.isin(wanted, _keys(frame["row"].to_numpy(), frame["col"].to_numpy()))
        return lacking

    def read(self, crs: str, year: int, tile: str, rows: np.ndarray, cols: np.ndarray,
             columns: Sequence[str]) -> pd.DataFrame | None:
        """The ``columns`` of the cells at lattice ``rows`` and ``cols``, in their order; None unless all are cached."""
        wanted = _keys(rows, cols)
        found: dict[str, np.ndarray] = {}
        for prefix in self._sources(columns):
            if prefix is None:
                return None  # a column of no known source is never cached
            needed = [column for column in columns if column.startswith(prefix)]
            frame = self._load(self.path(prefix, crs, year, tile), prefix, needed)
            if frame is None:
                return None
            position = pd.Index(_keys(frame["row"].to_numpy(), frame["col"].to_numpy())).get_indexer(wanted)
            if (position < 0).any():
                return None
            for column in needed:
                found[column] = frame[column].to_numpy()[position]
        return pd.DataFrame({column: found[column] for column in columns})

    def write(self, crs: str, year: int, tile: str, rows: np.ndarray, cols: np.ndarray,
              table: pd.DataFrame) -> list[Path]:
        """Add the cells of ``table`` (one row per cell at lattice ``rows``, ``cols``) to the tile's files.

        Cells cached already keep their place unless ``table`` holds them
        again; a file whose columns differ from the table's is replaced.
        """
        import pyarrow as pa  # noqa: PLC0415
        import pyarrow.parquet as pq  # noqa: PLC0415

        keys = _keys(rows, cols)
        written = []
        for prefix in CACHE_SOURCES:
            columns = [str(column) for column in table.columns if str(column).startswith(prefix)]
            if not columns:
                continue
            new = pd.DataFrame({"row": np.asarray(rows, dtype=np.int64), "col": np.asarray(cols, dtype=np.int64),
                                **{column: table[column].to_numpy() for column in columns}})
            path = self.path(prefix, crs, year, tile)
            old = self._load(path, prefix)
            if old is not None and [c for c in old.columns if c not in ("row", "col")] == columns:
                kept = ~np.isin(_keys(old["row"].to_numpy(), old["col"].to_numpy()), keys)
                new = pd.concat([old[kept], new], ignore_index=True)
            new = new.sort_values(["row", "col"], kind="stable").reset_index(drop=True)
            arrow = pa.Table.from_pandas(new, preserve_index=False)
            arrow = arrow.replace_schema_metadata({META_KEY: json.dumps(self._meta(prefix)).encode("utf-8")})
            path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_path(path) as part:
                pq.write_table(arrow, part, use_dictionary=False)  # embeddings rarely repeat: a third smaller
            written.append(path)
        return written


__all__ = ["CACHE_SCHEMA", "CACHE_SOURCES", "EMBEDDING_CACHE_FOLDER", "EmbeddingCache", "cache_root", "crs_folder",
           "source_of"]
