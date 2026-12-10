"""The embeddings of a landscape kept at their native 10 m on its grid, in the form the sources deliver (#93).

Both sources are quantised to 8 bits: AlphaEarth as signed codes with a fixed
curve (``catalog.alphaearth.dequantize_embeddings``), TESSERA as signed codes
with a scale per pixel (``float32(code) * scale``). The grids a build reads
(``data.embeddings.alphaearth_grid`` and ``tessera_grid``: float32, the 10 m
grid of the landscape, nearest-neighbour resampled) are stored back as those
codes and scales, and the codes are kept only where they give every value of
the grid back bit for bit (``pack``); a value they do not give back keeps
its float32 (a whole AlphaEarth grid, or the TESSERA pixels concerned). So
``unpack(pack(grids))`` is the grids read, and the tables of 10, 20 and 40 m
made from them are those made from the grids (``kept_embedding_table``).

``<landscape>/embeddings_10m.npz``: ``ae`` (int8, 64 x rows x columns; -128
no data) or ``ae_float`` (float32), ``te`` (int8, 128 x rows x columns),
``te_scale`` (float32, rows x columns; NaN no data), ``te_index`` and
``te_float`` (the pixels kept as float32), ``left``, ``top``, ``year``. The
codes, close to noise, are compressed by bzip2 (an eighth fewer bytes than
deflate, arga 47 against 53 MB), the rest by deflate; ``np.load`` reads both.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from ..base.files import atomic_path

EMBEDDINGS_FILE = "embeddings_10m.npz"
NO_CODE = -128
CODES = ("ae", "te")  # the int8 codes, compressed by bzip2


def _alphaearth_curve() -> np.ndarray:
    from ..catalog.alphaearth import dequantize_embeddings  # noqa: PLC0415

    return dequantize_embeddings(np.arange(-127, 128, dtype=np.int64)).astype(np.float32)


def pack_alphaearth(grid: np.ndarray) -> dict[str, np.ndarray]:
    """The codes of an AlphaEarth grid when they give it back exactly, else the grid itself."""
    curve = _alphaearth_curve()
    values = np.asarray(grid, np.float32)
    finite = np.isfinite(values)
    index = np.clip(np.searchsorted(curve, np.where(finite, values, 0.0)), 0, curve.size - 1)
    below = np.clip(index - 1, 0, curve.size - 1)
    index = np.where(np.abs(curve[below] - values) < np.abs(curve[index] - values), below, index)
    codes = np.where(finite, index - 127, NO_CODE).astype(np.int8)
    back = unpack_alphaearth({"ae": codes})
    if np.array_equal(back, values, equal_nan=True):
        return {"ae": codes}
    return {"ae_float": values}


def unpack_alphaearth(arrays: Any) -> np.ndarray:
    if "ae_float" in arrays:
        return np.asarray(arrays["ae_float"], np.float32)
    codes = np.asarray(arrays["ae"], np.int64)
    curve = _alphaearth_curve()
    out = curve[np.clip(codes + 127, 0, curve.size - 1)]
    return np.where(codes == NO_CODE, np.float32(np.nan), out).astype(np.float32)


def pack_tessera(grid: np.ndarray) -> dict[str, np.ndarray]:
    """The codes and per-pixel scales of a TESSERA grid; the pixels they do not give back exactly stay float32."""
    values = np.asarray(grid, np.float32)
    bands, rows, cols = values.shape
    flat = values.reshape(bands, -1)
    empty = ~np.isfinite(flat).any(axis=0)
    with np.errstate(all="ignore"):
        largest = np.nanmax(np.abs(np.where(np.isfinite(flat), flat, 0.0)), axis=0)
    first = (largest.astype(np.float64) / 127.0).astype(np.float32)
    codes = np.zeros(flat.shape, np.int8)
    scale = np.full(flat.shape[1], np.nan, np.float32)
    left = ~empty
    for step in (0, 1, -1, 2, -2):
        if not left.any():
            break
        candidate = first.copy()
        for _ in range(abs(step)):
            candidate = np.nextafter(candidate, np.float32(np.inf if step > 0 else -np.inf)).astype(np.float32)
        with np.errstate(all="ignore"):
            guess = np.clip(np.rint(flat / np.where(candidate > 0, candidate, 1.0)), -127, 127)
        guess = np.where(np.isfinite(guess), guess, 0.0)
        back = guess.astype(np.int8).astype(np.float32) * candidate
        exact = left & (back == flat).all(axis=0)
        codes[:, exact] = guess[:, exact].astype(np.int8)
        scale[exact] = candidate[exact]
        left &= ~exact
    index = np.flatnonzero(left)
    return {"te": codes.reshape(bands, rows, cols), "te_scale": scale.reshape(rows, cols),
            "te_index": index.astype(np.int64), "te_float": flat[:, index].T.copy()}


def unpack_tessera(arrays: Any) -> np.ndarray:
    codes = np.asarray(arrays["te"])
    bands, rows, cols = codes.shape
    scale = np.asarray(arrays["te_scale"], np.float32).reshape(-1)
    valid = np.isfinite(scale)
    flat = codes.reshape(bands, -1).astype(np.float32) * np.where(valid, scale, np.float32(0.0))
    flat[:, ~valid] = np.nan
    index = np.asarray(arrays["te_index"], np.int64)
    if index.size:
        flat[:, index] = np.asarray(arrays["te_float"], np.float32).T
    return flat.reshape(bands, rows, cols)


def save_embeddings(path: Path, ae: np.ndarray, te: np.ndarray, *, left: float, top: float, year: int) -> Path:
    """Keep the two grids of a landscape (``pack``), through a ``.part`` file."""
    arrays = {**pack_alphaearth(ae), **pack_tessera(te), "left": np.array([left]), "top": np.array([top]),
              "year": np.array([year])}
    digest = hashlib.sha256()
    for name in sorted(arrays):
        digest.update(name.encode() + np.ascontiguousarray(arrays[name]).tobytes())
    arrays["stamp"] = np.array([digest.hexdigest()])  # of what it holds: the tables made from it name it
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part, zipfile.ZipFile(part, "w", allowZip64=True) as archive:
        for name, values in arrays.items():
            member = zipfile.ZipInfo(f"{name}.npy")
            member.compress_type = zipfile.ZIP_BZIP2 if name in CODES else zipfile.ZIP_DEFLATED
            with archive.open(member, "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asanyarray(values), allow_pickle=False)
    return path


def embeddings_stamp(path: Path) -> dict[str, Any] | None:
    """The stamp of the kept grids (a digest of what they hold), their year and origin, read without the grids;
    None without kept grids."""
    if not path.is_file():
        return None
    with np.load(path) as stored:
        return {"stamp": str(stored["stamp"][0]) if "stamp" in stored.files else None,
                "year": int(stored["year"][0]), "left": float(stored["left"][0]), "top": float(stored["top"][0])}


def read_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """The kept grids of a landscape (AlphaEarth, TESSERA) and their record, or None."""
    if not path.is_file():
        return None
    with np.load(path) as stored:
        record = {"left": float(stored["left"][0]), "top": float(stored["top"][0]), "year": int(stored["year"][0])}
        return unpack_alphaearth(stored), unpack_tessera(stored), record


def landscape_embeddings(path: Path, rows: np.ndarray, cols: np.ndarray, *, left: float, top: float, n_rows: int,
                         n_cols: int, year: int, crs: str, reuse: bool = True) -> Any:
    """The embedding columns of the 40 m cells at ``rows``/``cols``: from the grids kept in ``path`` when they
    are of ``year`` on this grid (the values a read gives, ``kept_embedding_table``) and ``reuse``, else read
    and kept there (``data.embeddings.embedding_table``)."""
    from ..geo.grid import CELL_SIZE_M, EMBEDDING_PIXEL_M  # noqa: PLC0415
    from . import embeddings as readers  # noqa: PLC0415

    found = read_embeddings(path) if reuse else None
    factor = round(CELL_SIZE_M / EMBEDDING_PIXEL_M)
    if found is not None and found[2] == {"left": left, "top": top, "year": int(year)} and \
            found[0].shape[1:] == (n_rows * factor, n_cols * factor):
        return kept_embedding_table(path, rows, cols, CELL_SIZE_M)
    return readers.embedding_table(rows, cols, left=left, top=top, n_rows=n_rows, n_cols=n_cols, year=year,
                                   cell_m=CELL_SIZE_M, crs=crs, keep=path)


def kept_embedding_table(path: Path, rows: np.ndarray, cols: np.ndarray, cell_m: float) -> Any:
    """The embedding columns of the cells at ``rows``/``cols`` of ``cell_m`` from the kept grids, as
    ``data.embeddings.embedding_table`` gives them; None without kept grids."""
    from ..geo.grid import EMBEDDING_PIXEL_M, cell_means  # noqa: PLC0415
    from .embeddings import ALPHAEARTH_COLUMNS, TESSERA_COLUMNS  # noqa: PLC0415

    found = read_embeddings(path)
    if found is None:
        return None
    import pandas as pd  # noqa: PLC0415

    ae, te, _record = found
    factor = round(cell_m / EMBEDDING_PIXEL_M)
    values = np.hstack([cell_means(ae, rows, cols, factor), cell_means(te, rows, cols, factor)])
    return pd.DataFrame(values, columns=[*ALPHAEARTH_COLUMNS, *TESSERA_COLUMNS])


__all__ = ["EMBEDDINGS_FILE", "kept_embedding_table", "pack_alphaearth", "pack_tessera", "read_embeddings",
           "save_embeddings", "unpack_alphaearth", "unpack_tessera"]
