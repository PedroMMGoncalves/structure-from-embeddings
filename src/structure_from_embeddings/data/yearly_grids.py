"""The embeddings of every year (2017-2025) kept at their native 10 m, on the grid of each built landscape.

For each landscape with kept embeddings of its flight year
(``<data root>/<name>/embeddings_10m.npz``), the same grid is read for the
other years and kept in ``<out>/<name>/embeddings_10m_<year>.npz``, in the
same form (``data.embedding_product.save_embeddings``). A year or tile the
source does not have is recorded as ``missing_<year>.txt`` and not asked
again; a failed read (network) is logged and tried again on the next run. A
rerun skips what exists; one landscape and year at a time, with the retries
of ``data.embeddings.read_year``. The run stops when the disk of ``out`` has
less than ``min_free_gb`` free or when ``<out>/STOP`` exists. Every event is
also appended to ``<out>/status.txt``.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from .landscapes import Landscape

MIN_FREE_GB = 40.0
READ_RETRIES = 2  # the retries of each year's read, as the runs of the reserve used
STOP_FILE = "STOP"


def keep_yearly_embeddings(
    landscapes: Iterable[Landscape],
    data_roots: Sequence[Path],
    out: Path,
    *,
    check: bool = False,
    min_free_gb: float = MIN_FREE_GB,
    log: Callable[[str], None] = print,
) -> int:
    """Keep the other years of every landscape whose flight year is kept under a data root; the files written.

    ``check``: read the flight year again and compare it with the kept file;
    nothing is written.
    """
    from ..base.constants import EMBEDDING_YEARS
    from ..base.errors import ConfigError, DataError
    from ..base.files import write_text_atomic
    from ..geo.grid import EMBEDDING_PIXEL_M, embedding_grid
    from .embedding_product import EMBEDDINGS_FILE, read_embeddings, save_embeddings
    from .embeddings import read_year

    out.mkdir(parents=True, exist_ok=True)
    status = out / "status.txt"

    def note(text: str) -> None:
        with status.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%F %T')} {text}\n")
        log(text)

    written = 0
    for ls in landscapes:
        kept = next((root / ls.name / EMBEDDINGS_FILE for root in data_roots
                     if (root / ls.name / EMBEDDINGS_FILE).is_file()), None)
        found = read_embeddings(kept) if kept is not None else None
        if found is None:
            continue
        ae0, te0, record = found
        rows, cols = ae0.shape[1], ae0.shape[2]  # pixels of 10 m
        transform, height, width, bounds, _ = embedding_grid(record["left"], record["top"], rows, cols,
                                                             EMBEDDING_PIXEL_M)
        if (height, width) != (rows, cols):
            note(f"{ls.name}: grid {height}x{width} differs from the kept {rows}x{cols}; skipped")
            continue
        if check:
            ae, te = read_year(ls, record["year"], bounds, transform, height, width, READ_RETRIES, log)
            note(f"{ls.name} {record['year']}: AlphaEarth equal {np.array_equal(ae, ae0, equal_nan=True)}, "
                 f"TESSERA equal {np.array_equal(te, te0, equal_nan=True)}")
            continue
        del ae0, te0
        for year in EMBEDDING_YEARS:
            target = out / ls.name / f"embeddings_10m_{year}.npz"
            if year == record["year"] or target.exists() or (out / ls.name / f"missing_{year}.txt").exists():
                continue
            if (out / STOP_FILE).exists():
                note("stopped by STOP file")
                return written
            free = shutil.disk_usage(out).free / 1e9
            if free < min_free_gb:
                note(f"stopped: {free:.0f} GB free, below {min_free_gb:g}")
                return written
            t0 = time.time()
            try:
                ae, te = read_year(ls, year, bounds, transform, height, width, READ_RETRIES, log)
            except (DataError, ConfigError) as exc:  # a year or tile the source does not have
                (out / ls.name).mkdir(parents=True, exist_ok=True)
                write_text_atomic(out / ls.name / f"missing_{year}.txt", str(exc))
                note(f"{ls.name} {year}: missing ({str(exc)[:120]})")
                continue
            except Exception as exc:  # noqa: BLE001 - network: logged, tried again on the next run
                note(f"{ls.name} {year}: failed ({type(exc).__name__}: {str(exc)[:120]})")
                continue
            save_embeddings(target, ae, te, left=record["left"], top=record["top"], year=year)
            written += 1
            share = float(np.isfinite(ae[0]).mean()), float(np.isfinite(te[0]).mean())
            note(f"{ls.name} {year}: {target.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f} s, "
                 f"valid AlphaEarth {share[0]:.3f}, TESSERA {share[1]:.3f}, free {free:.0f} GB")
    note("end")
    return written


__all__ = ["MIN_FREE_GB", "READ_RETRIES", "STOP_FILE", "keep_yearly_embeddings"]
