"""The disk budget of downloads (SPEC_v1 5.1.5): the free disk above the reserve, and the download cap.

``need`` is what a step will write: the bytes still to download (from the
index, else the entry's ``bytes_per_km2`` times the tile footprint) plus the
tables, products and temporary files the caller adds. Per drive,
``free - reserve >= need`` is checked before the first byte (`Budget.require`)
and again before each file (`Budget.claim`, which also counts the files being
fetched at the same time). ``--max-download-gb`` caps the total download unless
it is allowed (`check_download_cap`). A refusal is a ResourceError (exit 4)
that gives the numbers.
"""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..base.errors import ResourceError
from .indexes import Tile
from .providers import Provider

GB = 1e9


def estimate_bytes(tile: Tile, provider: Provider) -> int | None:
    """The size of a tile: from the index, else ``bytes_per_km2`` times its footprint; None when unknown."""
    if tile.bytes is not None:
        return int(tile.bytes)
    if provider.bytes_per_km2 is None:
        return None
    km2 = max(tile.bounds[2] - tile.bounds[0], 0.0) * max(tile.bounds[3] - tile.bounds[1], 0.0) / 1e6
    return int(provider.bytes_per_km2 * km2)


def check_download_cap(nbytes: float, max_gb: float | None, *, allowed: bool = False) -> None:
    """ResourceError (exit 4) when ``nbytes`` to download is above ``--max-download-gb`` and not allowed."""
    if max_gb is None or allowed or nbytes <= max_gb * GB:
        return
    raise ResourceError(f"{nbytes / GB:.1f} GB to download is above the {max_gb:g} GB budget: raise "
                        "--max-download-gb, or allow a download above the budget (--allow-above-budget, the Allow "
                        "tick of the tool)")


class Budget:
    """The disk a run may use: per drive, the free space above the reserve, less what transfers have claimed."""

    def __init__(self, reserve_gb: float = 20.0, usage: Callable[[str], Any] | None = None) -> None:
        self.reserve_gb = float(reserve_gb)
        self.usage = usage or shutil.disk_usage  # looked up now, not at import
        self._claimed: dict[str, int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _anchor(folder: Path) -> Path:
        folder = Path(folder).resolve()
        while not folder.exists() and folder.parent != folder:
            folder = folder.parent
        return folder

    @staticmethod
    def drive(folder: Path) -> str:
        """The drive of a folder (``E:``), or its root elsewhere."""
        resolved = Path(folder).resolve()
        return os.path.splitdrive(str(resolved))[0] or resolved.anchor

    def available(self, folder: Path) -> float:
        """Bytes free above the reserve on the drive of ``folder``, less the claims of running transfers."""
        free = float(self.usage(str(self._anchor(folder))).free)
        return free - self.reserve_gb * GB - self._claimed.get(self.drive(folder), 0)

    def require(self, folder: Path, need: float) -> None:
        """ResourceError (exit 4) with the numbers when ``need`` bytes do not fit (5.1.5, before the first byte)."""
        room = self.available(folder)
        if need > room:
            raise ResourceError(f"Disk: {need / GB:.1f} GB needed on {self.drive(folder)}, {max(room, 0.0) / GB:.1f} "
                                f"GB free above the reserve of {self.reserve_gb:g} GB: free space, lower the reserve "
                                "(0.1 Check Settings) or choose a workspace on another drive")

    def claim(self, folder: Path, nbytes: int) -> bool:
        """Claim the room of one file before it is fetched; False when it does not fit."""
        with self._lock:
            if nbytes > self.available(folder):
                return False
            key = self.drive(folder)
            self._claimed[key] = self._claimed.get(key, 0) + int(nbytes)
            return True

    def release(self, folder: Path, nbytes: int) -> None:
        with self._lock:
            key = self.drive(folder)
            self._claimed[key] = max(self._claimed.get(key, 0) - int(nbytes), 0)


__all__ = ["GB", "Budget", "check_download_cap", "estimate_bytes"]
