"""Running the variants: the fit of one name, the worker that takes the variants left, and the confirmation runs.

A fit asked by name (``fit_named``, and the confirmation and transfer
runs) waits for its memory as the worker does.

Several workers may run at once on one work folder (in parallel sessions):
a worker claims a variant by making the folder ``claims/<name>`` (made by
one process only), and skips a variant whose predictions exist, whose
``needs`` are missing or that another worker claimed. Before a fit it waits
until the memory a process can still take (``base.machine.free_memory_gib``:
on Windows the smaller of the free physical memory and the free commit) is
at least the variant's ``gb`` (default 14) plus 4 GiB; it never starts a fit
without it. A ``MemoryError`` gives the claim back, so that a later pass
takes the variant again; any other error leaves the claim and stops the
worker. A file ``STOP_BATTERY`` in the work folder stops every worker before
its next fit, giving back the claim it holds.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ...base.errors import ConfigError
from .roots import base_file
from .variants import Catalogue, hat_name

DEFAULT_GB = 14  # memory of a fit whose variant does not say
SPARE_GB = 4  # kept free beyond the variant's own memory
POLL_SECONDS = 60
AFTER_MEMORY_ERROR_SECONDS = 600
STOP_FILE = "STOP_BATTERY"

Log = Callable[[str], None]
Fit = Callable[[Path, str, Catalogue, Log], Path | None]


def fit_variant(work: Path, name: str, catalogue: Catalogue, log: Log = print) -> Path | None:
    """Fit the variant, confirmation run or reference ``name``; the file of its predictions (None: derived)."""
    spec = catalogue.spec(name)
    kind = spec.get("kind", "trees")
    if kind == "derived":
        log(f"{name} is written by another variant; nothing to fit")
        return None
    late = catalogue.reserve_late  # trained on, never in the fixed order of the reserve
    if kind == "mlp":
        from .network import fit_network

        return fit_network(work, name, spec, log, late=late)
    if kind == "temporal":
        from .temporal import fit_temporal

        return fit_temporal(work, name, spec, log, late=late)
    from . import trees

    if kind == "reference":
        return trees.fit_reference(work, name, spec, log, late=late)
    fits: dict[str, Callable[[Path, str, Mapping[str, Any], Log], Path]] = {
        "trees": trees.fit_trees, "fine": trees.fit_fine}
    if kind not in fits:
        raise ConfigError(f"variant {name!r}: unknown kind {kind!r}")
    return fits[kind](work, name, spec, log)


def claim(work: Path, name: str) -> bool:
    """Claim the variant for this process (``claims/<name>``); False when another process holds it."""
    (work / "claims").mkdir(parents=True, exist_ok=True)
    try:
        (work / "claims" / name).mkdir()
    except FileExistsError:
        return False
    return True


def release(work: Path, name: str) -> None:
    """Give a claim back."""
    (work / "claims" / name).rmdir()


def stopped(work: Path) -> bool:
    """Whether the work folder asks every worker to stop (``STOP_BATTERY``)."""
    return (work / STOP_FILE).exists()


def wait_for_memory(need_gb: float, *, free: Callable[[], float | None], sleep: Callable[[float], Any],
                    stop: Callable[[], bool], log: Log, label: str = "") -> bool:
    """Wait until ``free()`` reaches ``need_gb``; False when ``stop()`` asks to stop first.

    The memory is checked every ``POLL_SECONDS`` and the wait reported every
    30 checks. When the free memory cannot be read (``free()`` is None) the
    fit is not held back.
    """
    waited = 0
    while True:
        now = free()
        if now is None:
            log(f"{label}: the free memory cannot be read; not waiting")
            return True
        if now >= need_gb:
            return True
        if waited % 30 == 0:
            log(f"{label}: waiting for {need_gb:g} GB free, {now:.1f} now")
        sleep(POLL_SECONDS)
        waited += 1
        if stop():
            return False


def default_free() -> float | None:
    """The memory a new process can take now, in GiB."""
    from ...base.machine import free_memory_gib

    return free_memory_gib()


def run_worker(work: Path, catalogue: Catalogue, *, fit: Fit = fit_variant, free: Callable[[], float | None] | None = None,
               sleep: Callable[[float], Any] = time.sleep, log: Log = print) -> list[str]:
    """Take, in order, every variant nobody has fitted or claimed, until none is left; the names fitted."""
    work.mkdir(parents=True, exist_ok=True)
    done: list[str] = []
    for name, spec in catalogue.variants.items():
        if (work / hat_name(name, spec)).exists() or spec.get("kind") == "derived":
            continue
        if not all(base_file(work, f).exists() for f in spec.get("needs", ())):
            continue
        if not claim(work, name):
            continue
        if stopped(work):
            release(work, name)
            return done
        need = spec.get("gb", DEFAULT_GB)  # nothing starts without the memory it will take, and some to spare
        if not wait_for_memory(need + SPARE_GB, free=free or default_free, sleep=sleep, stop=lambda: stopped(work), log=log, label=name):
            release(work, name)
            return done
        try:
            fit(work, name, catalogue, log)
        except MemoryError:  # the claim is given back: another pass takes the variant
            log(f"{name}: out of memory, claim released")
            release(work, name)
            sleep(AFTER_MEMORY_ERROR_SECONDS)
            continue
        done.append(name)
    return done


def fit_named(work: Path, name: str, catalogue: Catalogue, *, fit: Fit = fit_variant,
              free: Callable[[], float | None] | None = None, sleep: Callable[[float], Any] = time.sleep,
              log: Log = print) -> Path | None:
    """Fit ``name`` once the memory it needs (``gb`` + 4 GiB) is free, as the worker does; None when
    ``STOP_BATTERY`` stopped the wait (or the variant is derived)."""
    spec = catalogue.spec(name)
    need = spec.get("gb", DEFAULT_GB) + SPARE_GB
    if not wait_for_memory(need, free=free or default_free, sleep=sleep, stop=lambda: stopped(work), log=log, label=name):
        log(f"{name}: {STOP_FILE} found, not fitted")
        return None
    return fit(work, name, catalogue, log)


def _run_missing(work: Path, catalogue: Catalogue, group: dict[str, dict[str, Any]], fit: Fit,
                 free: Callable[[], float | None] | None, sleep: Callable[[float], Any], log: Log) -> list[str]:
    done: list[str] = []
    for name, spec in group.items():
        if (work / hat_name(name, spec)).exists():
            continue
        if fit_named(work, name, catalogue, fit=fit, free=free, sleep=sleep, log=log) is None:
            break
        done.append(name)
    return done


def run_confirm(work: Path, catalogue: Catalogue, *, fit: Fit = fit_variant, free: Callable[[], float | None] | None = None,
                sleep: Callable[[float], Any] = time.sleep, log: Log = print) -> list[str]:
    """Fit, in order, every confirmation run whose predictions are missing; the names fitted."""
    return _run_missing(work, catalogue, catalogue.confirm, fit, free, sleep, log)


def run_transfer(work: Path, catalogue: Catalogue, *, fit: Fit = fit_variant, free: Callable[[], float | None] | None = None,
                 sleep: Callable[[float], Any] = time.sleep, log: Log = print) -> list[str]:
    """Fit, in order, every transfer run whose predictions are missing; the names fitted."""
    return _run_missing(work, catalogue, catalogue.transfer, fit, free, sleep, log)


__all__ = [
    "AFTER_MEMORY_ERROR_SECONDS",
    "DEFAULT_GB",
    "POLL_SECONDS",
    "SPARE_GB",
    "STOP_FILE",
    "claim",
    "default_free",
    "fit_named",
    "fit_variant",
    "release",
    "run_confirm",
    "run_transfer",
    "run_worker",
    "stopped",
    "wait_for_memory",
]
