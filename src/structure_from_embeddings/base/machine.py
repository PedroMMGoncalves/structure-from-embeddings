"""What ``sfe config check`` reports about a machine: Python, package, extras, GPU, workspace and threads.

Each fact is a `Row` with a state (``ok``, ``warning`` or ``error``) and,
when it is not ok, the fix. Nothing here makes a network request; torch is
imported only by `gpu_facts`, when it is installed.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .. import __version__

TOOLBOX_CONTRACT = 1  # the command-line contract this package serves to the toolbox (sfe_tools.CONTRACT)
STATES = ("ok", "warning", "error")
SYNCED_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "icloud")
SYNCED_VARIABLES = ("OneDrive", "OneDriveCommercial", "OneDriveConsumer")
SYSTEM_DRIVE_MIN_GB = 50.0  # a workspace on the system drive with less free space than this gets a warning
# the optional extras: the modules each needs and what it is for
EXTRAS: dict[str, tuple[tuple[str, ...], str]] = {
    "geo": (("rasterio", "geopandas", "pyproj", "pyogrio"), "study areas, rasters and maps"),
    "lidar": (("laspy", "lazrs"), "point clouds of LiDAR landscapes"),
    "alphaearth": (("gcsfs",), "AlphaEarth embeddings"),
    "tessera": (("geotessera",), "TESSERA embeddings"),
    "nn": (("torch",), "the neural model families and the GPU"),
    "xgboost": (("xgboost",), "the XGBoost model family"),
    "lightgbm": (("lightgbm",), "the LightGBM model family"),
    "tabm": (("tabm",), "the TabM model family"),
    "figures": (("matplotlib",), "quicklooks, figures and map sheets"),
}
# the extras of the optional model families: install.ps1 does not install them, so their fix is the pip line alone
FAMILY_EXTRAS = ("xgboost", "lightgbm", "tabm")


@dataclass(frozen=True)
class Row:
    """One line of the check: what, its state, its value and, unless it is ok, how to fix it."""

    name: str
    state: str
    value: str
    fix: str = ""

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    def text(self) -> str:
        """``OK       name: value`` (with ``Fix: ...`` when there is one)."""
        line = f"{self.state.upper():8s} {self.name}: {self.value}"
        return f"{line}. Fix: {self.fix}" if self.fix else line


def python_row() -> Row:
    return Row("Python", "ok", f"{platform.python_version()} at {sys.executable}")


def package_row(toolbox_contract: int | None = None) -> Row:
    """The package version and its toolbox contract; an error when the toolbox speaks another contract."""
    value = f"structure-from-embeddings {__version__}, toolbox contract {TOOLBOX_CONTRACT}"
    if toolbox_contract is not None and toolbox_contract != TOOLBOX_CONTRACT:
        return Row("Package", "error",
                   f"Package {__version__} has toolbox contract {TOOLBOX_CONTRACT}; this toolbox needs "
                   f"{toolbox_contract}", "install the matching release")
    return Row("Package", "ok", value)


def extra_rows(find: Callable[[str], Any] = importlib.util.find_spec) -> list[Row]:
    """One row per optional extra: installed, or a warning naming what is missing and what it is for."""
    rows = []
    for extra, (modules, purpose) in EXTRAS.items():
        missing = [name for name in modules if find(name) is None]
        if not missing:
            rows.append(Row(f"Extra {extra}", "ok", f"installed ({purpose})"))
            continue
        fix = f'pip install "structure-from-embeddings[{extra}]"'
        if extra not in FAMILY_EXTRAS:
            fix += " (or run install.ps1 again)"
        rows.append(Row(f"Extra {extra}", "warning", f"{', '.join(missing)} not installed, needed for {purpose}", fix))
    return rows


def gpu_facts() -> dict[str, Any]:
    """torch's version, whether it sees CUDA, and the first GPU's name and memory (all None without torch)."""
    facts: dict[str, Any] = {"torch": None, "cuda": False, "gpu": None, "memory_gb": None}
    if importlib.util.find_spec("torch") is None:
        return facts
    try:
        import torch  # noqa: PLC0415

        facts["torch"] = str(torch.__version__)
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            facts.update(cuda=True, gpu=str(properties.name), memory_gb=round(properties.total_memory / 1e9, 1))
    except Exception as exc:  # noqa: BLE001 - a broken torch is reported, not raised
        facts["error"] = f"{type(exc).__name__}: {exc}"
    return facts


def gpu_rows(facts: dict[str, Any], device: str) -> list[Row]:
    """torch and the GPU, and whether the device setting can be met."""
    if facts.get("error"):
        return [Row("torch", "warning", f"torch does not load ({facts['error']})",
                    "install torch again (install.ps1), or use the CPU families")]
    if facts["torch"] is None:
        rows = [Row("torch", "warning", "not installed: no neural model families, no GPU",
                    'pip install "structure-from-embeddings[nn]" (or install.ps1)')]
    elif facts["cuda"]:
        rows = [Row("torch", "ok", f"{facts['torch']}, CUDA: {facts['gpu']}, {facts['memory_gb']} GB")]
    else:
        rows = [Row("torch", "ok", f"{facts['torch']}, no CUDA device: CPU only")]
    if device == "cuda" and not facts["cuda"]:
        rows.append(Row("Device", "warning", "cuda is set, but torch sees no CUDA device: the CPU will be used",
                        "set the device to auto or cpu, or install the CUDA build (install.ps1 -Device cuda)"))
    else:
        chosen = ("cuda" if facts["cuda"] else "cpu") if device == "auto" else device
        rows.append(Row("Device", "ok", f"{device}: {chosen}"))
    return rows


def synced(path: str | Path, environ: Mapping[str, str] | None = None) -> bool:
    """Whether a folder lies in a synced folder (OneDrive, Dropbox, Google Drive, iCloud)."""
    env = os.environ if environ is None else environ
    text = str(path).replace("/", "\\").lower()
    if any(marker in text for marker in SYNCED_MARKERS):
        return True
    roots = [env.get(name, "").replace("/", "\\").lower().rstrip("\\") for name in SYNCED_VARIABLES]
    return any(root and (text == root or text.startswith(root + "\\")) for root in roots)


def writable(folder: str | Path) -> bool:
    """Whether a file can be created and removed in ``folder`` (which must exist)."""
    probe = Path(folder) / f".sfe-write-test-{os.getpid()}"
    try:
        handle = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(handle)
        probe.unlink()
    except OSError:
        return False
    return True


def workspace_rows(workspace: Path | None, reserve_gb: float,
                   usage: Callable[[str], Any] | None = None,
                   environ: Mapping[str, str] | None = None) -> list[Row]:
    """The workspace: set, writable, its free disk against the reserve (``usage``, by default
    ``shutil.disk_usage``), and whether it is synced."""
    fix_set = "run sfe config set --workspace <folder> (tool 0.1 Check Settings)"
    if workspace is None:
        return [Row("Workspace", "error", "no workspace is set", fix_set)]
    if not workspace.is_dir() or not writable(workspace):
        return [Row("Workspace", "error", f"Workspace {workspace} is not writable", "choose a folder you can write")]
    env = os.environ if environ is None else environ
    rows = [Row("Workspace", "ok", str(workspace))]
    free = (usage or shutil.disk_usage)(str(workspace)).free / 1e9
    drive = os.path.splitdrive(str(workspace.resolve()))[0].upper()
    system = env.get("SystemDrive", "C:").upper()
    if free < reserve_gb:
        rows.append(Row("Free disk", "warning", f"{free:,.1f} GB free, below the reserve of {reserve_gb:g} GB: "
                        "downloads and products will be refused", "free space, or choose a workspace on another drive"))
    elif drive and drive == system and free < SYSTEM_DRIVE_MIN_GB:
        rows.append(Row("Free disk", "warning", f"{free:,.1f} GB free on the system drive {drive}",
                        f"choose a workspace on a drive with {SYSTEM_DRIVE_MIN_GB:g} GB or more free"))
    else:
        rows.append(Row("Free disk", "ok", f"{free:,.1f} GB free; reserve {reserve_gb:g} GB"))
    if synced(workspace, env):
        rows.append(Row("Synced folder", "warning", "the workspace is synced: caches and products will be uploaded",
                        "choose a workspace outside OneDrive, Dropbox, Google Drive or iCloud"))
    return rows


def threads_row(threads: int | None, cores: int | None = None) -> Row:
    """The thread cap against the number of cores."""
    cores = cores or os.cpu_count() or 1
    if threads is None:
        caps = {name: os.environ[name] for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS") if os.environ.get(name)}
        shown = ", ".join(f"{k}={v}" for k, v in caps.items()) or "not capped"
        return Row("Threads", "warning", f"no thread cap set ({shown}); {cores} cores",
                   "set the threads per process (sfe config set --threads 1 on a shared machine)")
    if threads > cores:
        return Row("Threads", "warning", f"{threads} threads per process, more than the {cores} cores",
                   f"set at most {cores}")
    return Row("Threads", "ok", f"{threads} per process; {cores} cores")


def available_memory_gb() -> float | None:
    """The physical memory free for new work now, in GB; None when it cannot be read.

    Windows: ``ullAvailPhys`` of GlobalMemoryStatusEx; Linux: ``MemAvailable``
    of ``/proc/meminfo``; elsewhere None (no check is made).
    """
    try:
        if os.name == "nt":
            import ctypes  # noqa: PLC0415

            class Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = Status()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return float(status.ullAvailPhys) / 1e9
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / 1e9
    except (OSError, AttributeError, ValueError, IndexError):
        return None
    return None


def free_memory_gib() -> float | None:
    """The memory a new process can still take, in GiB (2^30 bytes); None when it cannot be read.

    Windows: the smaller of the free physical memory and the free commit
    (``ullAvailPhys`` and ``ullAvailPageFile`` of GlobalMemoryStatusEx), so
    that a fit neither pages nor fails to commit; Linux: ``MemAvailable`` of
    ``/proc/meminfo``; elsewhere None.
    """
    try:
        if os.name == "nt":
            import ctypes  # noqa: PLC0415

            class Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = Status()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return float(min(status.ullAvailPhys, status.ullAvailPageFile)) / 2**30
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / 2**30
    except (OSError, AttributeError, ValueError, IndexError):
        return None
    return None


def exit_code(rows: Iterable[Row]) -> int:
    """2 when a row is an error, else 0 (warnings inform)."""
    return 2 if any(row.state == "error" for row in rows) else 0


__all__ = [
    "EXTRAS",
    "FAMILY_EXTRAS",
    "STATES",
    "SYNCED_MARKERS",
    "SYSTEM_DRIVE_MIN_GB",
    "TOOLBOX_CONTRACT",
    "Row",
    "available_memory_gb",
    "exit_code",
    "extra_rows",
    "free_memory_gib",
    "gpu_facts",
    "gpu_rows",
    "package_row",
    "python_row",
    "synced",
    "threads_row",
    "workspace_rows",
    "writable",
]
