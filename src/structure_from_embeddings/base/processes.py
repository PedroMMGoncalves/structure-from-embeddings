"""The processes of this machine: whether one runs, when it started, and the peak memory of this one.

The run folder's lock (``base.jobs``) tells a live holder from one that is
gone, also when its PID now belongs to another process; a run's last event
gives its peak memory. Windows through ``kernel32`` and ``psapi``, Linux
through ``/proc`` and ``resource``.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any


def process_alive(pid: int) -> bool:
    """Whether a process with this PID runs (Windows: OpenProcess and its exit code; elsewhere signal 0)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return bool(ctypes.get_last_error() == 5)  # type: ignore[attr-defined,unused-ignore]  # access denied: it runs
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process_started(pid: int) -> float | None:
    """When the process with this PID started, as a POSIX time; None when it does not run or is not known.

    Windows: its creation time (GetProcessTimes); Linux: its start in
    ``/proc``; elsewhere None.
    """
    if pid <= 0:
        return None
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            times = [ctypes.c_ulonglong() for _ in range(4)]  # FILETIME: 100 ns since 1601-01-01 UTC
            if not kernel32.GetProcessTimes(ctypes.c_void_p(handle), *(ctypes.byref(t) for t in times)):
                return None
            return times[0].value / 1e7 - 11_644_473_600.0
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        boot = next(float(line.split()[1]) for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines()
                    if line.startswith("btime "))
        ticks = float(os.sysconf("SC_CLK_TCK"))  # type: ignore[attr-defined,unused-ignore]  # POSIX only
        return boot + int(fields[19]) / ticks  # field 22 of stat: the start in clock ticks since boot
    except (OSError, ValueError, IndexError, StopIteration, AttributeError):
        return None


def peak_memory_gb() -> float | None:
    """The peak memory of this process in GB (Windows: peak working set; elsewhere the maximum resident size)."""
    try:
        if os.name == "nt":
            import ctypes  # noqa: PLC0415

            class Counters(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("psapi")  # type: ignore[attr-defined,unused-ignore]
            kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = ctypes.c_void_p(kernel32.GetCurrentProcess())
            if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
                return None
            return round(float(counters.PeakWorkingSetSize) / 1e9, 3)
        resource: Any = importlib.import_module("resource")  # POSIX only
        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return round(peak / (1e9 if sys.platform == "darwin" else 1e6), 3)
    except (OSError, AttributeError, ValueError, ImportError):
        return None


__all__ = [
    "peak_memory_gb",
    "process_alive",
    "process_started",
]
