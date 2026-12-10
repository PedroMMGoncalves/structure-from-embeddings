"""The rows of `sfe config check` on a fake machine."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

from structure_from_embeddings.base import machine

ROOT = Path(__file__).resolve().parents[2]


def test_every_extra_is_reported_with_its_fix() -> None:
    from structure_from_embeddings.methods.families.registry import FAMILIES

    missing = {"lazrs", "tabm", "xgboost"}
    rows = {row.name: row for row in machine.extra_rows(lambda name: None if name in missing else object())}
    assert rows["Extra geo"].state == "ok" and rows["Extra lidar"].state == "warning"
    assert rows["Extra lidar"].value == "lazrs not installed, needed for point clouds of LiDAR landscapes"
    assert rows["Extra lidar"].fix == 'pip install "structure-from-embeddings[lidar]" (or run install.ps1 again)'
    # the extras of the optional model families (B8): the pip line, which install.ps1 does not stand for
    assert rows["Extra tabm"].value == "tabm not installed, needed for the TabM model family"
    assert rows["Extra tabm"].fix == 'pip install "structure-from-embeddings[tabm]"'
    assert rows["Extra xgboost"].fix == 'pip install "structure-from-embeddings[xgboost]"'
    assert rows["Extra lightgbm"].state == "ok" and rows["Extra lightgbm"].fix == ""
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert set(machine.EXTRAS) <= set(declared)  # every fix names a real extra
    # the family extras are those the families of the registry name, and each names its family's packages
    assert set(machine.FAMILY_EXTRAS) == {extra for f in FAMILIES.values() for extra in f.extras} - {"nn"}
    for family in FAMILIES.values():
        for module, extra in family.requires:
            assert module in machine.EXTRAS[extra][0] or (extra, module) == ("tabm", "torch"), family.id


def test_the_package_row_compares_the_toolbox_contract() -> None:
    assert machine.package_row(None).state == machine.package_row(machine.TOOLBOX_CONTRACT).state == "ok"
    wrong = machine.package_row(machine.TOOLBOX_CONTRACT + 1)
    assert wrong.state == "error" and wrong.fix == "install the matching release"
    assert f"has toolbox contract {machine.TOOLBOX_CONTRACT}; this toolbox needs" in wrong.value
    assert machine.exit_code([wrong]) == 2 and machine.exit_code([machine.python_row()]) == 0


def test_torch_and_the_device() -> None:
    gpu = {"torch": "2.11", "cuda": True, "gpu": "RTX", "memory_gb": 16.0}
    none = {"torch": None, "cuda": False, "gpu": None, "memory_gb": None}
    assert [r.value for r in machine.gpu_rows(gpu, "auto")] == ["2.11, CUDA: RTX, 16.0 GB", "auto: cuda"]
    rows = machine.gpu_rows(none, "cuda")
    assert rows[0].state == "warning" and rows[1].state == "warning" and "install.ps1 -Device cuda" in rows[1].fix
    assert machine.gpu_rows({**none, "error": "OSError: dll"}, "auto")[0].value == "torch does not load (OSError: dll)"
    assert machine.gpu_rows({**none, "torch": "2.11"}, "cpu")[1].value == "cpu: cpu"


def test_the_workspace_rows(tmp_path: Path) -> None:
    def usage(free_gb: float):
        return lambda _path: SimpleNamespace(free=free_gb * 1e9)

    assert machine.workspace_rows(None, 20.0)[0].state == "error"
    assert machine.workspace_rows(tmp_path / "absent", 20.0)[0].value == f"Workspace {tmp_path / 'absent'} is not writable"
    rows = machine.workspace_rows(tmp_path, 20.0, usage(500.0), environ={"SystemDrive": "Q:"})
    assert [row.state for row in rows] == ["ok", "ok"]
    low = machine.workspace_rows(tmp_path, 20.0, usage(5.0), environ={"SystemDrive": "Q:"})
    assert low[1].state == "warning" and "below the reserve of 20 GB" in low[1].value
    drive = os.path.splitdrive(str(tmp_path.resolve()))[0]  # empty outside Windows, which has no drive letters
    system = machine.workspace_rows(tmp_path, 20.0, usage(30.0), environ={"SystemDrive": drive or "C:"})
    if drive:
        assert system[1].state == "warning" and "system drive" in system[1].value
    else:
        assert system[1].state == "ok"
    synced = machine.workspace_rows(tmp_path, 0.0, usage(500.0), environ={"OneDrive": str(tmp_path.parent)})
    assert synced[-1].name == "Synced folder" and synced[-1].state == "warning"
    assert machine.synced("C:/Users/me/Dropbox/sfe") and not machine.synced("E:/sfe", {})
    assert machine.writable(tmp_path) and not machine.writable(tmp_path / "absent")


def test_the_thread_row() -> None:
    assert machine.threads_row(1, cores=8).state == "ok"
    assert machine.threads_row(16, cores=8).state == "warning"
    assert machine.threads_row(None, cores=8).state == "warning"
    assert machine.Row("Threads", "warning", "x", "y").text() == "WARNING  Threads: x. Fix: y"


def test_the_memory_free_is_read_from_the_system() -> None:
    import os

    from structure_from_embeddings.base.machine import available_memory_gb

    free = available_memory_gb()
    if os.name == "nt" or Path("/proc/meminfo").is_file():
        assert free is not None and 0.05 < free < 100_000  # GB
    else:
        assert free is None


def test_the_memory_a_process_can_take_is_read_from_the_system() -> None:
    import os

    from structure_from_embeddings.base.machine import available_memory_gb, free_memory_gib

    free = free_memory_gib()
    if os.name == "nt" or Path("/proc/meminfo").is_file():
        physical = available_memory_gb()
        assert free is not None and physical is not None
        assert 0.0 < free <= physical * 1e9 / 2**30 * 1.5  # GiB, at most the free physical memory (it moves)
    else:
        assert free is None
