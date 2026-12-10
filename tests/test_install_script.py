"""``scripts/install.ps1``: ASCII for Windows PowerShell 5.1, and the uv commands of a dry run."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def test_the_install_script_is_ascii_and_names_its_parameters() -> None:
    script = ROOT / "scripts" / "install.ps1"
    text = script.read_bytes().decode("ascii")  # Windows PowerShell 5.1 reads a file without a BOM as ANSI
    for name in ("$Target", "$Device", "$Lock", "$Package", "$Torch", "$TorchIndex", "$DryRun"):
        assert name in text
    assert '"cpu", "cuda"' in text and "uv" in text and "--no-deps" in text


@pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")
def test_the_install_script_dry_run_prints_the_uv_commands(tmp_path: Path) -> None:
    target = tmp_path / "sfe env"
    done = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "install.ps1"),
         "-DryRun", "-Device", "cuda", "-Target", str(target)],
        capture_output=True, text=True, timeout=120, check=False, env={**os.environ, "PATH": os.environ["PATH"]},
    )
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if line.startswith("> ")]
    python = str(target / "venv" / "Scripts" / "python.exe")
    assert lines[0] == f"> uv venv --python 3.13 --allow-existing {target / 'venv'}"
    assert lines[1] == (f"> uv pip install --python {python} torch==2.11.0 "
                        "--index-url https://download.pytorch.org/whl/cu128")
    assert lines[2].startswith(f"> uv pip install --python {python} -r ") and lines[2].endswith("requirements-lock.txt")
    assert lines[3].endswith(str(ROOT)) and lines[4] == f"> {python} -m structure_from_embeddings.cli version"
    assert f"Python environment: {python}" in done.stdout
    assert not target.exists()  # a dry run changes nothing
