"""Load the helpers of the version 1 toolbox from its folder, as the ``.pyt`` finds them, without ArcGIS."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "shells" / "arcgis"


def load_helper(name: str, alias: str | None = None) -> ModuleType:
    """The helper ``name`` of the toolbox folder, a module ``<name>.py`` or a package ``<name>/``, as ``alias``.

    The module is registered in ``sys.modules`` under ``alias`` (default ``name``) before it runs: the
    dataclasses of the registry look their module up, and a package imports its own modules through it.
    """
    folder = SHELL / name
    if folder.is_dir():
        spec = importlib.util.spec_from_file_location(alias or name, folder / "__init__.py",
                                                      submodule_search_locations=[str(folder)])
    else:
        spec = importlib.util.spec_from_file_location(alias or name, SHELL / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def helper_files(name: str) -> list[Path]:
    """The source files of a helper: ``<name>.py``, or every module of the package ``<name>/``."""
    folder = SHELL / name
    return sorted(folder.glob("*.py")) if folder.is_dir() else [SHELL / f"{name}.py"]
