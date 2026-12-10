"""Optional imports: a missing package is reported with the extra that installs it."""

from __future__ import annotations

import importlib
from types import ModuleType

from .errors import MissingDependencyError


def require(module: str, *, extra: str, feature: str) -> ModuleType:
    """Import ``module``, or raise MissingDependencyError naming the extra that installs it.

    ``module`` may be a submodule (``rasterio.warp``); the error names its
    top-level package, the one that ``pip`` installs. ``feature`` says what
    needs the package and starts the message ("the net model needs the
    optional package torch: ...").
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependencyError(module.partition(".")[0], extra, feature) from exc


__all__ = ["require"]
