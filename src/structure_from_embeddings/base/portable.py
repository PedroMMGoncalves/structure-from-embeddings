"""Records that can leave the machine: no absolute path of the computer that wrote them.

A model folder is meant to be copied to another computer. Its records name a
file of the package by its place in the package
(``structure_from_embeddings/data/mappings/pt-cos2025-n4.csv``), which
``shipped_path`` finds again in any installation, and any other file by its
name only: the folders of the computer that trained the model (a user's
home, a drive, a synced folder) stay out of it. The sha256 a record keeps
beside a name still tells whether a file given later is the same one.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

PACKAGE = "structure_from_embeddings"
_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/(?!vsi))")


def _package_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def is_absolute_path(text: str) -> bool:
    """Whether ``text`` is an absolute path of Windows (``C:\\``, ``\\\\server``) or POSIX (``/``, not ``/vsi...``)."""
    return bool(_ABSOLUTE.match(text))


def portable_path(text: str | Path) -> str:
    """``text`` without the folders of this computer: its place in the package, else its name; others unchanged.

    An option of a command line written ``--name=<path>`` keeps its name and loses the folders of its path.
    """
    text = str(text)
    option, equals, value = text.partition("=")
    if equals and option.startswith("-") and is_absolute_path(value):
        return f"{option}={portable_path(value)}"
    if not is_absolute_path(text):
        return text
    parts = PureWindowsPath(text).parts if "\\" in text or re.match(r"^[A-Za-z]:", text) else PurePosixPath(text).parts
    try:
        package = Path(text).resolve().relative_to(_package_dir())
    except (ValueError, OSError):
        package = None
    if package is not None:
        return str(PurePosixPath(PACKAGE, *package.parts))
    return parts[-1] if len(parts) > 1 else text


def portable(value: Any) -> Any:
    """``value`` with every absolute path in it, at any depth of lists and mappings, made ``portable_path``."""
    if isinstance(value, (str, Path)):
        return portable_path(value)
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(item) for item in value]
    return value


def shipped_path(text: str | Path | None) -> Path | None:
    """The file of this installation that a portable record names (``structure_from_embeddings/...``), or None."""
    if text is None:
        return None
    parts = PurePosixPath(str(text).replace("\\", "/")).parts
    if len(parts) < 2 or parts[0] != PACKAGE:
        return None
    path = _package_dir().joinpath(*parts[1:])
    return path if path.is_file() else None


__all__ = ["PACKAGE", "is_absolute_path", "portable", "portable_path", "shipped_path"]
