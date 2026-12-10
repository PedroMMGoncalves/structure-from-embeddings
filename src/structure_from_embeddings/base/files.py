"""Files a command writes and reads: atomic writes through ``<name>.part``, JSON objects, and the stamp of an input.

Every file a command writes goes through ``<name>.part`` and a rename
(``atomic_path``), so a reader never sees half of it. ``input_stamp`` is the
identity of an input that a run folder (``base.jobs``) records to tell a
rerun with the same inputs from one with others.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .manifest import sha256_file

IN_USE = ("{path} is in use by another program and cannot be replaced: close it there (in ArcGIS Pro, remove "
          "its layers from the map) and run again")

# the files that make one dataset with the name of the file given: its geometry, index, attributes, coordinate
# system and encoding. Spatial indexes and metadata, which a GIS may write when it only opens a layer, are left out.
COMPANION_FILES = {
    ".shp": (".shx", ".dbf", ".prj", ".cpg"),  # ESRI shapefile
    ".tab": (".dat", ".map", ".id"),  # MapInfo table
}


def part_path(path: str | Path) -> Path:
    """``<name>.part`` beside ``path``: where a file is written before it is renamed into place."""
    path = Path(path)
    return path.with_name(path.name + ".part")


@contextlib.contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Yield ``<name>.part`` to write; it is renamed over ``path`` when the block ends, removed when it raises.

    A ``path`` another program holds open (a GIS that draws it: Windows refuses the rename) is a ConfigError
    that says so (``IN_USE``), not an internal error.
    """
    target = Path(path)
    part = part_path(target)
    part.unlink(missing_ok=True)
    try:
        yield part
        try:
            part.replace(target)
        except PermissionError as exc:
            raise ConfigError(IN_USE.format(path=target)) from exc
    finally:
        part.unlink(missing_ok=True)


def write_text_atomic(path: str | Path, text: str) -> Path:
    """Write ``text`` (UTF-8) to ``path`` through ``<name>.part``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part:
        part.write_text(text, encoding="utf-8")
    return path


def write_json_atomic(path: str | Path, value: Any) -> Path:
    """Write ``value`` as indented JSON to ``path`` through ``<name>.part``."""
    return write_text_atomic(path, json.dumps(value, indent=2, default=str))


def read_json(path: str | Path) -> dict[str, Any] | None:
    """A JSON object from ``path``; None when it is missing, unreadable or not an object."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def companion_files(path: str | Path) -> list[Path]:
    """The other files of the dataset ``path`` names, that exist (``stands.shp``: its ``.shx``, ``.dbf``, ...)."""
    path = Path(path)
    found = []
    for suffix in COMPANION_FILES.get(path.suffix.lower(), ()):
        for candidate in (path.with_suffix(suffix), path.with_suffix(suffix.upper())):
            if candidate.is_file():
                found.append(candidate)
                break
    return found


def input_stamp(path: str | Path | None) -> str | None:
    """The identity of an input; None if absent.

    A file's sha256; for a dataset of several files (a shapefile), a sha256
    of the sha256 of each of its files (``COMPANION_FILES``), so that an edit
    of its attributes alone is another input; a folder's listing (names,
    sizes, times) hashed.
    """
    if path is None:
        return None
    path = Path(path)
    if path.is_file():
        companions = companion_files(path)
        if not companions:
            return sha256_file(path)
        files = [[part.suffix.lower(), sha256_file(part)] for part in (path, *companions)]
        return "files:" + hashlib.sha256(json.dumps(files).encode("utf-8")).hexdigest()
    if path.is_dir():
        listing = sorted((str(p.relative_to(path)), p.stat().st_size, p.stat().st_mtime_ns)
                         for p in path.rglob("*") if p.is_file())
        return "listing:" + hashlib.sha256(json.dumps(listing).encode("utf-8")).hexdigest()
    return None


__all__ = [
    "COMPANION_FILES",
    "atomic_path",
    "companion_files",
    "input_stamp",
    "part_path",
    "read_json",
    "write_json_atomic",
    "write_text_atomic",
]
