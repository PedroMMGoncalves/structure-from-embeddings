"""Run manifests (schema "1"): hashes, git commit, environment and a machine-readable record."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, date, datetime
from importlib import metadata
from pathlib import Path
from typing import Any
from uuid import uuid4

from .errors import DataError

_PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "structure-from-embeddings",
    "joblib", "pyarrow", "rasterio", "geopandas", "torch", "geotessera", "matplotlib",
)
_SENSITIVE = ("password", "passwd", "token", "secret", "credential", "api_key", "apikey")
MANIFEST_SCHEMA_VERSION = "1"
MANIFEST_REQUIRED_FIELDS = (
    "schema_version",
    "run_id",
    "created_utc",
    "command",
    "arguments",
    "config",
    "config_sha256",
    "git_commit",
    "environment",
    "inputs",
    "outputs",
    "seeds",
    "warnings",
    "status",
)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed."""
    p = Path(path)
    if not p.is_file():
        raise DataError(f"file not found for hashing: {p}")
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """SHA-256 of a JSON-serialisable value with sorted keys."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def package_version(name: str) -> str | None:
    """The installed version of the distribution ``name``; None when it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def utc_now() -> str:
    """The time now in UTC, to the second, as ISO 8601 (``2026-11-25T10:04:31+00:00``): the date of a record."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def collect_environment() -> dict[str, Any]:
    """Return the interpreter and the package versions (None for a package not installed)."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: package_version(name) for name in _PACKAGES},
    }


def _hash_mapping(paths: Iterable[str | Path] | dict[str, str | Path]) -> dict[str, str]:
    if isinstance(paths, dict):
        return {str(key): sha256_file(value) for key, value in paths.items()}
    return {str(p): sha256_file(p) for p in paths}


def _package_dir() -> Path:
    """The folder of the package itself (``src/structure_from_embeddings`` in a checkout)."""
    return Path(__file__).resolve().parent.parent


def git_commit(start: str | Path | None = None) -> str | None:
    """Return the git commit of the checkout holding ``start`` (default: the package), or None."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(start or _package_dir()), "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def git_dirty(start: str | Path | None = None) -> bool | None:
    """Whether tracked files of that checkout have changes (untracked ones not counted), or None."""
    command = ["git", "-C", str(start or _package_dir()),
               "status", "--porcelain", "--untracked-files=no"]
    try:
        completed = subprocess.run(command, capture_output=True, check=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(completed.stdout.strip())


def write_error_manifest(
    path: str | Path,
    *,
    config: dict[str, Any],
    command: str,
    arguments: dict[str, Any] | None,
    exc: BaseException,
    inputs: dict[str, str | Path] | Iterable[str | Path] = (),
    warnings: Iterable[str] = (),
) -> dict[str, Any]:
    """Write a manifest with ``status='error'`` and no output hashes."""
    return write_manifest(
        path,
        config=config,
        inputs=inputs,
        outputs=(),
        warnings=[*list(warnings), f"{type(exc).__name__}: {exc}"],
        command=command,
        arguments=arguments,
        status="error",
        extra={"exception_type": type(exc).__name__, "exception_message": str(exc)},
    )


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Raise DataError when a required manifest field is missing."""
    missing = [field for field in MANIFEST_REQUIRED_FIELDS if field not in manifest]
    if missing:
        raise DataError(f"manifest is missing fields: {missing}")


def write_manifest(
    path: str | Path,
    *,
    config: dict[str, Any],
    inputs: dict[str, str | Path] | Iterable[str | Path] = (),
    outputs: dict[str, str | Path] | Iterable[str | Path] = (),
    warnings: Iterable[str] = (),
    run_id: str | None = None,
    extra: dict[str, Any] | None = None,
    command: str | None = None,
    arguments: dict[str, Any] | None = None,
    seeds: dict[str, Any] | None = None,
    status: str = "success",
    commit: str | None = None,
    optional: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a JSON manifest and return it.

    The manifest records the schema version, command, arguments, configuration
    hash, git commit, environment, SHA-256 of every input and output, seeds,
    warnings and status. Sensitive keys are redacted. ``optional`` adds
    top-level fields (``base.runs.open_run`` passes the package version, the
    git state, the command line, routing, parameters and duration); a key
    that would replace a required field, or ``extra``, is refused.
    """
    path = Path(path)
    safe_config = _serialise_value(config)
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}",
        "created_utc": datetime.now(UTC).isoformat(),
        "command": command,
        "arguments": _serialise_value(arguments or {}),
        "config": safe_config,
        "config_sha256": sha256_json(safe_config),
        "git_commit": commit if commit is not None else git_commit(),
        "environment": collect_environment(),
        "inputs": _hash_mapping(inputs),
        "outputs": _hash_mapping(outputs),
        "seeds": _serialise_value(seeds or {}),
        "warnings": _serialise_value(list(warnings)),
        "status": status,
    }
    shadowed = sorted(set(optional or {}) & {*MANIFEST_REQUIRED_FIELDS, "extra"})
    if shadowed:
        raise ValueError(f"optional manifest fields would replace required ones: {shadowed}")
    for key, value in (optional or {}).items():
        manifest[key] = _serialise_value(value)
    if extra:
        manifest["extra"] = _serialise_value(extra)
    validate_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")  # renamed into place: a reader never sees half a manifest
    try:
        part.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return manifest


def _is_sensitive(name: str) -> bool:
    lowered = name.lower()
    return any(part in lowered for part in _SENSITIVE)


def _serialise_value(value: Any) -> Any:
    """Convert a value to a bounded, JSON-safe form."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_serialise_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): "***" if _is_sensitive(str(key)) else _serialise_value(item)
            for key, item in value.items()
        }
    if is_dataclass(value) and not isinstance(value, type):
        return _serialise_value(asdict(value))
    try:
        import numpy as np  # noqa: PLC0415

        if isinstance(value, np.ndarray):
            if value.size <= 1000:
                return value.tolist()
            return {"shape": list(value.shape), "dtype": str(value.dtype), "summary": "array"}
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:  # pragma: no cover - numpy is a core dependency
        pass
    return repr(value)


__all__ = [
    "MANIFEST_REQUIRED_FIELDS",
    "MANIFEST_SCHEMA_VERSION",
    "collect_environment",
    "git_commit",
    "git_dirty",
    "package_version",
    "sha256_file",
    "sha256_json",
    "utc_now",
    "validate_manifest",
    "write_error_manifest",
    "write_manifest",
]
