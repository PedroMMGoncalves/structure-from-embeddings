"""Run folders and their manifests: ``open_run`` and ``Run``.

A command checks its arguments and its plan first, so that a rejected
request leaves no folder and no manifest, and then opens its run::

    with open_run(output / "manifest.json", command="evaluate", config=config) as run:
        frame.to_csv(run.path("results.csv"), index=False)

``open_run`` creates the folder, and on leaving writes ``manifest.json`` with
every registered output and input hashed. When the block raises, it writes
an error manifest instead and lets the exception through; a failure to write
that manifest never hides the original exception. A run cancelled or short
of disk or memory part way (``Cancelled``, ``ResourceError``) gets a manifest
with status ``partial``, the outputs written so far and ``extra.reason``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import __version__
from .errors import Cancelled, ConfigError, ResourceError
from .manifest import git_dirty, write_error_manifest, write_manifest

# the extra.reason of a partial manifest (SPEC_v1 5.9)
PARTIAL_REASONS = {"Cancelled": "cancelled", "ResourceError": "disk or memory"}


@dataclass
class Run:
    """An open run: its folder, the files it registers, its status and extra record."""

    folder: Path
    status: str = "success"
    extra: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Path] = field(default_factory=dict)
    inputs: dict[str, Path] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def path(self, name: str) -> Path:
        """``folder / name``, registered as an output under its stem (``results.csv``: ``results``)."""
        path = self.folder / name
        self.add_output(Path(name).stem, path)
        return path

    def add_output(self, key: str, path: Path) -> None:
        """Register a file the run wrote; it is hashed into the manifest."""
        self.outputs[key] = Path(path)

    def add_input(self, key: str, path: Path) -> None:
        """Register a file the run read; it is hashed into the manifest."""
        self.inputs[key] = Path(path)

    def warn(self, text: str) -> None:
        """Add a warning to the manifest."""
        self.warnings.append(text)


@contextmanager
def open_run(
    manifest: Path,
    *,
    command: str,
    config: Mapping[str, Any],
    arguments: Mapping[str, Any] | None = None,
    argv: Sequence[str] | None = None,
    seeds: Mapping[str, Any] | None = None,
    routing: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
) -> Iterator[Run]:
    """Open the run whose manifest is ``manifest``, in the folder that holds it.

    ``argv`` defaults to the command line of the process. The manifest adds
    to the required fields the package version, whether the checkout had
    changes, the command line, ``routing``, ``parameters`` and the duration.
    """
    manifest = Path(manifest)
    folder = manifest.parent
    if folder.exists() and not folder.is_dir():
        raise ConfigError(f"{folder} is a file; the output must be a folder")
    folder.mkdir(parents=True, exist_ok=True)
    run = Run(folder, warnings=list(warnings))
    started = time.monotonic()
    try:
        yield run
    except (Cancelled, ResourceError) as exc:
        with suppress(Exception):  # stopped part way: the outputs written so far, status partial
            write_manifest(
                manifest, config=dict(config), command=command,
                arguments=dict(arguments) if arguments is not None else None,
                inputs={k: p for k, p in run.inputs.items() if p.is_file()},
                outputs={k: p for k, p in run.outputs.items() if p.is_file()},
                warnings=[*run.warnings, f"{type(exc).__name__}: {exc}"], status="partial",
                extra={**run.extra, "reason": PARTIAL_REASONS[type(exc).__name__], "message": str(exc)},
            )
        raise
    except Exception as exc:
        with suppress(Exception):  # the original exception matters more than its record
            write_error_manifest(
                manifest, config=dict(config), command=command,
                arguments=dict(arguments) if arguments is not None else None, exc=exc,
                warnings=run.warnings,
            )
        raise
    write_manifest(
        manifest,
        config=dict(config),
        inputs=run.inputs,
        outputs=run.outputs,
        warnings=run.warnings,
        extra=run.extra or None,
        command=command,
        arguments=dict(arguments) if arguments is not None else None,
        seeds=dict(seeds) if seeds is not None else None,
        status=run.status,
        optional={
            "package_version": __version__,
            "git_dirty": git_dirty(),
            "argv": list(sys.argv if argv is None else argv),
            "routing": dict(routing or {}),
            "parameters": dict(parameters or {}),
            "duration_seconds": round(time.monotonic() - started, 3),
        },
    )


__all__ = ["Run", "open_run"]
