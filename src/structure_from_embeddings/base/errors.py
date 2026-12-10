"""Package exceptions, each with the exit code the command line returns for it."""

from __future__ import annotations

from typing import Any, ClassVar


class SFEError(Exception):
    """Base class for all package errors."""

    exit_code: ClassVar[int] = 1


class ConfigError(SFEError):
    """The configuration or an argument is invalid."""

    exit_code = 2


class DataError(SFEError):
    """The input data are missing, malformed, or inconsistent."""

    exit_code = 3


class ResourceError(SFEError):
    """Not enough disk or memory for the request; the message gives the numbers needed and available."""

    exit_code = 4


class Cancelled(SFEError):
    """The run was cancelled through its run folder (``cancel.request``); rerunning it resumes."""

    exit_code = 5


class MissingDependencyError(ConfigError):
    """An optional package that a feature needs is not installed."""

    def __init__(self, module: str, extra: str, feature: str) -> None:
        super().__init__(
            f'{feature} needs the optional package {module}: '
            f'pip install "structure-from-embeddings[{extra}]"'
        )
        self.module = module
        self.extra = extra
        self.feature = feature

    def __reduce__(self) -> tuple[Any, ...]:
        # rebuilt from its three fields, so that it survives the trip back from a worker process
        return (type(self), (self.module, self.extra, self.feature))
