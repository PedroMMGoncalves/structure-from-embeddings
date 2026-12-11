"""What every model family declares, its settings, and the estimator it makes.

A ``Family`` is data: an id, a label, the optional packages it needs (with
the extra that installs them), its device, its settings (``Setting``: a
name, a type, a safe default and the values it may take), how it is saved
and an optional cap on training rows. ``make`` gives a fresh ``Estimator``;
``load`` reads one that ``Estimator.save`` wrote into a folder.

An estimator fits continuous targets ``Y`` (n, k) and integer class codes
(n,) on inputs ``X`` (n, features) at once, and predicts both. Nothing here
knows what the targets or classes mean.

Errors are this module's own, so that the registry can be used elsewhere:
``FamilyError`` (an unknown family or setting, a bad value; a ValueError),
``MissingExtraError`` (an optional package is not installed; an ImportError)
and ``FitCancelled`` (the caller asked a fit to stop).
"""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

SEED = 1977  # the seed of every family that does not keep an older one (Family.fixed_seed)
FAMILY_DEVICES = ("cpu", "gpu-optional")  # what Family.device may be
PACKAGE = "structure-from-embeddings"  # named in the install line of a missing extra


class FamilyError(ValueError):
    """An unknown family or setting, or a value a setting does not take."""


class MissingExtraError(ImportError):
    """A family needs an optional package that is not installed."""

    def __init__(self, family: str, module: str, extra: str) -> None:
        super().__init__(f'Family {family} needs the optional package {module}: pip install "{PACKAGE}[{extra}]"')
        self.family, self.module, self.extra = family, module, extra

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.family, self.module, self.extra))


class FitCancelled(Exception):
    """The ``cancelled`` callback of a fit returned True; the fit stopped."""


@dataclass(frozen=True)
class Setting:
    """One setting of a family: name, type, safe default, and the range or choices it allows."""

    name: str
    kind: type
    default: object
    low: float | None = None
    high: float | None = None
    choices: tuple[object, ...] = ()
    help: str = ""

    def value(self, given: object) -> object:
        """``given`` (a value, or the text of ``name=value``) checked and converted; FamilyError otherwise."""
        try:
            value = self._convert(given)
        except (TypeError, ValueError) as exc:
            raise FamilyError(f"setting {self.name} must be {self.kind.__name__}, not {given!r}") from exc
        if self.choices and value not in self.choices:
            raise FamilyError(f"setting {self.name} must be one of {', '.join(map(str, self.choices))}, not {value!r}")
        number = value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        if number is not None and self.low is not None and number < self.low:
            raise FamilyError(f"setting {self.name} must be {self.low:g} or more, not {number!r}")
        if number is not None and self.high is not None and number > self.high:
            raise FamilyError(f"setting {self.name} must be {self.high:g} or less, not {number!r}")
        return value

    def _convert(self, given: object) -> object:
        if self.kind is str:
            if not isinstance(given, str):
                raise TypeError(given)
            return given.strip()
        if self.kind is bool:
            if isinstance(given, bool):
                return given
            text = str(given).strip().lower()
            if text not in ("true", "false", "yes", "no", "1", "0"):
                raise ValueError(text)
            return text in ("true", "yes", "1")
        if isinstance(given, bool):
            raise TypeError(given)
        number = float(given.strip()) if isinstance(given, str) else float(given)  # type: ignore[arg-type]
        if not np.isfinite(number):
            raise ValueError(given)
        if self.kind is int:
            if not number.is_integer():
                raise ValueError(given)
            return int(number)
        return number

    def describe(self) -> dict[str, Any]:
        """The declaration as plain values, for lists and records."""
        return {"name": self.name, "type": self.kind.__name__, "default": self.default, "low": self.low,
                "high": self.high, "choices": list(self.choices), "help": self.help}


class Estimator(Protocol):
    """What a family makes: one fit for every target and the classes, a joint prediction, a folder on disk."""

    def fit(self, X: np.ndarray, Y: np.ndarray, classes: np.ndarray, *,
            progress: Callable[[float], None], cancelled: Callable[[], bool]) -> None: ...

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def save(self, folder: Path) -> list[Path]: ...


Maker = Callable[[Mapping[str, object], str, int, int], Estimator]  # (settings, device, seed, threads)
Loader = Callable[[Path, str], Estimator]  # (folder, device)


@dataclass(frozen=True)
class Family:
    """The declaration of a family.

    ``requires`` lists ``(module, extra)`` pairs; ``extras`` are their extras.
    ``device`` is ``cpu`` or ``gpu-optional`` (a GPU is used when one is
    chosen). ``fixed_seed`` keeps the seed of an older estimator whose
    results are documented with it; other families take ``SEED``.
    ``alias_of`` names the family whose estimator this entry uses, with its
    own defaults. ``sequence``: the family reads the yearly inputs
    (``data.context``, block ``years``) and needs the names of its input
    columns and targets before the fit (``describe_inputs``); no other
    family takes that block.
    """

    id: str
    label: str
    device: str
    settings: tuple[Setting, ...]
    saved_as: str
    maker: Maker = field(repr=False)
    loader: Loader = field(repr=False)
    requires: tuple[tuple[str, str], ...] = ()
    max_train_cells: int | None = None
    fixed_seed: int | None = None
    alias_of: str | None = None
    note: str = ""
    sequence: bool = False

    @property
    def extras(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(extra for _module, extra in self.requires))

    @property
    def seed(self) -> int:
        return SEED if self.fixed_seed is None else self.fixed_seed

    def available(self) -> tuple[bool, str]:
        """``(True, "")`` when every package it needs is installed, else ``(False, why)``; nothing is imported."""
        for module, extra in self.requires:
            if importlib.util.find_spec(module) is None:
                return False, str(MissingExtraError(self.id, module, extra))
        return True, ""

    def require(self) -> None:
        """MissingExtraError for the first package it needs that is not installed."""
        for module, extra in self.requires:
            if importlib.util.find_spec(module) is None:
                raise MissingExtraError(self.id, module, extra)

    def defaults(self) -> dict[str, object]:
        return {s.name: s.default for s in self.settings}

    def resolve(self, given: Mapping[str, object] | None = None) -> dict[str, object]:
        """Every setting, the given ones checked and converted and the others at their default."""
        known = {s.name: s for s in self.settings}
        unknown = [name for name in (given or {}) if name not in known]
        if unknown:
            allowed = ", ".join(known) or "none (this family has no settings)"
            raise FamilyError(f"Unknown setting '{unknown[0]}' for {self.id}; allowed: {allowed}")
        resolved = self.defaults()
        for name, value in (given or {}).items():
            resolved[name] = known[name].value(value)
        return resolved

    def make(self, settings: Mapping[str, object] | None = None, *, device: str = "cpu", seed: int | None = None,
             threads: int = 1) -> Estimator:
        """A fresh estimator with the resolved settings (``seed`` None: the family's own)."""
        self.require()
        return self.maker(self.resolve(settings), device, self.seed if seed is None else seed, max(1, threads))

    def load(self, folder: str | Path, *, device: str = "cpu") -> Estimator:
        """The estimator that ``save`` wrote into ``folder``."""
        self.require()
        return self.loader(Path(folder), device)

    def describe(self) -> dict[str, Any]:
        ok, why = self.available()
        return {"id": self.id, "label": self.label, "device": self.device, "extras": list(self.extras),
                "saved_as": self.saved_as, "max_train_cells": self.max_train_cells, "seed": self.seed,
                "alias_of": self.alias_of, "note": self.note, "sequence": self.sequence, "available": ok,
                "reason": why,
                "settings": [s.describe() for s in self.settings]}


def parse_settings(text: str | None) -> dict[str, str]:
    """``"name=value; name=value"`` as a mapping of texts (empty text: no setting); FamilyError otherwise."""
    found: dict[str, str] = {}
    for part in (text or "").replace("\n", ";").split(";"):
        if not part.strip():
            continue
        name, equals, value = part.partition("=")
        if not equals or not name.strip() or not value.strip():
            raise FamilyError(f"settings are name=value; name=value, not {part.strip()!r}")
        if name.strip() in found:
            raise FamilyError(f"setting {name.strip()} is given twice")
        found[name.strip()] = value.strip()
    return found


@contextlib.contextmanager
def written(path: Path) -> Iterator[Path]:
    """``<name>.part`` to write, renamed over ``path`` when the block ends and removed when it raises."""
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    try:
        yield part
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def learnable(classes: np.ndarray) -> tuple[np.ndarray, int]:
    """Which rows a classifier can learn from (classes seen at least twice) and the most common class.

    A class seen once cannot be learned, and some classifiers refuse it; with
    fewer than two learnable classes the caller predicts the most common one.
    """
    values, counts = np.unique(np.asarray(classes), return_counts=True)
    keep = np.isin(classes, values[counts >= 2])
    return keep, int(values[np.argmax(counts)])


def check_arrays(X: np.ndarray, Y: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three fit arrays as float inputs, (n, k) float targets and (n,) integer classes; FamilyError otherwise."""
    x = np.asarray(X, dtype=np.float64)
    y = np.asarray(Y, dtype=np.float64)
    y = y[:, None] if y.ndim == 1 else y
    c = np.asarray(classes)
    if x.ndim != 2 or len(x) < 2 or y.shape[0] != len(x) or c.shape != (len(x),):
        raise FamilyError(f"inputs {x.shape}, targets {y.shape} and classes {c.shape} do not match")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise FamilyError("inputs and targets must be finite")
    return x, y, c.astype(np.int64)


__all__ = [
    "FAMILY_DEVICES",
    "PACKAGE",
    "SEED",
    "Estimator",
    "Family",
    "FamilyError",
    "FitCancelled",
    "MissingExtraError",
    "Setting",
    "check_arrays",
    "learnable",
    "parse_settings",
    "written",
]
