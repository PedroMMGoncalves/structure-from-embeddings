"""Where the battery reads: data roots, the reference root, the yearly root and extra folders of base files.

The roots come from the ``[hazard_heads]`` table of ``settings.toml`` (user
or project-local, merged key by key as every setting), and an option of the
command line replaces the key it names::

    [hazard_heads]
    data_roots = ["/data/landscapes", "/more/landscapes"]  # searched in order for each landscape
    reference_root = "/data/reference"     # <name>/reference_40m.parquet, burned_40m.csv, baselines_40m.csv;
                                           # a list is searched in order for each landscape (new tables: the first)
    yearly_root = ["/data/yearly", "/more/yearly"]  # <name>/embeddings_10m_<year>.npz, missing_<year>.txt
    base_folders = ["/fast/ssd/hazard_heads", "/big/disk/hazard_heads"]  # searched in order: fastest disk first

Unset, the data roots are ``paths.data`` and the reference root is the first
data root (where ``sfe data reference`` writes ``reference_40m.parquet``);
the yearly roots have no default and only the yearly trajectories and
sequences need them; a landscape's yearly folder is taken from the first
yearly root that holds it.
A base file (``b_emb.npy``, ``c_meta.parquet``, ...) is read from the work
folder, else from the first base folder that holds it (``base_file``).
Relative paths resolve against the project root. A folder that does not
exist is a ConfigError naming it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ...base.errors import ConfigError, DataError
from ...base.settings import load_paths, load_section
from ...data.landscapes import Landscape

SECTION = "hazard_heads"


@dataclass(frozen=True)
class HeadRoots:
    """The folders the preparation reads."""

    data: tuple[Path, ...]  # built landscapes, searched in order
    reference: Path  # reference_40m.parquet (forest type, terrain), burned_40m.csv, baselines_40m.csv; written here
    yearly: tuple[Path, ...]  # the yearly 10 m embeddings of each landscape, searched in order
    more_reference: tuple[Path, ...] = ()  # further reference roots, searched after the first

    def side(self, name: str, table: str) -> Path:
        """The side table ``<root>/<name>/<table>`` of a landscape in the first reference root that holds it;
        under the first reference root when none does (where a new table is written)."""
        for root in (self.reference, *self.more_reference):
            if (root / name / table).is_file():
                return root / name / table
        return self.reference / name / table

    def first(self, found: Callable[[Path], bool], *, reference_first: bool = False) -> Path | None:
        """The first data root where ``found(root)`` holds, or None; ``reference_first``: the reference root
        roots are tried before the data roots."""
        roots = (self.reference, *self.more_reference, *self.data) if reference_first else self.data
        return next((root for root in roots if found(root)), None)

    def table_root(self, landscape: Landscape, *, reference_first: bool = False) -> Path:
        """The first root that holds the landscape's main table; DataError when none does."""
        root = self.first(lambda r: landscape.table_path(r).exists(), reference_first=reference_first)
        if root is None:
            raise DataError(f"{landscape.name}: no main table under {', '.join(str(r) for r in self.data)}")
        return root

    def fine_root(self, landscape: Landscape) -> Path:
        """The first data root that holds the landscape's 10 m table (``cells_10m/<name>/table_10m.parquet``)."""
        root = self.first(lambda r: (r / "cells_10m" / landscape.name / "table_10m.parquet").exists())
        if root is None:
            raise DataError(f"{landscape.name}: no 10 m table under {', '.join(str(r) for r in self.data)}")
        return root

    def require_yearly(self) -> tuple[Path, ...]:
        """The yearly roots; ConfigError when none is set."""
        if not self.yearly:
            raise ConfigError(f"the yearly trajectories need the yearly embeddings: set yearly_root in [{SECTION}] "
                              "of settings.toml or give --yearly-root")
        return self.yearly

    def yearly_folder(self, name: str) -> Path:
        """The yearly folder of a landscape: in the first yearly root that holds it, else under the first root."""
        roots = self.require_yearly()
        return next((root / name for root in roots if (root / name).is_dir()), roots[0] / name)


def _paths(value: object, key: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ConfigError(f"{key} in [{SECTION}] must be a path or a list of paths")


def _placer(project_root: Path) -> Callable[[str | Path], Path]:
    def place(text: str | Path) -> Path:
        path = Path(text).expanduser()
        return path if path.is_absolute() else (project_root / path).resolve()

    return place


def _check(named: Sequence[tuple[str, Path]]) -> None:
    for label, root in named:
        if not root.is_dir():
            raise ConfigError(f"the {label} {root} does not exist (set in [{SECTION}] of settings.toml or by option)")


def resolve_roots(
    data: Sequence[Path] = (),
    reference: Path | None = None,
    yearly: Sequence[Path] = (),
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> HeadRoots:
    """The roots of the options given, else of ``[hazard_heads]``, else the defaults; each must exist."""
    paths = load_paths(project_root=project_root, environ=environ)
    section = load_section(SECTION, project_root=paths.project_root, environ=environ)
    place = _placer(paths.project_root)
    data_roots = tuple(Path(p) for p in data) or tuple(
        place(p) for p in _paths(section.get("data_roots", []), "data_roots")) or (paths.data,)
    more: tuple[Path, ...] = ()
    if reference is None and "reference_root" in section:
        reference, *rest = (place(p) for p in _paths(section["reference_root"], "reference_root"))
        more = tuple(rest)
    yearly_roots = tuple(Path(p) for p in yearly) or tuple(
        place(p) for p in _paths(section.get("yearly_root", []), "yearly_root"))
    roots = HeadRoots(data=data_roots, reference=reference or data_roots[0], yearly=yearly_roots, more_reference=more)
    named = [*(("data root", r) for r in roots.data),
             *(("reference root", r) for r in (roots.reference, *roots.more_reference)),
             *(("yearly root", r) for r in roots.yearly)]
    _check(named)
    return roots


def base_folders(*, project_root: Path | None = None, environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """The extra folders of base files (``base_folders`` of ``[hazard_heads]``); each must exist."""
    paths = load_paths(project_root=project_root, environ=environ)
    section = load_section(SECTION, project_root=paths.project_root, environ=environ)
    place = _placer(paths.project_root)
    folders = tuple(place(p) for p in _paths(section.get("base_folders", []), "base_folders"))
    _check([("base folder", f) for f in folders])
    return folders


def base_file(work: Path, name: str, folders: Sequence[Path] | None = None) -> Path:
    """A file of a base: in the work folder, else in the first extra folder that holds it (the configured
    ``base_folders`` when ``folders`` is None); the work folder's path when none does."""
    for folder in (work, *(base_folders() if folders is None else folders)):
        if (folder / name).exists():
            return folder / name
    return work / name


__all__ = ["SECTION", "HeadRoots", "base_file", "base_folders", "resolve_roots"]
