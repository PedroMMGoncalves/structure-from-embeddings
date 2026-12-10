"""Local point clouds as a provider: a folder of the user's LAS/LAZ files (tool 1.3, SPEC_v1 5.1.2).

``add_local`` reads the header of every file of a folder (no points, but one
small chunk per file to date it when no year is given), checks that the files
share one projected CRS in metres and that a year can be known, and writes
two files in ``<workspace>/providers``: ``local-NAME_index.gpkg``, one
footprint per file from its header, then ``local-NAME.yaml``, the entry. The
entry has ``access.type: local``, a ``folder`` index, ``coverage: from-index``
and priority 100, so it serves its footprints wherever another provider
covers them too. The point-cloud files are read in place and never written,
moved or deleted.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..base.errors import ConfigError
from ..lidar.headers import GPS_ADJUSTED, CloudHeader, read_header, sample_date
from .indexes import FOLDER_LAYER
from .providers import (
    FROM_INDEX,
    LOCAL_PRIORITY,
    SCHEMA,
    Provider,
    entry_files,
    parse_entry,
    read_entry,
    shipped_folder,
    user_folder,
)

LOCAL_PREFIX = "local-"
NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,38}[a-z0-9])$")  # local-NAME is then a provider id
INDEX_SUFFIX = "_index.gpkg"
SURVEY = "local"
OVERLAP_SHARE = 0.10  # a file whose footprint overlaps another's by more than this share is reported
DEFAULT_GROUND = (2,)
DEFAULT_EXCLUDE = (7, 18)
CLOUD_SUFFIXES = (".las", ".laz")  # .copc.laz ends in .laz


@dataclass(frozen=True)
class LocalEntry:
    """What ``add_local`` wrote and found."""

    provider: Provider
    entry: Path
    index: Path
    files: int
    points: int
    crs: str
    years: tuple[int, int]
    km2: float
    warnings: tuple[str, ...]


def local_id(name: str) -> str:
    """The provider id of a local entry: ``local-<name>``."""
    return LOCAL_PREFIX + name


def check_name(name: str) -> str:
    """A local entry's name: 3 to 40 lower-case letters, digits or hyphens, a letter or digit at both ends.

    Checked before any file is read (ConfigError otherwise); ``local-<name>``
    is then a valid provider id.
    """
    if not NAME_PATTERN.match(name):
        raise ConfigError(f"the name {name!r} must be 3 to 40 lower-case letters, digits or '-', and start and end "
                          "with a letter or digit")
    return name


def point_cloud_files(folder: Path, recursive: bool) -> list[Path]:
    """The LAS, LAZ and COPC files of a folder (and of its subfolders when ``recursive``), sorted."""
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(path for path in candidates if path.is_file() and path.name.lower().endswith(CLOUD_SUFFIXES))


def _entries(workspace: str | Path) -> list[Provider]:
    """Every shipped and user entry as read, without checking the files they name (so a broken one can be replaced)."""
    return [read_entry(path, origin=origin) for folder, origin in ((shipped_folder(), "shipped"),
                                                                    (user_folder(workspace), "user"))
            for path in entry_files(folder)]


def _crs(headers: Sequence[CloudHeader], given: str | None, warnings: list[str]) -> str:
    """The one CRS of the files: given (checked), else the one their headers record."""
    from ..geo.area import check_grid_crs  # noqa: PLC0415

    geographic = [h for h in headers if h.crs_kind == "geographic"]
    if geographic:
        raise ConfigError(f"{geographic[0].path.name} is geographic: point clouds must be projected in metres")
    if given:
        chosen = check_grid_crs(given)
        recorded = sorted({h.crs for h in headers if h.crs and h.crs != chosen})
        if recorded:
            warnings.append(f"the headers record {', '.join(recorded)}; {chosen} as given is used")
        return chosen
    other = [h for h in headers if h.crs_kind == "other"]
    if other:
        raise ConfigError(f"{other[0].path.name} records a coordinate system that is not projected in metres with an "
                          "EPSG code: give the coordinate system")
    found = sorted({h.crs for h in headers if h.crs})
    if not found:
        raise ConfigError("Files have no coordinate system: give one")
    if len(found) > 1:
        raise ConfigError(f"the files have {len(found)} coordinate systems ({', '.join(found)}): put the files of each "
                          "in a folder of its own")
    missing = sum(1 for h in headers if not h.crs)
    if missing:
        warnings.append(f"{missing} files record no coordinate system: taken as {found[0]}")
    return check_grid_crs(found[0])


def _dates(headers: Sequence[CloudHeader], year: int | None) -> list[tuple[int, str | None]]:
    """The year (and date, when read) of each file: the year given, else that of its GPS time."""
    if year is not None:
        if not 1990 <= year <= dt.date.today().year + 1:
            raise ConfigError(f"the year {year} is not a flight year")
        return [(year, None) for _ in headers]
    unusable = [h for h in headers if h.gps_time != GPS_ADJUSTED]
    if unusable:
        raise ConfigError(f"GPS time is week time (or absent) in {len(unusable)} of {len(headers)} files, "
                          f"{unusable[0].path.name} first: give the year")
    found: list[tuple[int, str | None]] = []
    for header in headers:
        date = sample_date(header.path)
        if date is None:
            raise ConfigError(f"{header.path.name} has no point to date: give the year")
        found.append((date.year, date.isoformat()))
    return found


def _overlapping(boxes: Sequence[object]) -> int:
    """The number of footprints that another one overlaps by more than ``OVERLAP_SHARE`` of their area."""
    import shapely  # noqa: PLC0415

    tree = shapely.STRtree(boxes)
    count = 0
    for i, footprint in enumerate(boxes):
        area = footprint.area  # type: ignore[attr-defined]
        if area <= 0.0:
            continue
        for j in tree.query(footprint, predicate="intersects"):
            if int(j) != i and footprint.intersection(boxes[int(j)]).area > OVERLAP_SHARE * area:  # type: ignore[attr-defined]
                count += 1
                break
    return count


def _entry_text(entry: dict[str, object], folder: Path) -> str:
    import yaml  # noqa: PLC0415

    header = (f"# Local point clouds, read in place from {folder.as_posix()}; written by "
              "`sfe data providers add-local`.\n# The files are never written, moved or deleted. Run add-local again "
              "with --force after the folder changes.\n")
    return header + yaml.safe_dump(entry, sort_keys=False, allow_unicode=True, default_flow_style=None, width=110)


def add_local(
    name: str,
    folder: str | Path,
    workspace: str | Path,
    *,
    recursive: bool = False,
    crs: str | None = None,
    year: int | None = None,
    ground: Sequence[int] = DEFAULT_GROUND,
    exclude: Sequence[int] = DEFAULT_EXCLUDE,
    force: bool = False,
    log: Callable[[str], None] | None = None,
) -> LocalEntry:
    """Register a folder of LAS/LAZ files as the provider ``local-<name>`` of ``workspace``.

    ConfigError (exit 2) for an invalid or taken name (``force`` replaces an
    earlier local entry of that name), a folder without point clouds, files
    without one projected CRS in metres, or no year from GPS time without
    ``year``. Overlaps of more than 10% between footprints are a warning.
    """
    import geopandas as gpd  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    from ..geo.vectors import write_layers  # noqa: PLC0415

    check_name(name)
    provider_id = local_id(name)
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ConfigError(f"{folder} is not a folder")
    providers = user_folder(workspace)
    entry_path, index_path = providers / f"{provider_id}.yaml", providers / f"{provider_id}{INDEX_SUFFIX}"
    for provider in _entries(workspace):
        if provider.id == provider_id and not (force and provider.local and provider.path == entry_path):
            raise ConfigError(f"a provider {provider_id} exists ({provider.path}): choose another name"
                              + (", or give --force to replace it" if provider.local else ""))
    files = point_cloud_files(folder, recursive)
    if not files:
        raise ConfigError(f"No LAS/LAZ file in {folder}" + (" or its subfolders" if recursive else ""))
    overlap_ground = sorted(set(ground) & set(exclude))
    if overlap_ground:
        raise ConfigError(f"classes {overlap_ground} cannot be ground and excluded at once")
    warnings: list[str] = []
    headers = [read_header(path) for path in files]
    if log:
        log(f"{len(headers)} files read: {sum(h.points for h in headers):,} points")
    chosen = _crs(headers, crs, warnings)
    dates = _dates(headers, year)
    boxes = [box(*h.bounds) for h in headers]
    overlapping = _overlapping(boxes)
    if overlapping:
        warnings.append(f"{overlapping} files overlap others by more than {OVERLAP_SHARE:.0%}: duplicate flights?")
    frame = gpd.GeoDataFrame({
        "name": [h.path.relative_to(folder).as_posix() for h in headers],
        "year": [y for y, _ in dates], "date": [d for _, d in dates], "points": [h.points for h in headers],
        "bytes": [h.bytes for h in headers], "format": [h.format for h in headers],
    }, geometry=boxes, crs=chosen)
    years = (min(y for y, _ in dates), max(y for y, _ in dates))
    entry = {
        "schema": SCHEMA, "id": provider_id, "name": f"Local point clouds: {name}", "priority": LOCAL_PRIORITY,
        "verified": False, "coverage": FROM_INDEX, "access": {"type": "local", "test": "folder"},
        "crs": chosen, "grid_crs": chosen, "format": Counter(h.format for h in headers).most_common(1)[0][0],
        "classification": {"ground": [int(c) for c in ground], "exclude": [int(c) for c in exclude],
                           "withheld": "drop"},
        "year_from": "survey" if year is not None else "gps-time",
        "surveys": [{"id": SURVEY, "years": list(years),
                     "index": {"kind": "folder", "path": folder.as_posix(), "recursive": recursive,
                               "tiles": index_path.name}}],
        "licence": {"name": "user data"},
        "notes": f"{len(headers)} files; added on {dt.date.today().isoformat()}",
    }
    text = _entry_text(entry, folder)
    import yaml  # noqa: PLC0415

    provider = parse_entry(yaml.safe_load(text), entry_path, origin="user")
    from ..base.files import write_text_atomic  # noqa: PLC0415

    write_layers(index_path, {FOLDER_LAYER: frame})
    write_text_atomic(entry_path, text)
    km2 = float(frame.geometry.union_all().area) / 1e6
    return LocalEntry(provider, entry_path, index_path, len(headers), sum(h.points for h in headers), chosen, years,
                      km2, tuple(warnings))


__all__ = [
    "CLOUD_SUFFIXES",
    "DEFAULT_EXCLUDE",
    "DEFAULT_GROUND",
    "INDEX_SUFFIX",
    "LOCAL_PREFIX",
    "OVERLAP_SHARE",
    "LocalEntry",
    "add_local",
    "check_name",
    "local_id",
    "point_cloud_files",
]
