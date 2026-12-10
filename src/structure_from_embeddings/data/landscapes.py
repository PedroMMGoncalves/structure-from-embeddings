"""Registry of study landscapes.

A landscape is a named WGS84 box with the LiDAR flight year. The registry is a
YAML file (``configs/landscapes.yaml``) so that no box or year is hardcoded in
the analysis code.

Optional fields per landscape:

- ``source``: ``dgt`` (default, the Portuguese national survey, downloaded),
  ``local`` (LAS/LAZ files already on disk) or ``index`` (tiles listed in a
  text file of direct download links, selected by the corner in their name);
- ``laz_dir``: folder of the LAS/LAZ files, required for ``local``;
- ``laz_index``: URL or path of the link list, required for ``index``;
- ``tile_km``: side of the tiles in that list, default 2 (the PNOA tiles);
- ``crs``: projected CRS of the analysis grid in metres, default EPSG:3763.
  For ``local`` and ``index`` it must be the CRS of the point cloud;
- ``min_returns``: returns a cell needs to be scored, default 2000. Lower it
  for sparse surveys (a 40 m cell at 1 return/m² has about 1600);
- ``test_only``: true for a landscape that must never train a model. It is
  scored by the transfer experiment and left out of everything else;
- ``pool``: true for a landscape drawn at random for the scaling test
  (``sfe data sample``). It trains the scaling models and is
  never tested; every other experiment leaves it out.

A landscape added from a polygon layer (``sfe data add --aoi``) has
``source: provider``: it is gridded from the point clouds of a provider
entry (``provider``, ``survey``) by the rule of ``lidar/blocks.py``, on the
cells whose centre lies inside its polygon (``shape``, WKT in ``crs``).
Its ``year`` is the one given (``year_from: given``) or, until the build
reads the points, the year of its tiles or its survey (``index``,
``survey``); its name may hold capitals and '-'.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..base.constants import BUFFER_M, PT_TM06
from ..base.errors import ConfigError, DataError
from ..base.files import write_text_atomic
from ..base.optional import require

DEFAULT_REGISTRY = Path("configs") / "landscapes.yaml"
TABLE_NAME = "table_40m.csv"
DEFAULT_CRS = PT_TM06
SOURCES = ("dgt", "local", "index", "provider")
DEFAULT_MIN_RETURNS = 2000
REGISTERED_YEAR_FROM = ("given", "index", "survey")  # how a registered year was found; the build of the points ends all but given
PROVIDER_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # the names of landscapes added from a polygon layer
NAME_LENGTH = "1 to 64 characters"  # what PROVIDER_NAME allows, in words


@dataclass(frozen=True)
class Landscape:
    """One study landscape."""

    name: str
    label: str
    year: int
    bbox: tuple[float, float, float, float]
    crs: str = DEFAULT_CRS
    source: str = "dgt"
    laz_dir: str | None = None
    laz_index: str | None = None
    min_returns: int = DEFAULT_MIN_RETURNS
    test_only: bool = False
    pool: bool = False
    tile_km: float = 2.0
    provider: str | None = None
    survey: str | None = None
    shape: str | None = None
    year_from: str = "given"

    def directory(self, data_root: str | Path) -> Path:
        return Path(data_root) / self.name

    def table_path(self, data_root: str | Path) -> Path:
        """The main table: ``table_40m.csv``, or that of the cell size of the data root (``data.tables``)."""
        from .tables import main_table_file, root_cell_size  # noqa: PLC0415

        return self.directory(data_root) / main_table_file(root_cell_size(data_root))


def load_registry(
    path: str | Path | Sequence[str | Path] = DEFAULT_REGISTRY,
    *,
    data_root: str | Path | None = None,
    warn: bool = True,
) -> dict[str, Landscape]:
    """Read one registry file, or several merged in order, and validate every entry.

    A landscape name may appear in one file only. Landscapes whose cell grids
    lie closer than ``BUFFER_M`` to each other (``close_grids``) are logged as
    a warning: the committed registries keep their boxes, and every held-out
    test keeps its training cells that far from the cells it predicts. Every
    such pair is listed, except the copies of one ground (``same_grid``: the
    same box built again by another rule, or flown in another year), which
    are counted in one line. With ``data_root`` the gaps are those of the
    built grids where the landscapes are built (``grid_extent``). ``warn``
    False leaves the check out (a reader that only avoids the landscapes).
    """
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    merged: dict[str, Landscape] = {}
    for item in paths:
        for name, landscape in _read_registry(Path(item)).items():
            if name in merged:
                raise ConfigError(f"landscape {name!r} is defined in more than one registry")
            merged[name] = landscape
    if not merged:
        raise ConfigError("no landscape registry given")
    if warn:
        _warn_close_grids(merged.values(), data_root)
    return merged


def _read_registry(path: Path) -> dict[str, Landscape]:
    """The validated entries of one registry file."""
    if not path.is_file():
        raise ConfigError(f"landscape registry not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("landscapes")
    if not isinstance(entries, dict) or not entries:
        raise ConfigError(f"{path} has no landscapes mapping")
    registry: dict[str, Landscape] = {}
    for name, entry in entries.items():
        try:
            bbox = tuple(float(v) for v in entry["bbox"])
            year = int(entry["year"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"landscape {name!r}: needs a numeric year and bbox") from exc
        if len(bbox) != 4 or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ConfigError(f"landscape {name!r}: bbox must be min_lon, min_lat, max_lon, max_lat")
        if not (-180 <= bbox[0] <= 180 and -90 <= bbox[1] <= 90):
            raise ConfigError(f"landscape {name!r}: bbox is not in WGS84 degrees")
        source = str(entry.get("source", "dgt"))
        if source not in SOURCES:
            raise ConfigError(f"landscape {name!r}: source must be one of {SOURCES}")
        laz_dir = entry.get("laz_dir")
        if source == "local" and not laz_dir:
            raise ConfigError(f"landscape {name!r}: a local source needs laz_dir")
        laz_index = entry.get("laz_index")
        if source == "index" and not laz_index:
            raise ConfigError(f"landscape {name!r}: an index source needs laz_index")
        try:
            min_returns = int(entry.get("min_returns", DEFAULT_MIN_RETURNS))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"landscape {name!r}: min_returns must be an integer") from exc
        if min_returns < 1:
            raise ConfigError(f"landscape {name!r}: min_returns must be positive")
        try:
            tile_km = float(entry.get("tile_km", 2.0))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"landscape {name!r}: tile_km must be a number") from exc
        if tile_km <= 0:
            raise ConfigError(f"landscape {name!r}: tile_km must be positive")
        if entry.get("pool") and entry.get("test_only"):
            raise ConfigError(f"landscape {name!r}: a pool landscape cannot be test-only")
        provider, survey, shape, year_from = _provider_keys(str(name), entry, source)
        registry[str(name)] = Landscape(
            str(name),
            str(entry.get("label", name)),
            year,
            (bbox[0], bbox[1], bbox[2], bbox[3]),
            crs=str(entry.get("crs", DEFAULT_CRS)),
            source=source,
            laz_dir=str(laz_dir) if laz_dir else None,
            laz_index=str(laz_index) if laz_index else None,
            min_returns=min_returns,
            test_only=bool(entry.get("test_only", False)),
            pool=bool(entry.get("pool", False)),
            tile_km=tile_km,
            provider=provider,
            survey=survey,
            shape=shape,
            year_from=year_from,
        )
    return registry


def _provider_keys(name: str, entry: Mapping[str, object], source: str
                   ) -> tuple[str | None, str | None, str | None, str]:
    """The keys of a landscape added from a polygon layer: provider, survey, shape and year_from."""
    provider = entry.get("provider")
    if source == "provider" and not provider:
        raise ConfigError(f"landscape {name!r}: a provider source needs provider (an id of sfe data providers list)")
    shape = entry.get("shape")
    if shape is not None and not str(shape).lstrip().upper().startswith(("POLYGON", "MULTIPOLYGON")):
        raise ConfigError(f"landscape {name!r}: shape must be a polygon as WKT")
    year_from = str(entry.get("year_from", "given"))
    if year_from not in REGISTERED_YEAR_FROM:
        raise ConfigError(f"landscape {name!r}: year_from must be one of {REGISTERED_YEAR_FROM}")
    return (str(provider) if provider else None, None if entry.get("survey") is None else str(entry["survey"]),
            None if shape is None else str(shape), year_from)


def provider_line(landscape: Landscape) -> str:
    """The registry line of a landscape added from a polygon layer (flow style, as `append_lines` writes it)."""
    def text(value: object) -> str:
        return '"' + str(value).replace('"', "'") + '"'

    west, south, east, north = landscape.bbox
    parts = [f"label: {text(landscape.label)}", f"year: {int(landscape.year)}",
             f"bbox: [{west:.6f}, {south:.6f}, {east:.6f}, {north:.6f}]", "source: provider",
             f"provider: {landscape.provider}", f"survey: {text(landscape.survey)}", f"crs: {text(landscape.crs)}",
             f"year_from: {landscape.year_from}", f"min_returns: {int(landscape.min_returns)}"]
    if landscape.test_only:
        parts.append("test_only: true")
    if landscape.shape:
        parts.append(f"shape: {text(landscape.shape)}")
    return f"  {landscape.name}: {{{', '.join(parts)}}}\n"


def append_lines(path: str | Path, lines: Sequence[str]) -> Path:
    """Append registry lines to ``path``, writing the file with its ``landscapes:`` key when it does not exist."""
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.is_file() else (
        "# Landscapes of this workspace, added from polygon layers (sfe data add --aoi).\nlandscapes:\n")
    separator = "" if not text or text.endswith("\n") else "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text + separator + "".join(lines))
    return path


def set_registered_year(path: str | Path, name: str, year: int) -> bool:
    """Write ``year`` into the one-line entry of ``name`` (as `provider_line` wrote it); False when not found."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(rf"^(  {re.escape(name)}: \{{.*?\byear: )(\d+)(,.*)$", re.MULTILINE)
    found = pattern.search(text)
    if found is None:
        return False
    if int(found.group(2)) != int(year):
        write_text_atomic(path, text[:found.start(2)] + str(int(year)) + text[found.end(2):])
    return True


def grid_extent(landscape: Landscape, data_root: str | Path | None = None) -> tuple[float, float, float, float]:
    """Left, bottom, right and top of the cell grid of a landscape, in its CRS.

    The built grid when ``data_root`` holds the landscape's 2 m rasters
    (``geo.rasters.read_grid``): a Portuguese landscape is built on the mosaic
    of whole published tiles, up to a tile larger than its box. Else the grid
    of its box (``geo.grid.box_grid``), as ``data build`` snaps a box.
    """
    from ..geo.grid import CELL_SIZE_M, box_grid  # noqa: PLC0415

    if data_root is not None:
        from ..geo.rasters import read_grid, surfaces_exist  # noqa: PLC0415

        folder = landscape.directory(data_root)
        if surfaces_exist(folder):
            left, top, n_rows, n_cols = read_grid(folder)
            return left, top - n_rows * CELL_SIZE_M, left + n_cols * CELL_SIZE_M, top
    left, top, n_rows, n_cols = box_grid(landscape.bbox, landscape.crs)
    return left, top - n_rows * CELL_SIZE_M, left + n_cols * CELL_SIZE_M, top


def _gap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Metres between two extents: the distance of their nearest edges, or minus the overlap when they overlap."""
    gx = max(a[0], b[0]) - min(a[2], b[2])
    gy = max(a[1], b[1]) - min(a[3], b[3])
    return math.hypot(gx, gy) if gx > 0 and gy > 0 else max(gx, gy)


def grids_clash(a: Landscape, b: Landscape, data_root: str | Path | None = None) -> bool:
    """Whether two landscapes would share cells or cell edges.

    In one CRS their grids, snapped outward to the cells as ``data build``
    snaps them (the built grids where ``data_root`` holds them,
    ``grid_extent``), clash when they overlap or touch. Landscapes of
    different CRS are compared by their WGS84 boxes, touching boxes again
    counting as a clash.
    """
    if a.crs != b.crs:
        return not (a.bbox[2] < b.bbox[0] or b.bbox[2] < a.bbox[0] or a.bbox[3] < b.bbox[1] or b.bbox[3] < a.bbox[1])
    return _gap(grid_extent(a, data_root), grid_extent(b, data_root)) <= 0.0


def same_grid(a: Landscape, b: Landscape) -> bool:
    """Whether two landscapes have the same cell grid: one CRS, the same snapped origin and shape.

    Such landscapes are copies of one ground, decided by the grid and never by
    the name: a box built again by another rule (the Portuguese landscapes
    gridded from their points) or flown in another year (the Navarra pairs).
    The grid is that of the registered box: a Portuguese landscape and its
    copy gridded from the points are built on different grids (the whole
    published tiles, the box) over the same ground.
    """
    return a.crs == b.crs and grid_extent(a) == grid_extent(b)


def close_grids(landscapes: Iterable[Landscape], buffer_m: float = BUFFER_M,
                data_root: str | Path | None = None) -> list[tuple[str, str, float]]:
    """``(a, b, gap)`` for every two landscapes of one CRS whose grids lie closer than ``buffer_m``, in order.

    ``gap`` is in metres between the nearest grid edges, negative by the
    overlap when the grids overlap (``grid_extent``: the built grids where
    ``data_root`` holds them).
    """
    chosen = list(landscapes)
    extents = [grid_extent(ls, data_root) for ls in chosen]
    found = []
    for i, a in enumerate(chosen):
        for j in range(i + 1, len(chosen)):
            if chosen[j].crs == a.crs:
                gap = _gap(extents[i], extents[j])
                if gap < buffer_m:
                    found.append((a.name, chosen[j].name, gap))
    return found


def _built(landscape: Landscape, data_root: str | Path | None) -> bool:
    """Whether ``data_root`` holds the built 2 m rasters of a landscape (``grid_extent`` then reads its grid)."""
    if data_root is None:
        return False
    from ..geo.rasters import surfaces_exist  # noqa: PLC0415

    return bool(surfaces_exist(landscape.directory(data_root)))


def _basis(a: Landscape, b: Landscape, data_root: str | Path | None) -> str:
    """What a gap of ``close_grids`` was measured on: ``built grids``, ``one built grid`` or ``boxes``.

    A built Portuguese landscape covers whole published tiles, so a pair's gap changes as its landscapes are
    built: one run gave 120 m, 160 m and 120 m again for one pair, with nothing to tell the three apart
    (toolbox trial).
    """
    built = _built(a, data_root) + _built(b, data_root)
    return ("boxes", "one built grid", "built grids")[built]


def _warn_close_grids(landscapes: Iterable[Landscape], data_root: str | Path | None = None) -> None:
    """Log the pairs of ``close_grids``, every one but the copies of one ground, and the count of the copies.

    Nothing when a grid cannot be placed: without rasterio, or with a CRS it
    does not know, the registry still loads; the check informs, and
    ``data build`` reports such a landscape.
    """
    chosen = {landscape.name: landscape for landscape in landscapes}
    try:
        pairs = close_grids(chosen.values(), data_root=data_root)
        copies = sum(same_grid(chosen[a], chosen[b]) for a, b, _gap in pairs)
        others = [(a, b, gap) for a, b, gap in pairs if not same_grid(chosen[a], chosen[b])]
    except (ImportError, ConfigError, DataError, ValueError):  # MissingDependencyError is a ConfigError
        return
    log = logging.getLogger(__name__)
    if others:
        shown = ", ".join(f"{a} and {b} ({gap:g} m, {_basis(chosen[a], chosen[b], data_root)})"
                          for a, b, gap in others)
        log.warning("%d pair(s) of landscapes have grids closer than %g m: %s; held-out tests leave out the "
                    "training cells within %g m of the cells they predict", len(others), BUFFER_M, shown, BUFFER_M)
    if copies:
        log.warning("%d %s of landscapes %s of the same ground (identical grids)", copies,
                    "pair" if copies == 1 else "pairs", "is a copy" if copies == 1 else "are copies")


def add_landscape(
    path: str | Path,
    name: str,
    bbox: tuple[float, float, float, float],
    year: int,
    label: str | None = None,
    *,
    source: str = "dgt",
    laz_dir: str | Path | None = None,
    crs: str | None = None,
    test_only: bool = False,
    min_returns: int | None = None,
    data_root: str | Path | None = None,
) -> Landscape:
    """Append a landscape to a registry file and return it.

    ``source`` is ``dgt`` (the Portuguese survey, downloaded) or ``local``
    (point clouds in ``laz_dir``, in the projected ``crs``).

    The name must be new, lower-case letters, digits or underscores, and the
    box must not clash with a registered landscape (``grids_clash``: grids
    that overlap or touch; the built grid of a registered landscape that
    ``data_root`` holds): such landscapes would share cells or cell edges
    between training and testing. The file is appended to, so its comments
    and layout are kept.
    """
    path = Path(path)
    if not name or not name.replace("_", "").isalnum() or name != name.lower():
        raise ConfigError(f"landscape name {name!r} must be lower-case letters, digits or '_'")
    registry = load_registry(path, data_root=data_root)
    if name in registry:
        raise ConfigError(f"landscape {name!r} is already registered")
    other = next((known for known in registry if known.casefold() == name.casefold()), None)
    if other is not None:
        raise ConfigError(f"landscape {name} differs from {other} only in case: the two would share one "
                          "folder on Windows; give it another name")
    west, south, east, north = (float(v) for v in bbox)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ConfigError("bbox must be min_lon, min_lat, max_lon, max_lat in WGS84 degrees")
    new = Landscape(name, label or name, int(year), (west, south, east, north), crs=crs or DEFAULT_CRS)
    clash = [ls.name for ls in registry.values() if grids_clash(new, ls, data_root)]
    if clash:
        raise ConfigError(f"the grid of the box overlaps or touches that of registered landscape(s) {clash}")
    if source not in ("dgt", "local"):
        raise ConfigError("source must be 'dgt' or 'local'")
    extra = ""
    if source == "local":
        if not laz_dir or not crs:
            raise ConfigError("a local landscape needs the point-cloud folder and its CRS")
        folder = Path(laz_dir).as_posix().replace('"', "'")
        extra += f', source: local, laz_dir: "{folder}", crs: "{crs}"'
    if min_returns is not None:
        extra += f", min_returns: {int(min_returns)}"
    if test_only:
        extra += ", test_only: true"
    text = path.read_text(encoding="utf-8")
    shown = (label or name).replace('"', "'")
    line = (
        f'  {name}: {{label: "{shown}", year: {int(year)}, '
        f"bbox: [{west:.4f}, {south:.4f}, {east:.4f}, {north:.4f}]{extra}}}\n"
    )
    separator = "" if text.endswith("\n") else "\n"
    write_text_atomic(path, text + separator + line)
    return load_registry(path)[name]


def point_cloud_box(
    laz_dir: Path,
    crs: str,
    box: tuple[float, float, float, float] | None,
    log: Callable[[str], None],
) -> tuple[tuple[float, float, float, float], str]:
    """The WGS84 box and the projected CRS of the LAS/LAZ files in ``laz_dir``.

    A ``crs`` or ``box`` given is kept; otherwise the CRS recorded in the
    files and their joint extent are used. Needs rasterio (the ``geo``
    extra); only the file headers are read.
    """
    transform_bounds = require(
        "rasterio.warp", extra="geo", feature="data add --laz-dir"
    ).transform_bounds

    from ..lidar.surfaces import point_cloud_extent, point_cloud_files  # noqa: PLC0415

    files = list(point_cloud_files(laz_dir).values())  # whatever the case of the extension, as `data build`
    if not files:
        raise DataError(f"no LAS/LAZ file in {laz_dir}")
    extent, found = point_cloud_extent(files)
    crs = crs or found or ""
    if not crs:
        raise ConfigError(
            "the files do not record their CRS; give it with --crs as EPSG:n (projected, in metres)"
        )
    if box is None:
        west, south, east, north = transform_bounds(crs, "EPSG:4326", *extent)
        box = (west, south, east, north)
    log(f"{len(files)} file(s), {crs}")
    return box, crs


def select(registry: dict[str, Landscape], names: list[str] | None) -> list[Landscape]:
    """Return the named landscapes, or all of them when ``names`` is empty."""
    if not names:
        return list(registry.values())
    missing = [n for n in names if n not in registry]
    if missing:
        raise ConfigError(f"unknown landscape(s) {missing}; known: {sorted(registry)}")
    return [registry[n] for n in names]


def choose(
    registry: Mapping[str, Landscape],
    names: Sequence[str] | None = None,
    data_root: str | Path | None = None,
    *,
    built: bool | None = None,
    pool: bool | None = None,
    test_only: bool | None = None,
    tables: Sequence[str] = (),
) -> list[Landscape]:
    """The landscapes a command works on: ``select``, then every filter given.

    ``names`` come in the given order (an unknown name is a ConfigError),
    else the registry order; nothing is sorted or de-duplicated. A filter
    left at None keeps every landscape: ``built`` keeps those whose main
    table exists (True) or not (False), ``pool`` and ``test_only`` those
    with (True) or without (False) the flag, and ``tables`` those that have
    every named table of ``data.tables.TABLES``. ``built`` and ``tables``
    need ``data_root``.
    """
    from .tables import TABLES  # noqa: PLC0415

    chosen = select(dict(registry), list(names) if names else None)
    if built is not None or tables:
        if data_root is None:
            raise ValueError("choose needs data_root to look for tables")
        root = Path(data_root)
        if built is not None:
            chosen = [ls for ls in chosen if ls.table_path(root).is_file() == built]
        for table in tables:
            chosen = [ls for ls in chosen if (ls.table_path(root) if table == "main"
                                              else ls.directory(root) / TABLES[table].file).is_file()]
    if pool is not None:
        chosen = [ls for ls in chosen if ls.pool == pool]
    if test_only is not None:
        chosen = [ls for ls in chosen if ls.test_only == test_only]
    return chosen


__all__ = [
    "DEFAULT_CRS",
    "DEFAULT_MIN_RETURNS",
    "DEFAULT_REGISTRY",
    "NAME_LENGTH",
    "PROVIDER_NAME",
    "SOURCES",
    "TABLE_NAME",
    "REGISTERED_YEAR_FROM",
    "Landscape",
    "add_landscape",
    "append_lines",
    "choose",
    "close_grids",
    "grid_extent",
    "grids_clash",
    "load_registry",
    "point_cloud_box",
    "provider_line",
    "same_grid",
    "select",
    "set_registered_year",
]
