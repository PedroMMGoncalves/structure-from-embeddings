"""Tile indexes of the provider entries: the tiles of a survey with their footprints (SPEC_v1 5.1.3, step 4).

A survey's ``index`` says how its tiles are listed:

- ``folder``: the footprints that ``sfe data providers add-local`` wrote from
  the file headers (``<entry>_index.gpkg``, layer ``tiles``);
- ``file``: a published tile list (one URL per line), shipped with the entry
  or given by URL; each tile lies where its file name says by the entry's
  ``tile.naming`` (`catalog.naming`);
- ``stac``: a STAC API search (``url``, ``collection``, ``page_limit`` and a
  ``fields`` map of the item's name, asset URL and date), paged through its
  ``next`` links. ``latest_only`` keeps the highest ``_vNN`` revision of a tile.

`list_tiles` reads what needs no request (folders and shipped lists) and gives
None for the others, so that a coverage lookup and a plan never make one.
`find_tiles` lists the tiles of a box for any kind: a list given by URL is
downloaded once, a STAC search is made per box, and both are kept in
``<workspace>/cache/index/<id>/`` for 30 days (``<survey>.txt``, ``<survey>.json``).
The ``wfs`` and ``template`` kinds of the worked examples have no reader yet.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..base.errors import ConfigError, DataError
from .http import RETRY_CODES, USER_AGENT, backoff_seconds, retry_after_seconds, wait_checked
from .providers import Provider, Survey

FOLDER_LAYER = "tiles"  # the layer of a folder index
REMOTE_PREFIXES = ("http://", "https://", "ftp://")
CACHE_FOLDER = ("cache", "index")  # <workspace>/cache/index/<provider>/<survey>.txt or .json
CACHE_DAYS = 30.0
STAC_PAGES = 500  # at most this many pages of one search
TIMEOUT_S = 120.0
TILE_SUFFIXES = (".laz", ".las")  # .copc.laz ends in .laz
GRID_SNAP_M = 5.0  # a STAC box in degrees, moved into the entry's CRS, this close to a tile of its grid is that tile
SLIVER_M2 = 1.0  # a tile that shares less area with a geometry is not one of its tiles: the slivers a
# reprojection leaves across a tile line are fractions of a square millimetre, a real strip is metres wide
SHA256_MULTIHASH = "1220"  # the prefix of a sha256 in a STAC file:checksum (multihash, hex)


@dataclass(frozen=True)
class Tile:
    """One point-cloud tile: its name, where it is (URL or file), its bounds in the provider's CRS.

    ``bytes`` and ``sha256`` are what the index says of the file, when it says it.
    """

    name: str
    source: str
    bounds: tuple[float, float, float, float]
    survey: str
    year: int | None = None
    date: str | None = None
    bytes: int | None = None
    sha256: str | None = None


def remote(location: str) -> bool:
    """Whether an index location needs a request (a URL) rather than a file."""
    return str(location).lower().startswith(REMOTE_PREFIXES)


def readable_offline(survey: Survey) -> bool:
    """Whether the survey's tiles are listed without a request."""
    return survey.kind == "folder" or (survey.kind == "file" and not remote(str(survey.index["url"])))


def list_tiles(provider: Provider, survey: Survey) -> list[Tile] | None:
    """The tiles of a survey, or None when its index needs a request (see `find_tiles`)."""
    if not readable_offline(survey):
        return None
    if survey.kind == "folder":
        return _folder_tiles(provider, survey)
    return _file_tiles(provider, survey, None)


def _folder_tiles(provider: Provider, survey: Survey) -> list[Tile]:
    """The footprints of a local folder, as ``add-local`` wrote them from the headers."""
    from ..base.optional import require  # noqa: PLC0415

    pyogrio = require("pyogrio", extra="geo", feature="reading the footprints of local point clouds")
    path = provider.resolve(str(survey.index["tiles"]))
    try:
        frame = pyogrio.read_dataframe(path, layer=FOLDER_LAYER)
    except Exception as exc:  # noqa: BLE001 - any reading failure is the same refusal
        raise ConfigError(f"{provider.id}: the footprints {path} cannot be read ({exc}); run add-local again") from exc
    folder = str(survey.index["path"])
    tiles = []
    for row in frame.itertuples(index=False):
        bounds = tuple(float(v) for v in row.geometry.bounds)
        tiles.append(Tile(
            name=str(row.name), source=str(provider.resolve(folder) / str(row.name)),
            bounds=(bounds[0], bounds[1], bounds[2], bounds[3]), survey=survey.id,
            year=None if _missing(row.year) else int(row.year), date=None if _missing(row.date) else str(row.date),
            bytes=None if _missing(row.bytes) else int(row.bytes),
        ))
    return tiles


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _list_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise DataError(f"tile index not found: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def _file_tiles(provider: Provider, survey: Survey, lines: Sequence[str] | None) -> list[Tile]:
    """The tiles of a tile list (shipped with the entry, or ``lines``), placed by the entry's ``tile.naming``.

    A line whose file name the naming does not match is left out; a list of
    which no line matches is a ConfigError naming the entry, the list and its
    first line. The year of a tile is the one its name gives
    (`catalog.naming.TileNaming.year`: the ``{year}`` of the line as listed,
    the one the pattern matched, before the format's extension is added)
    only when the entry says the index gives it (``year_from: index``);
    otherwise it is the survey's year when the survey has one, else None
    (known once the points are read).
    """
    naming, size = provider.naming, provider.tile.get("size_m")
    if naming is None or not size:  # parse_entry refuses such an entry
        raise ConfigError(f"{provider.id}: a file index needs tile.size_m and a tile.naming mapping in the entry")
    width, height = float(size[0]), float(size[1])
    single = survey.years[0] if survey.years[0] == survey.years[1] else None
    named = provider.year_from == "index"
    listed = str(survey.index["url"])
    tiles = []
    first = None
    for line in lines if lines is not None else _list_lines(provider.resolve(listed)):
        as_listed = url = line.strip()
        if not url:
            continue
        bounds = naming.bounds(url, width, height)
        if bounds is None:
            first = url if first is None else first
            continue
        if not url.lower().endswith(TILE_SUFFIXES):  # some lists leave out the extension of the format
            url += "." + provider.format
        tiles.append(Tile(name=url.rsplit("/", 1)[-1], source=url, bounds=bounds, survey=survey.id,
                          year=(naming.year(url, listed=as_listed) or single) if named else single))
    if first is not None and not tiles:
        raise ConfigError(f"{provider.id}: no line of the tile list of survey {survey.id} ({listed}) matches "
                          f"tile.naming {naming.pattern!r}; its first line: {first[:200]!r}. Correct the pattern "
                          f"of the entry {provider.path}")
    return tiles


def tiles_within(tiles: Sequence[Tile], geometry: Any) -> list[Tile]:
    """The tiles whose footprint shares area with ``geometry`` (in the provider's CRS), in their order.

    A tile that shares less than ``SLIVER_M2`` is left out: an area whose edges lie on the tile lines, reprojected
    from EPSG:4326 as the coverage lookup does, would otherwise meet the next row of tiles too.
    """
    import shapely  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    if not tiles or geometry is None or geometry.is_empty:
        return []
    boxes = [box(*tile.bounds) for tile in tiles]
    shapely.prepare(geometry)
    hits = sorted(int(i) for i in shapely.STRtree(boxes).query(geometry, predicate="intersects"))
    return [tiles[i] for i in hits if boxes[i].intersection(geometry).area >= SLIVER_M2]


# ---------------------------------------------------------------------- indexes read by a request


def index_cache(workspace: str | Path) -> Path:
    """``<workspace>/cache/index``: the indexes read by a request, kept for 30 days."""
    return Path(workspace).joinpath(*CACHE_FOLDER)


def _box_in(provider: Provider, bbox: Sequence[float]) -> tuple[float, float, float, float]:
    """A box in EPSG:4326 as a box in the provider's CRS (its edges densified)."""
    from pyproj import Transformer  # noqa: PLC0415

    moved = Transformer.from_crs("EPSG:4326", provider.crs, always_xy=True).transform_bounds(
        float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]), densify_pts=21)
    return float(moved[0]), float(moved[1]), float(moved[2]), float(moved[3])


def _in_box(tiles: Sequence[Tile], provider: Provider, bbox: Sequence[float]) -> list[Tile]:
    west, south, east, north = _box_in(provider, bbox)
    return [t for t in tiles if t.bounds[0] < east and t.bounds[2] > west and t.bounds[1] < north and t.bounds[3] > south]


def request(provider: Provider, call: Callable[[], Any], what: str, *,
            sleep: Callable[[float], None] | None = None, check: Callable[[], None] | None = None) -> Any:
    """A response of ``call()``, retried up to ``limits.retries`` times on 429, 5xx and failed connections.

    The waits are those of `catalog.http.backoff_seconds` (Retry-After when
    given). ``check`` is the run's cancel check: it is called before each
    call and at least every 5 s of a wait (`catalog.http.wait_checked`). A
    refusal or a last failure is a DataError naming ``what`` and the HTTP
    code (``status`` on the error) or the error class.
    """
    retries = int(provider.limits["retries"])
    wait = sleep or time.sleep
    for attempt in range(retries + 1):
        if check is not None:
            check()
        try:
            response = call()
        except OSError as exc:  # requests' errors are OSErrors
            if attempt >= retries:
                raise DataError(f"{what}: no answer ({type(exc).__name__})") from exc
            wait_checked(backoff_seconds(attempt), wait, check=check)
            continue
        code = int(response.status_code)
        if code in RETRY_CODES and attempt < retries:
            after = retry_after_seconds(response.headers.get("Retry-After")) if code in (429, 503) else None
            response.close()
            wait_checked(backoff_seconds(attempt, retry_after=after), wait, check=check)
            continue
        if code >= 400:
            response.close()
            error = DataError(f"{what}: HTTP {code}")
            error.status = code  # type: ignore[attr-defined]
            raise error
        return response
    raise AssertionError("unreachable")  # pragma: no cover


def _session(session: Any) -> Any:
    if session is not None:
        return session
    from ..base.optional import require  # noqa: PLC0415

    made = require("requests", extra="dgt", feature="reading a tile index online").Session()
    made.headers["User-Agent"] = USER_AGENT
    return made


def _fresh(path: Path, now: float, days: float = CACHE_DAYS) -> bool:
    return path.is_file() and now - path.stat().st_mtime < days * 86400.0


def _remote_list(provider: Provider, survey: Survey, cache: Path | None, session: Any, now: float,
                 sleep: Callable[[float], None] | None, check: Callable[[], None] | None) -> list[str]:
    """The lines of a tile list given by URL: from the cache when fresh, else downloaded (and cached)."""
    from ..base.files import write_text_atomic  # noqa: PLC0415

    path = None if cache is None else cache / provider.id / f"{_slug(survey.id)}.txt"
    if path is not None and _fresh(path, now):
        return path.read_text(encoding="utf-8").splitlines()
    url = str(survey.index["url"])
    client = _session(session)
    response = request(provider, lambda: client.get(url, timeout=TIMEOUT_S), f"{provider.id} tile list {url}",
                       sleep=sleep, check=check)
    try:
        text = str(response.text)
    finally:
        response.close()
    if path is not None:
        write_text_atomic(path, text)
    return text.splitlines()


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in text) or "survey"


def _field(item: Mapping[str, Any], path: str) -> Any:
    """A dotted field of a STAC item (``id``, ``properties.datetime``), also looked up under ``properties``."""
    for root in (item, item.get("properties") or {}):
        value: Any = root
        for key in path.split("."):
            value = value.get(key) if isinstance(value, Mapping) else None
        if value is not None:
            return value
    return None


def _asset(item: Mapping[str, Any], spec: str) -> Mapping[str, Any] | None:
    """The asset ``assets.<name>.href`` names; ``<laz>`` is the one whose type or href is a LAS/LAZ file."""
    name = spec.split(".")[1] if spec.startswith("assets.") and spec.count(".") >= 2 else "<laz>"
    assets = item.get("assets") or {}
    if name != "<laz>":
        found = assets.get(name)
        return found if isinstance(found, Mapping) else None
    for asset in assets.values():
        kind = str(asset.get("type") or "").lower()
        href = str(asset.get("href") or "").split("?", 1)[0].lower()
        if "laz" in kind or "las" in kind or href.endswith(TILE_SUFFIXES):
            return asset if isinstance(asset, Mapping) else None
    return None


def _stac_bounds(item: Mapping[str, Any], provider: Provider) -> tuple[float, float, float, float] | None:
    properties = item.get("properties") or {}
    native = properties.get("proj:bbox")
    code = properties.get("proj:code") or (f"EPSG:{properties['proj:epsg']}" if properties.get("proj:epsg") else None)
    if native and code == provider.crs:
        values = [float(v) for v in native]
        return (values[0], values[1], values[3], values[4]) if len(values) == 6 else (
            values[0], values[1], values[2], values[3])
    box = item.get("bbox")
    if not box:
        return None
    values = [float(v) for v in box]
    west, south, east, north = (values[0], values[1], values[3], values[4]) if len(values) == 6 else values[:4]
    return _on_grid(_box_in(provider, (west, south, east, north)), provider)


def _on_grid(bounds: tuple[float, float, float, float], provider: Provider) -> tuple[float, float, float, float]:
    """The tile of the entry's grid (``tile.size_m``, on its lines) that ``bounds`` is within ``GRID_SNAP_M`` of.

    A box in degrees moved into a projected CRS is the envelope of a curved outline: for the 1 km tiles of the
    DGT survey a metre or so wider than the tile, which would make a landscape on the tile lines meet the tiles
    around it. ``bounds`` is kept when it is no tile of the grid.
    """
    size = provider.tile.get("size_m")
    if not size:
        return bounds
    width, height = float(size[0]), float(size[1])
    snapped = (round(bounds[0] / width) * width, round(bounds[1] / height) * height,
               round(bounds[2] / width) * width, round(bounds[3] / height) * height)
    close = all(abs(a - b) <= GRID_SNAP_M for a, b in zip(bounds, snapped, strict=True))
    if close and snapped[2] - snapped[0] == width and snapped[3] - snapped[1] == height:
        return snapped
    return bounds


def stac_tile(provider: Provider, survey: Survey, item: Mapping[str, Any]) -> Tile | None:
    """A Tile from a STAC item, by the survey's ``fields``; None when it has no point-cloud asset or no bounds."""
    fields = dict(survey.index.get("fields") or {})
    name, asset = _field(item, str(fields.get("name", "id"))), _asset(item, str(fields.get("url", "assets.<laz>.href")))
    bounds = _stac_bounds(item, provider)
    if not name or asset is None or not asset.get("href") or bounds is None:
        return None
    date = _field(item, str(fields.get("date", "datetime")))
    single = survey.years[0] if survey.years[0] == survey.years[1] else None
    year = int(str(date)[:4]) if provider.year_from == "index" and date and str(date)[:4].isdigit() else single
    checksum = str(asset.get("file:checksum") or "").lower()
    size = asset.get("file:size")
    return Tile(name=str(name), source=str(asset["href"]), bounds=bounds, survey=survey.id, year=year,
                date=None if date is None else str(date)[:10],
                bytes=int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) else None,
                sha256=checksum[len(SHA256_MULTIHASH):] if checksum.startswith(SHA256_MULTIHASH)
                and len(checksum) == 68 else None)


def stac_tiles(provider: Provider, survey: Survey, bbox: Sequence[float], session: Any, *,
               limit: int | None = None, sleep: Callable[[float], None] | None = None,
               check: Callable[[], None] | None = None) -> list[Tile]:
    """The tiles a STAC search of ``bbox`` (EPSG:4326) finds, through every ``next`` page (``limit``: stop at).

    ``check``, the run's cancel check, goes to each page's `request`.
    """
    index = survey.index
    body: dict[str, Any] = {"bbox": [float(v) for v in bbox], "limit": int(limit or index.get("page_limit") or 100),
                            "collections": [str(index["collection"])]}
    url, method = str(index["url"]), "POST"
    found: dict[str, Tile] = {}
    for _page in range(STAC_PAGES):
        def call(url: str = url, method: str = method, body: dict[str, Any] = body) -> Any:
            if method == "POST":
                return session.post(url, json=body, timeout=TIMEOUT_S)
            return session.get(url, timeout=TIMEOUT_S)

        response = request(provider, call, f"{provider.id} STAC search", sleep=sleep, check=check)
        try:
            page = response.json()
        except ValueError as exc:
            raise DataError(f"{provider.id} STAC search: the answer is not JSON") from exc
        finally:
            response.close()
        for item in page.get("features") or []:
            tile = stac_tile(provider, survey, item)
            if tile is not None:
                found[tile.name] = tile
        following = next((link for link in page.get("links") or []
                          if link.get("rel") == "next" and link.get("href")), None)
        if following is None or (limit is not None and len(found) >= limit):
            break
        url, method = str(following["href"]), str(following.get("method") or "GET").upper()
        if method == "POST" and isinstance(following.get("body"), Mapping):
            body = {**body, **following["body"]} if following.get("merge") else dict(following["body"])
    tiles = sorted(found.values(), key=lambda tile: tile.name)
    if index.get("latest_only"):
        from .dgt_client import latest_versions  # noqa: PLC0415

        kept = set(latest_versions([tile.name for tile in tiles])[0])
        tiles = [tile for tile in tiles if tile.name in kept]
    return tiles


def _tile_from(record: Mapping[str, Any]) -> Tile:
    bounds = [float(v) for v in record["bounds"]]
    return Tile(**{**record, "bounds": (bounds[0], bounds[1], bounds[2], bounds[3])})


def _contains(outer: Sequence[float], inner: Sequence[float]) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def _stac_cached(provider: Provider, survey: Survey, bbox: Sequence[float], cache: Path | None, session: Any,
                 now: float, sleep: Callable[[float], None] | None, check: Callable[[], None] | None) -> list[Tile]:
    """A STAC search of the box, or the tiles of an earlier search of a box that holds it (30 days)."""
    from ..base.files import read_json, write_json_atomic  # noqa: PLC0415

    path = None if cache is None else cache / provider.id / f"{_slug(survey.id)}.json"
    held = (read_json(path) if path is not None else None) or {}
    queries = [q for q in held.get("queries") or [] if now - float(q.get("fetched", 0.0)) < CACHE_DAYS * 86400.0]
    stored = held.get("tiles")
    records: dict[str, Any] = stored if isinstance(stored, dict) else {}
    for query in queries:
        if _contains(query["bbox"], bbox):
            return _in_box([_tile_from(records[n]) for n in query["names"] if n in records], provider, bbox)
    tiles = stac_tiles(provider, survey, bbox, _session(session), sleep=sleep, check=check)
    if path is not None:
        queries.append({"bbox": [float(v) for v in bbox], "fetched": now, "names": [t.name for t in tiles],
                        "date": dt.datetime.fromtimestamp(now, dt.UTC).isoformat(timespec="seconds")})
        names = {name for query in queries for name in query["names"]}
        records = {name: record for name, record in records.items() if name in names}
        records.update({tile.name: asdict(tile) for tile in tiles})
        write_json_atomic(path, {"provider": provider.id, "survey": survey.id, "queries": queries, "tiles": records})
    return tiles


def find_tiles(provider: Provider, survey: Survey, bbox: Sequence[float], *, cache: Path | None = None,
               session: Any = None, now: float | None = None, sleep: Callable[[float], None] | None = None,
               check: Callable[[], None] | None = None) -> list[Tile]:
    """The tiles of a survey whose footprint meets ``bbox`` (west, south, east, north in EPSG:4326).

    Folders and shipped lists are read as `list_tiles` reads them; a list
    given by URL and a STAC search make a request (through ``session``, a
    logged-in one for a provider with accounts), kept in ``cache`` (see
    `index_cache`) for 30 days. ``check`` is the run's cancel check, asked
    before each request and during the waits between retries. ConfigError
    for an index kind without a reader.
    """
    stamp = time.time() if now is None else now
    if readable_offline(survey):
        return _in_box(list_tiles(provider, survey) or [], provider, bbox)
    if survey.kind == "file":
        lines = _remote_list(provider, survey, cache, session, stamp, sleep, check)
        return _in_box(_file_tiles(provider, survey, lines), provider, bbox)
    if survey.kind == "stac":
        return _stac_cached(provider, survey, bbox, cache, session, stamp, sleep, check)
    raise ConfigError(f"{provider.id}: survey {survey.id} has a {survey.kind} index, which this version does not read; "
                      "it gets a reader with the first verified entry that needs one")


def cache_file(cache: Path, provider: Provider, survey: Survey) -> Path:
    """The cache file of a survey's index read by a request (``.txt`` for a list, ``.json`` for a search)."""
    return cache / provider.id / f"{_slug(survey.id)}.{'json' if survey.kind == 'stac' else 'txt'}"


__all__ = [
    "CACHE_DAYS",
    "FOLDER_LAYER",
    "GRID_SNAP_M",
    "SLIVER_M2",
    "Tile",
    "cache_file",
    "find_tiles",
    "index_cache",
    "list_tiles",
    "readable_offline",
    "remote",
    "request",
    "stac_tile",
    "stac_tiles",
    "tiles_within",
]
