"""Random, stratified landscapes for the scaling test.

Portugal uses the national land-cover map (COS) and the DGT survey; other
regions use ESA WorldCover, mapped to the same classes, and a direct-link
tile index (Castilla y León).

The 25 hand-picked Portuguese landscapes answer whether the embeddings work;
the scaling test asks how the error falls as training landscapes are added.
For that the extra landscapes must not be picked by hand. They are drawn at
random over mainland Portugal under fixed rules, written to a registry and
never moved afterwards:

- a box the size of the existing ones (0.05 by 0.045 degrees, about 4 by 5 km);
- at least ``min_land`` of the box covered by the land-cover map (COS 2025),
  which keeps boxes inside the country and off the sea;
- at least ``min_wildland`` of the box in forest, shrubland, agroforestry or
  sparse vegetation (COS level 1 classes 4 to 7), the land a fuel map is for;
- every DGT terrain and surface tile of the box present, from one flight year;
- at least ``panel_gap_km`` from every existing landscape, so the test panel
  shares no ground with the training pool, and ``gap_km`` between new boxes.

Boxes are spread evenly over nine strata: north, centre and south (split at
40.5 and 39.0 degrees north) crossed with the dominant wild cover (forest,
shrubland and sparse vegetation, or agroforestry). A stratum with too few
candidates leaves its places to the others.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import ConfigError, DataError
from ..base.files import write_text_atomic
from ..base.settings import load_paths
from ..catalog.dgt import TERRAIN_COLLECTIONS
from ..lidar.headers import gps_year
from .landscapes import load_registry
from .regions import INDEX_REGIONS

BOX_DEG = (0.05, 0.045)
PORTUGAL = (-9.50, 37.00, -6.20, 42.15)
REGIONS = (("north", 40.5), ("centre", 39.0), ("south", -90.0))
COVERS = {"forest": ("5",), "shrub": ("6", "7"), "agroforestry": ("4",)}
WILD_CLASSES = ("4", "5", "6", "7")
DGT_ITEM_YEAR = re.compile(r"-(\d{2})-(\d{4})$")

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Candidate:
    """A box that passed the land-cover rules."""

    bbox: BBox
    region: str
    cover: str
    shares: Mapping[str, float] = field(default_factory=dict)

    @property
    def stratum(self) -> str:
        return f"{self.region}-{self.cover}"


def region_of(lat: float) -> str:
    """North, centre or south from the latitude of the box centre."""
    for name, lower in REGIONS:
        if lat >= lower:
            return name
    return REGIONS[-1][0]


def separation_km(a: BBox, b: BBox) -> float:
    """Shortest distance between two WGS84 boxes, 0 when they touch or overlap."""
    mid = math.radians((a[1] + a[3] + b[1] + b[3]) / 4.0)
    dx = max(0.0, b[0] - a[2], a[0] - b[2]) * 111.32 * math.cos(mid)
    dy = max(0.0, b[1] - a[3], a[1] - b[3]) * 110.57
    return math.hypot(dx, dy)


def far_enough(box: BBox, others: Iterable[BBox], gap_km: float) -> bool:
    return all(separation_km(box, other) >= gap_km for other in others)


def cover_shares(codes: Sequence[str], areas: Sequence[float], box_area: float) -> dict[str, float]:
    """Share of the box in each COS level-1 class (first digit of the code) and on land."""
    shares: dict[str, float] = {}
    for code, area in zip(codes, areas, strict=True):
        key = str(code).split(".")[0]
        shares[key] = shares.get(key, 0.0) + float(area) / box_area
    shares["land"] = sum(v for k, v in shares.items() if k != "land")
    return shares


def classify(
    bbox: BBox, shares: Mapping[str, float], *, min_land: float, min_wildland: float
) -> Candidate | None:
    """The candidate for a box, or None when it fails the land-cover rules."""
    if shares.get("land", 0.0) < min_land:
        return None
    if sum(shares.get(c, 0.0) for c in WILD_CLASSES) < min_wildland:
        return None
    cover = max(COVERS, key=lambda name: sum(shares.get(c, 0.0) for c in COVERS[name]))
    return Candidate(bbox, region_of((bbox[1] + bbox[3]) / 2.0), cover, dict(shares))


def item_flight_year(item_ids: Sequence[str]) -> tuple[int | None, float]:
    """Most common flight year in DGT tile ids (``...-MM-YYYY``) and its share."""
    years = [int(m.group(2)) for i in item_ids if (m := DGT_ITEM_YEAR.search(str(i)))]
    if not years:
        return None, 0.0
    year, count = Counter(years).most_common(1)[0]
    return year, count / len(item_ids)


def cos_reader(cos_path: str | Path) -> Callable[[BBox], dict[str, float]]:
    """A function giving the COS level-1 shares of a WGS84 box."""
    import pyogrio  # noqa: PLC0415
    from pyproj import Transformer  # noqa: PLC0415
    from shapely.geometry import box as shapely_box  # noqa: PLC0415

    from .landcover import COS_CODE_FIELD, COS_LAYER  # noqa: PLC0415

    cos_path = Path(cos_path)
    if not cos_path.is_file():
        raise DataError(f"land-cover file not found: {cos_path}")
    to_grid = Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True)

    def read(bbox: BBox) -> dict[str, float]:
        xs, ys = to_grid.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
        window = shapely_box(min(xs), min(ys), max(xs), max(ys))
        polygons = pyogrio.read_dataframe(
            cos_path, layer=COS_LAYER, bbox=window.bounds, columns=[COS_CODE_FIELD]
        )
        if polygons.empty:
            return {"land": 0.0}
        clipped = polygons.geometry.intersection(window)
        return cover_shares(list(polygons[COS_CODE_FIELD]), list(clipped.area), window.area)

    return read


def dgt_checker(
    search: Callable[[BBox, Sequence[str]], list[dict[str, Any]]],
    *,
    min_tiles: int = 20,
    min_same_year: float = 0.9,
) -> Callable[[BBox], int | None]:
    """A function giving the flight year of a box, or None when its DGT cover is incomplete."""

    def check(bbox: BBox) -> int | None:
        years = []
        for collection in TERRAIN_COLLECTIONS:
            ids = [str(item.get("id", "")) for item in search(bbox, [collection])]
            if len(ids) < min_tiles:
                return None
            year, share = item_flight_year(ids)
            if year is None or share < min_same_year:
                return None
            years.append(year)
        if years[0] != years[1] or years[0] not in EMBEDDING_YEARS:
            return None
        return years[0]

    return check


# ESA WorldCover classes as the COS level-1 class with the same role, so the
# rules above apply unchanged outside Portugal: tree cover as forest, shrubland
# as shrubland, bare or sparse vegetation as sparse; grassland as pasture,
# cropland as agriculture and built-up as artificial (none of them wild).
WORLDCOVER_AS_COS = {10: "5", 20: "6", 60: "7", 30: "3", 40: "2", 50: "1", 90: "8", 80: "9"}
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)


def worldcover_tile(lon: float, lat: float) -> str:
    """Name of the 3 x 3 degree WorldCover tile holding a point, e.g. ``N39W006``."""
    south, west = math.floor(lat / 3) * 3, math.floor(lon / 3) * 3
    return f"{'N' if south >= 0 else 'S'}{abs(south):02d}{'E' if west >= 0 else 'W'}{abs(west):03d}"


def worldcover_shares(values: np.ndarray) -> dict[str, float]:
    """COS-like level-1 shares from WorldCover pixel values (0 = no data)."""
    values = np.asarray(values).ravel()
    if values.size == 0:
        return {"land": 0.0}
    shares: dict[str, float] = {}
    for value, key in WORLDCOVER_AS_COS.items():
        share = float(np.mean(values == value))
        if share:
            shares[key] = shares.get(key, 0.0) + share
    shares["land"] = float(np.mean(values != 0))
    return shares


def worldcover_reader(url_template: str = WORLDCOVER_URL) -> Callable[[BBox], dict[str, float]]:
    """A function giving COS-like shares of a WGS84 box from ESA WorldCover 2021 (10 m)."""
    import rasterio  # noqa: PLC0415
    from rasterio.windows import from_bounds  # noqa: PLC0415

    def read(bbox: BBox) -> dict[str, float]:
        tiles = {worldcover_tile(x, y) for x in (bbox[0], bbox[2]) for y in (bbox[1], bbox[3])}
        if len(tiles) > 1:
            return {"land": 0.0}  # a box across two tiles is rare; skip it rather than mosaic
        url = "/vsicurl/" + url_template.format(tile=tiles.pop())
        with rasterio.open(url) as src:
            window = from_bounds(*bbox, transform=src.transform)
            return worldcover_shares(src.read(1, window=window, boundless=True, fill_value=0))

    return read


def index_checker(
    urls: Sequence[str],
    crs: str,
    *,
    served: Callable[[str], bool] | None = None,
    min_same_year: float = 0.9,
    tile_km: float = 2.0,
    year_from: Callable[[list[str]], int | None] | None = None,
) -> Callable[[BBox], int | None]:
    """Flight year of a box from a direct-link tile index, or None when tiles are missing.

    Every tile that the box touches must be listed and, when ``served`` is
    given, its server must answer; most tiles must share the year in their
    names. Where the names carry no flight year, ``year_from`` gives it from
    the box's tile URLs instead (see ``point_cloud_year``).
    """
    from pyproj import Transformer  # noqa: PLC0415

    from ..catalog.tile_index import select_tiles, tile_year  # noqa: PLC0415

    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    size = tile_km * 1000.0

    def check(bbox: BBox) -> int | None:
        xs, ys = to_grid.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
        bounds = (min(xs), min(ys), max(xs), max(ys))
        expected = (math.ceil(bounds[2] / size) - math.floor(bounds[0] / size)) * (
            math.ceil(bounds[3] / size) - math.floor(bounds[1] / size)
        )
        tiles = select_tiles(urls, bounds, tile_km)
        if len(tiles) < expected or (served is not None and not all(served(t) for t in tiles)):
            return None
        if year_from is not None:
            year = year_from(tiles)
            return year if year in EMBEDDING_YEARS else None
        years = [y for t in tiles if (y := tile_year(t)) is not None]
        if not years:
            return None
        year, count = Counter(years).most_common(1)[0]
        if count / len(tiles) < min_same_year or year not in EMBEDDING_YEARS:
            return None
        return year

    return check


def point_cloud_year(
    folder: str | Path, *, sample_points: int = 200_000
) -> Callable[[list[str]], int | None]:
    """A ``year_from`` that downloads the centre tile of a box and reads its flight year.

    The year is that of the median GPS time of the first points, which needs
    adjusted standard GPS time (the LAS 1.4 norm, flagged in the header);
    a tile with week-seconds time gives None. The tile is deleted afterwards.
    """
    import laspy  # noqa: PLC0415

    from ..catalog.tile_index import download_tiles  # noqa: PLC0415

    folder = Path(folder)

    def year(tiles: list[str]) -> int | None:
        centre = tiles[len(tiles) // 2]
        (path,) = download_tiles([centre], folder)
        try:
            with laspy.open(path) as reader:
                if not reader.header.global_encoding.gps_time_type:
                    return None  # GPS week seconds: no date
                points = next(reader.chunk_iterator(sample_points))
                return gps_year(np.asarray(points.gps_time))
        finally:
            path.unlink(missing_ok=True)

    return year


@dataclass(frozen=True)
class Drawn:
    """A landscape drawn for the pool."""

    name: str
    bbox: BBox
    year: int
    stratum: str
    shares: Mapping[str, float]


def sample_landscapes(
    n: int,
    *,
    shares_of: Callable[[BBox], Mapping[str, float]],
    year_of: Callable[[BBox], int | None],
    existing: Sequence[BBox] = (),
    seed: int = 2027,
    min_land: float = 0.95,
    min_wildland: float = 0.5,
    panel_gap_km: float = 5.0,
    gap_km: float = 1.0,
    max_candidates: int | None = None,
    area: BBox = PORTUGAL,
    prefix: str = "s",
    box_deg: tuple[float, float] = BOX_DEG,
    log: Callable[[str], None] | None = None,
) -> list[Drawn]:
    """Draw ``n`` boxes under the module's rules, spread evenly over the strata.

    Candidates are drawn uniformly in ``area`` until every stratum has its
    share or ``max_candidates`` (40 per box by default) have been tried; the
    places of strata that ran short go to the best-filled others, in the order
    the candidates were drawn. The result is the same for the same seed and
    inputs.
    """
    if n < 1:
        raise DataError("n must be positive")
    strata = [f"{r}-{c}" for r, _ in REGIONS for c in COVERS]
    quota = math.ceil(n / len(strata))
    rng = np.random.default_rng(seed)
    limit = max_candidates or 40 * n
    chosen: dict[str, list[Drawn]] = {s: [] for s in strata}
    spare: list[Drawn] = []
    taken: list[BBox] = []
    tried = 0
    width, height = box_deg

    def total() -> int:
        return sum(len(v) for v in chosen.values())

    while tried < limit and total() < n:
        tried += 1
        lon = float(rng.uniform(area[0], area[2] - width))
        lat = float(rng.uniform(area[1], area[3] - height))
        bbox = (round(lon, 3), round(lat, 3), round(lon + width, 3), round(lat + height, 3))
        if not far_enough(bbox, existing, panel_gap_km) or not far_enough(bbox, taken, gap_km):
            continue
        candidate = classify(bbox, shares_of(bbox), min_land=min_land, min_wildland=min_wildland)
        if candidate is None:
            continue
        full = len(chosen[candidate.stratum]) >= quota
        if full and len(spare) >= n:
            continue
        year = year_of(bbox)
        if year is None:
            continue
        drawn = Drawn("", bbox, year, candidate.stratum, candidate.shares)
        taken.append(bbox)
        (spare if full else chosen[candidate.stratum]).append(drawn)
        if log:
            log(f"candidate {tried}: {candidate.stratum} {year} kept ({total()} of {n})")
    result = [d for s in strata for d in chosen[s]]
    result += spare[: max(0, n - len(result))]
    if len(result) < n and log:
        log(f"only {len(result)} boxes found in {tried} candidates")
    result.sort(key=lambda d: (-d.bbox[1], d.bbox[0]))
    return [
        Drawn(f"{prefix}{i:03d}", d.bbox, d.year, d.stratum, d.shares)
        for i, d in enumerate(result, start=1)
    ]


def registry_text(
    drawn: Sequence[Drawn],
    *,
    seed: int,
    rules: str,
    defaults: Mapping[str, Any] | None = None,
    label: str = "Pool",
) -> str:
    """The YAML registry of the drawn landscapes, with the rules in its header.

    ``defaults`` adds keys shared by every entry, such as the source, tile
    index and CRS of landscapes outside the Portuguese survey.
    """
    lines = [
        "# Scaling pool: landscapes drawn at random, never moved, never tested.",
        f"# Drawn by `sfe data sample` with seed {seed}; {rules}.",
        "# See structure_from_embeddings/data/sampling.py for the rules. The boxes were fixed before",
        "# any score was computed on them.",
        "defaults: &pool",
        "  pool: true",
    ]
    for key, value in (defaults or {}).items():
        text = f'"{value}"' if isinstance(value, str) else str(value).lower() if isinstance(value, bool) else str(value)
        lines.append(f"  {key}: {text}")
    lines += ["", "landscapes:"]
    for d in drawn:
        wild = sum(d.shares.get(c, 0.0) for c in WILD_CLASSES)
        bbox = ", ".join(f"{v:.3f}" for v in d.bbox)
        lines.append(
            f"  {d.name}: {{<<: *pool, label: {label} {d.name[1:]} ({d.stratum}), "
            f"year: {d.year}, bbox: [{bbox}]}}  # wild cover {wild:.0%}"
        )
    return "\n".join(lines) + "\n"


def draw_pool(
    n: int,
    output: Path,
    registry: Sequence[str | Path],
    data_root: Path,
    *,
    seed: int,
    min_wildland: float,
    panel_gap_km: float,
    region: str,
    laz_index: str | None,
    box_size: float,
    max_candidates: int | None,
    prefix: str | None,
    force: bool,
    log: Callable[[str], None],
) -> list[Drawn]:
    """Draw ``n`` pool landscapes in ``region`` and write their registry to ``output``.

    The boxes avoid every landscape of ``registry``. Portugal is screened with
    COS and the DGT survey (``data_root/raw/cos``, DGT credentials); the other
    regions with ESA WorldCover and their tile list (``INDEX_REGIONS``). An
    existing ``output`` is a ConfigError unless ``force``: the drawn boxes are
    fixed once scored.
    """
    if output.exists() and not force:
        raise ConfigError(f"{output} exists; the drawn boxes are fixed (use --force to redraw)")
    existing = [ls.bbox for ls in load_registry(registry).values()]
    if region == "portugal":
        from ..catalog.dgt_client import DgtCddClient  # noqa: PLC0415
        from .landcover import default_cos_path  # noqa: PLC0415

        client = DgtCddClient()
        client.authenticate()
        shares_of = cos_reader(default_cos_path(data_root))
        year_of = dgt_checker(lambda bbox, collections: client.search(bbox, collections))
        options: dict[str, object] = {"prefix": "s"}
        defaults: dict[str, object] = {}
        label, source = "Pool", "COS 2025 and the DGT survey"
    elif region in INDEX_REGIONS:
        from ..catalog.tile_index import read_index, served_folders  # noqa: PLC0415

        spec = INDEX_REGIONS[region]
        if spec.get("local_dir"):
            # tiles on disk: their file names carry the corner and the year
            index = str(spec["local_dir"])
            urls = sorted(str(f) for f in Path(index).iterdir() if f.suffix.lower() in (".laz", ".las"))
        else:
            index = laz_index or str(spec["index"])
            urls = [u.strip() for u in read_index(index) if u.strip()]
        served = None
        if spec["check_served"]:
            folders = served_folders(urls)
            log(f"tile folders served: {', '.join(sorted(folders))}")
            served = lambda url: url.rsplit("/", 2)[-2] in folders  # noqa: E731
        shares_of = worldcover_reader()
        year_from = None
        if spec.get("year_from_points"):
            temp = load_paths().temp or Path(data_root) / "_tmp"
            year_from = point_cloud_year(Path(temp) / "year_check")
        year_of = index_checker(
            urls, str(spec["crs"]), served=served, tile_km=float(spec["tile_km"]),  # type: ignore[arg-type]
            year_from=year_from,
        )
        options = {"prefix": spec["prefix"], "area": spec["area"]}
        if spec.get("local_dir"):
            defaults = {"source": "local", "laz_dir": index, "crs": spec["crs"]}
        else:
            defaults = {"source": "index", "laz_index": index, "crs": spec["crs"],
                        "min_returns": spec["min_returns"]}
        if float(spec["tile_km"]) != 2.0:  # type: ignore[arg-type]
            defaults["tile_km"] = spec["tile_km"]
        label, source = str(spec["label"]), f"ESA WorldCover 2021 and {spec['source']}"
    else:
        raise ConfigError(f"region must be portugal or one of {', '.join(INDEX_REGIONS)}")
    if prefix:
        options["prefix"] = prefix
    if max_candidates:
        options["max_candidates"] = max_candidates
    if box_size != 1.0:
        options["box_deg"] = (round(0.05 * box_size, 4), round(0.045 * box_size, 4))
    drawn = sample_landscapes(
        n,
        shares_of=shares_of,
        year_of=year_of,
        existing=existing,
        seed=seed,
        min_wildland=min_wildland,
        panel_gap_km=panel_gap_km,
        log=log,
        **options,  # type: ignore[arg-type]
    )
    rules = (
        f"{source}; min wild cover {min_wildland:.0%}, {panel_gap_km:g} km from existing boxes"
        + (f", boxes {box_size:g} times the standard size" if box_size != 1.0 else "")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(output, registry_text(drawn, seed=seed, rules=rules, defaults=defaults, label=label))
    log(f"wrote {len(drawn)} landscapes to {output}")
    return drawn


__all__ = [
    "BOX_DEG",
    "Candidate",
    "Drawn",
    "classify",
    "cos_reader",
    "cover_shares",
    "dgt_checker",
    "draw_pool",
    "far_enough",
    "item_flight_year",
    "region_of",
    "registry_text",
    "index_checker",
    "sample_landscapes",
    "separation_km",
    "worldcover_reader",
    "worldcover_shares",
    "worldcover_tile",
]
