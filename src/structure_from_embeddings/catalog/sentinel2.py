"""Sentinel-2 from the public Earth Search catalogue: scene search and the yearly summary grid.

For one year, the least cloudy scenes over a box are read (at most 16 dates
per tile, evenly spaced in time), cloud-masked with the scene classification,
merged to one value per date and pixel, and summarised per pixel as the
median, 10th and 90th percentile of ten bands and three indices, on a target
10 m grid.
Column names ``s2_<band>_<stat>``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

import numpy as np

from ..base.constants import PT_TM06
from ..base.errors import DataError
from ..base.optional import require

STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
S2_COLLECTION = "sentinel-2-l2a"
S2_BANDS = (
    "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22",
)
S2_INDICES = {"ndvi": ("nir", "red"), "ndmi": ("nir08", "swir16"), "nbr": ("nir08", "swir22")}
S2_STATS = {"p10": 10.0, "med": 50.0, "p90": 90.0}
# scene classification: vegetation, bare soil, water, unclassified
S2_CLEAR_CLASSES = (4, 5, 6, 7)
S2_MAX_CLOUD = 30.0
DEFAULT_SCALE = 1e-4  # the scale of the L2A reflectance integers, when the item gives none
S2_MAX_SCENES = 16
S2_WORKERS = 8


def sentinel2_columns() -> list[str]:
    """Names of the Sentinel-2 baseline columns, in table order."""
    return [f"s2_{name}_{stat}" for name in (*S2_BANDS, *S2_INDICES) for stat in S2_STATS]


def thin_dates(days: list[str], max_dates: int) -> list[str]:
    """``max_dates`` of the sorted ISO ``days`` (all of them when there are fewer), evenly spaced in time.

    Each of ``max_dates`` evenly spaced times between the first and the last
    date takes the nearest date (the earlier one on a tie). Where dates
    cluster, two times can be nearest to one date; each time left unserved
    then takes the unused date nearest to it, the times taken in their order
    (the earlier date on a tie), so the budget is used whenever the tile has
    more dates. Thinning by list position would follow the clusters instead
    (a clear summer keeps summer).
    """
    if len(days) <= max_dates:
        return list(days)
    ordinals = np.array([date.fromisoformat(day).toordinal() for day in days], dtype=float)
    targets = np.linspace(ordinals[0], ordinals[-1], max_dates)
    picks: set[int] = set()
    unserved = []
    for target in targets:
        nearest = int(np.argmin(np.abs(ordinals - target)))
        if nearest in picks:
            unserved.append(target)
        picks.add(nearest)
    for target in unserved:
        distance = np.abs(ordinals - target)
        distance[sorted(picks)] = np.inf
        picks.add(int(np.argmin(distance)))
    return [days[i] for i in sorted(picks)]


def select_scenes(items: list[dict[str, Any]], max_scenes: int = S2_MAX_SCENES) -> list[dict[str, Any]]:
    """Pick scenes spread over the year, per Sentinel-2 tile.

    Two satellites can image one tile on the same day; the least cloudy scene
    of each date and tile is kept. Each tile then keeps at most ``max_scenes``
    dates of its own, thinned evenly in time (``thin_dates``), so a tile that
    touches the edge of the box does not use up the dates of the tile that
    covers it, and no season is dropped. A datatake imaged in two overlapping
    tiles is merged per pixel by ``merge_by_date``.
    """
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        properties = item["properties"]
        tile = str(properties.get("grid:code") or item["id"].split("_")[1])
        key = (properties["datetime"][:10], tile)
        cloud = float(properties.get("eo:cloud_cover", 100.0))
        if key not in best or cloud < float(best[key]["properties"].get("eo:cloud_cover", 100.0)):
            best[key] = item
    days_of_tile: dict[str, list[str]] = {}
    for day, tile in sorted(best):
        days_of_tile.setdefault(tile, []).append(day)
    keep = {(day, tile) for tile, days in days_of_tile.items() for day in thin_dates(days, max_scenes)}
    return [item for key, item in sorted(best.items()) if key in keep]


def merge_by_date(stack: np.ndarray, days: list[str]) -> np.ndarray:
    """One value per date and pixel: the mean of the scenes of each date.

    A datatake imaged in two overlapping tiles comes as two scenes of one
    date; stacked as they are, the pixels where the tiles overlap would count
    it twice in the percentiles. ``stack`` is ``(scenes, bands, H, W)`` with
    NaN where masked and ``days`` the date of each scene (ISO, the first ten
    characters are read). Returns ``(dates, bands, H, W)`` in date order.
    """
    days = [str(day)[:10] for day in days]
    if len(days) != stack.shape[0]:
        raise ValueError(f"{len(days)} dates for a stack of {stack.shape[0]} scenes")
    order = sorted(set(days))
    out = np.empty((len(order), *stack.shape[1:]), dtype=stack.dtype)
    with warnings.catch_warnings():
        # a pixel masked in every scene of a date stays NaN
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i, day in enumerate(order):
            index = [j for j, other in enumerate(days) if other == day]
            out[i] = stack[index[0]] if len(index) == 1 else np.nanmean(stack[index], axis=0)
    return out


def search_sentinel2(bbox: tuple[float, float, float, float], year: int) -> list[dict[str, Any]]:
    """Scenes of one calendar year over a WGS84 box, below the cloud limit.

    The catalogue answers in pages of at most ``limit`` items; every page is
    read by following the ``next`` link (a POST with its body, merged into the
    search when the link says so, or a GET), so the scenes do not depend on
    the order in which the server returns them.
    """
    requests = require("requests", extra="dgt", feature="the Sentinel-2 scene search")

    body: dict[str, Any] = {
        "collections": [S2_COLLECTION],
        "bbox": list(bbox),
        "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": S2_MAX_CLOUD}},
        "limit": 200,
    }
    features: list[dict[str, Any]] = []
    response = requests.post(STAC_SEARCH, json=body, timeout=120)
    while True:
        response.raise_for_status()
        page = response.json()
        found = list(page.get("features", []))
        features.extend(found)
        link = next((ln for ln in page.get("links", []) if ln.get("rel") == "next"), None)
        if link is None or not found:
            return features
        if str(link.get("method", "GET")).upper() == "POST":
            body = {**body, **link.get("body", {})} if link.get("merge") else link.get("body", body)
            response = requests.post(link.get("href", STAC_SEARCH), json=body, timeout=120)
        else:
            response = requests.get(link["href"], timeout=120)


def reflectance(digital: np.ndarray, band_meta: dict[str, Any], offset_applied: bool) -> np.ndarray:
    """Surface reflectance from the stored integers.

    Since processing baseline 04.00 the stored value carries an offset of
    1000. Earth Search removes it from the pixels of the scenes it has
    reprocessed and says so in ``earthsearch:boa_offset_applied``, while the
    band metadata still lists the offset. Applying it again would shift every
    reflectance by -0.1, so the offset is used only when it was not removed.
    A dark pixel can still fall below zero; reflectance is floored at one
    quantum (the scale) before any ratio, where values near zero gave indices
    of -11.6 to +11.9 (review G10, #88). Without a scale in the metadata the
    scale of the L2A products, 1e-4, is taken (``DEFAULT_SCALE``).
    """
    scale = float(band_meta.get("scale", DEFAULT_SCALE))
    offset = 0.0 if offset_applied else float(band_meta.get("offset", 0.0))
    return np.maximum(digital * scale + offset, scale)


def summarise_stack(stack: np.ndarray, out_of_range: dict[str, int] | None = None) -> np.ndarray:
    """Per-pixel 10th, 50th and 90th percentile over time.

    ``stack`` is ``(scenes, bands, H, W)`` reflectance with NaN where masked.
    Indices are computed per scene before summarising; an index outside -1
    to 1 (possible only with a reflectance below zero) is missing, and counted
    by index in ``out_of_range`` when given. Returns ``(n_features, H, W)`` in
    the order of ``sentinel2_columns``.
    """
    names = list(S2_BANDS)
    layers = [stack[:, i] for i in range(len(names))]
    with np.errstate(invalid="ignore", divide="ignore"):
        for index, (a, b) in S2_INDICES.items():
            x, y = stack[:, names.index(a)], stack[:, names.index(b)]
            ratio = (x - y) / (x + y)
            outside = np.isfinite(ratio) & (np.abs(ratio) > 1.0)
            if out_of_range is not None and outside.any():
                out_of_range[index] = out_of_range.get(index, 0) + int(outside.sum())
            layers.append(np.where(outside, np.nan, ratio))
    out: list[np.ndarray] = []
    with warnings.catch_warnings():
        # a pixel masked in every scene is a legitimate gap, reported as NaN
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for layer in layers:
            layer = np.where(np.isfinite(layer), layer, np.nan)
            out.extend(np.nanpercentile(layer, q, axis=0) for q in S2_STATS.values())
    return np.stack(out).astype(np.float32)


def sentinel2_grid(
    bbox: tuple[float, float, float, float],
    year: int,
    transform: Any,
    height: int,
    width: int,
    *,
    crs: str = PT_TM06,
    log: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Sentinel-2 yearly summary on the target 10 m grid, ``(n_features, H, W)``."""
    import rasterio  # noqa: PLC0415
    from rasterio.vrt import WarpedVRT  # noqa: PLC0415
    from rasterio.warp import Resampling  # noqa: PLC0415

    scenes = select_scenes(search_sentinel2(bbox, year))
    if not scenes:
        raise DataError(f"no Sentinel-2 scene below {S2_MAX_CLOUD:g}% cloud for {year}")

    env = {"AWS_NO_SIGN_REQUEST": "YES", "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}

    def read(asset: dict[str, Any]) -> np.ndarray:
        # each call opens its own dataset: GDAL handles are not shared between threads
        with (
            rasterio.Env(**env),
            rasterio.open(asset["href"]) as src,
            WarpedVRT(
                src, crs=crs, transform=transform, height=height, width=width,
                resampling=Resampling.nearest,
            ) as vrt,
        ):
            return np.asarray(vrt.read(1))

    def read_scene(scene: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
        assets = scene["assets"]
        offset_applied = bool(scene["properties"].get("earthsearch:boa_offset_applied", False))
        clear = np.isin(read(assets["scl"]), S2_CLEAR_CLASSES)
        out = np.full((len(S2_BANDS), height, width), np.nan, dtype=np.float32)
        unscaled = []
        for j, band in enumerate(S2_BANDS):
            asset = assets[band]
            meta = (asset.get("raster:bands") or [{}])[0]
            if "scale" not in meta:
                unscaled.append(band)
            digital = read(asset).astype(np.float32)
            value = reflectance(digital, meta, offset_applied)
            out[j] = np.where(clear & (digital > 0), value, np.nan)
        return out, unscaled

    stack = np.full((len(scenes), len(S2_BANDS), height, width), np.nan, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=S2_WORKERS) as pool:
        for i, (values, unscaled) in enumerate(pool.map(read_scene, scenes)):
            stack[i] = values
            if log:
                log(f"sentinel-2 scene {i + 1}/{len(scenes)} {scene_provenance(scenes[i])}"
                    + (f"; no scale for {', '.join(unscaled)}: {DEFAULT_SCALE:g} taken" if unscaled else ""))
    out_of_range: dict[str, int] = {}
    summary = summarise_stack(merge_by_date(stack, [scene["properties"]["datetime"] for scene in scenes]),
                              out_of_range)
    if log and out_of_range:
        log("sentinel-2: index values outside -1 to 1 left out: "
            + ", ".join(f"{index} {count}" for index, count in sorted(out_of_range.items())))
    return summary


def scene_provenance(scene: dict[str, Any]) -> str:
    """The id of a scene with its processing baseline and whether the catalogue already removed the offset."""
    properties = scene.get("properties", {})
    baseline = properties.get("s2:processing_baseline", "unknown")
    applied = bool(properties.get("earthsearch:boa_offset_applied", False))
    return f"{scene['id']} (processing baseline {baseline}, offset applied by the catalogue: {'yes' if applied else 'no'})"


__all__ = [
    "S2_BANDS",
    "S2_INDICES",
    "S2_STATS",
    "STAC_SEARCH",
    "merge_by_date",
    "reflectance",
    "scene_provenance",
    "search_sentinel2",
    "select_scenes",
    "sentinel2_columns",
    "sentinel2_grid",
    "summarise_stack",
    "thin_dates",
]
