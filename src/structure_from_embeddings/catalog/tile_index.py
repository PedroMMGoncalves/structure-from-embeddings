"""Point-cloud tiles published as a plain list of direct download links.

Some regional portals publish their LiDAR as a text file with one URL per
tile, with the tile's corner coordinates in the file name. Castilla y León
does this for the second Spanish national coverage (2017-2021, CC BY):

    .../PNOA-2019-CYL-SW-200-4622-ORT-CLR-RGBI.laz

Here ``200-4622`` is the upper-left corner in kilometres of a 2 x 2 km tile in
ETRS89 / UTM. The files are served without any login or challenge, so they
can be fetched by script.

This module selects the tiles that cover a box and downloads them. It does
not handle portals that put a login or a CAPTCHA in front of their files.
It serves the research builds (``source: index`` landscapes of
``data.build`` and the pool draws of ``data.sampling``), whose namings it
knows; the provider registry reads a tile list by the naming of its entry
(``catalog.naming``) instead.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

from ..base.errors import DataError
from ..base.optional import require
from .http import USER_AGENT, download_to, head_ok

# upper-left corner in km, e.g. "_354-4614_" or "-354-4614-"
# the separator between the two may be "-" or "_" (Navarra 2017: "las_cam_536_4713_2017")
CORNER_PATTERN = re.compile(r"[-_](\d{3})[-_](\d{4})[-_]")
YEAR_PATTERN = re.compile(r"PNOA[-_](\d{4})[-_]")
# other portals put the year anywhere in the name, e.g. "las_cam_536-4713_2024_NAV.laz"
ANY_YEAR_PATTERN = re.compile(r"[-_]((?:19|20)\d{2})(?=[-_.])")
TILE_KM = 2.0


# ICGC (Catalunya) names 1 km tiles by the lower-left corner in km with the
# thousands of the northing dropped: "full1km259514" is x 259 km, y 4514 km.
ICGC_PATTERN = re.compile(r"full1km(\d{3})(\d{3})")
ICGC_NORTHING_KM = 4000.0
# geoEuskadi (Pais Vasco) names 500 m tiles by the lower-left corner in
# hectometres: "4850-47995.laz" is x 485.0 km, y 4799.5 km.
HECTOMETRE_PATTERN = re.compile(r"^(\d{4})-(\d{5})\.la[sz]$", re.IGNORECASE)


def tile_bounds(url: str, tile_km: float = TILE_KM) -> tuple[float, float, float, float] | None:
    """Left, bottom, right, top of a tile in metres, from its file name."""
    name = url.rsplit("/", 1)[-1]
    size = tile_km * 1000.0
    hecto = HECTOMETRE_PATTERN.match(name)
    if hecto is not None:
        left, bottom = float(hecto.group(1)) * 100.0, float(hecto.group(2)) * 100.0
        return left, bottom, left + size, bottom + size
    icgc = ICGC_PATTERN.search(name)
    if icgc is not None:
        left = float(icgc.group(1)) * 1000.0
        bottom = (ICGC_NORTHING_KM + float(icgc.group(2))) * 1000.0
        return left, bottom, left + size, bottom + size
    match = CORNER_PATTERN.search(name)
    if match is None:
        return None
    left, top = float(match.group(1)) * 1000.0, float(match.group(2)) * 1000.0
    return left, top - size, left + size, top


def tile_year(url: str) -> int | None:
    """Flight year encoded in a PNOA file name, if any."""
    name = url.rsplit("/", 1)[-1]
    match = YEAR_PATTERN.search(name) or ANY_YEAR_PATTERN.search(name)
    if match is None:  # some portals put the year in the folder, e.g. ".../LIDAR_2017_ETRS89/..."
        match = ANY_YEAR_PATTERN.search(url.rsplit("/", 1)[0])
    return int(match.group(1)) if match else None


def select_tiles(
    urls: Iterable[str], bounds: tuple[float, float, float, float], tile_km: float = TILE_KM
) -> list[str]:
    """URLs of the tiles that overlap ``bounds`` (left, bottom, right, top in metres).

    Lines without a recognisable corner are skipped. A missing ``.laz``
    extension is added, and duplicates are removed.
    """
    left, bottom, right, top = bounds
    chosen: dict[str, str] = {}
    for line in urls:
        url = line.strip()
        if not url:
            continue
        box = tile_bounds(url, tile_km)
        if box is None:
            continue
        if box[0] < right and box[2] > left and box[1] < top and box[3] > bottom:
            if not url.lower().endswith((".laz", ".las")):
                url += ".laz"
            chosen[url.rsplit("/", 1)[-1]] = url
    return [chosen[name] for name in sorted(chosen)]


def read_index(source: str) -> list[str]:
    """Lines of an index given as a URL or a local file path."""
    if source.startswith(("http://", "https://")):
        requests = require("requests", extra="dgt", feature="a tile index read from a URL")

        response = requests.get(source, timeout=300, headers={"User-Agent": USER_AGENT})
        response.raise_for_status()
        text: str = response.text
        return text.splitlines()
    path = Path(source)
    if not path.is_file():
        raise DataError(f"tile index not found: {source}")
    return path.read_text(encoding="utf-8").splitlines()


def download_tiles(
    urls: Iterable[str], folder: Path, *, log: Callable[[str], None] | None = None
) -> list[Path]:
    """Download tiles that are not in ``folder`` yet and return all their paths.

    A tile the server refuses (for example a quadrant that is listed but not
    yet public) raises with the HTTP status, so a partly covered box is never
    silently built. Tiles on an anonymous FTP server are fetched with urllib.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    urls = list(urls)
    for number, url in enumerate(urls, 1):
        destination = folder / url.rsplit("/", 1)[-1]
        if not destination.is_file():
            try:
                download_to(url, destination, timeout=300)
            except OSError as exc:  # requests' errors are OSErrors too
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None:
                    raise DataError(
                        f"tile {destination.name} is listed but not served (HTTP {status})"
                    ) from exc
                if url.lower().startswith("ftp://"):
                    raise DataError(f"tile {destination.name} could not be fetched: {exc}") from exc
                raise
        paths.append(destination)
        if log:
            log(f"tile {number}/{len(urls)} {destination.name}")
    return paths


def served_folders(urls: list[str]) -> set[str]:
    """Folders of a tile list whose first file answers a HEAD request (some are refused)."""
    first: dict[str, str] = {}
    for url in urls:
        first.setdefault(url.rsplit("/", 2)[-2], url)
    served = set()
    for folder, url in first.items():
        if not url.lower().endswith((".laz", ".las")):
            url += ".laz"
        if head_ok(url):
            served.add(folder)
    return served


__all__ = ["download_tiles", "read_index", "select_tiles", "served_folders", "tile_bounds", "tile_year"]
