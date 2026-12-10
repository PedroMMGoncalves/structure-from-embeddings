"""DGT CDD downloader, ported from the ArcGIS Tool 01 behaviour.

Ported from ``lidar-terrain-arcgis-tools`` (Tool 01, ``DownloadDGTData``),
Copyright 2026 Pedro Gonçalves, GPL-3.0-or-later, DOI 10.5281/zenodo.20694266.
The port is distributed under the same licence as that toolbox,
GPL-3.0-or-later, as part of structure-from-embeddings. See ``NOTICE`` and
``docs/CREDITS.md``.

The client:
- authenticates against the CDD Keycloak login with credentials from the
  layered settings (environment first);
- searches the CDD STAC API by WGS84 bbox, splitting large bboxes;
- keeps the latest ``_vNN`` tile revision by default;
- downloads GeoTIFF/LAZ assets with signature checks, retries and a
  ``.part`` staging file;
- writes a small manifest and a failed-tile list.

It never writes credentials to disk or logs.
"""

from __future__ import annotations

import math
import os
import re
import time
import unicodedata
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from ..base.errors import ConfigError, DataError
from ..base.files import write_text_atomic
from ..base.optional import require
from .dgt import (
    DGT_ASSET_EXT,
    DGT_ASSET_SIGNATURES,
    DGT_AUTH_HOST,
    DGT_CDD_AUTH,
    DGT_CDD_BASE,
    DGT_CDD_CLIENT_ID,
    DGT_CDD_REDIRECT,
    DGT_CDD_SEARCH,
    DGT_DOWNLOAD_ORDER,
    DGT_DOWNLOAD_RETRIES,
    DGT_HEADERS,
    DGT_MAX_CHUNK_KM2,
    DGT_SEARCH_RETRIES,
    DGT_STAC_LIMIT,
    DGT_UNFILTERED_COLLECTIONS,
    DgtCredentials,
)

WGS84 = "EPSG:4326"


def asset_extension(mime: str | None) -> str:
    """File extension for a STAC asset MIME type (``.bin`` when unknown)."""
    if not mime:
        return ".bin"
    key = mime.strip().lower()
    if key in DGT_ASSET_EXT:
        return DGT_ASSET_EXT[key]
    return DGT_ASSET_EXT.get(key.split(";")[0].strip(), ".bin")


def looks_like_asset(head: bytes) -> bool:
    """True when the body starts with a GeoTIFF or LAS/LAZ signature."""
    return any(head[:4] == signature[:4] for signature in DGT_ASSET_SIGNATURES)


def file_looks_valid(path: str | Path) -> bool:
    """True when an existing file starts with a valid asset signature."""
    try:
        with Path(path).open("rb") as handle:
            return looks_like_asset(handle.read(4))
    except OSError:
        return False


def parse_storage_error(body: bytes | str) -> tuple[str | None, str | None]:
    """Return ``(Code, Key)`` from the CDD storage XML error, or ``(None, None)``."""
    if not body:
        return None, None
    text = body if isinstance(body, str) else body.decode("utf-8", "replace")
    if "<Error>" not in text:
        return None, None
    code = key = None
    for match in re.finditer(r"<Code>([^<]+)</Code>|<Key>([^<]+)</Key>", text):
        if match.group(1) and code is None:
            code = match.group(1)
        elif match.group(2) and key is None:
            key = match.group(2)
    return code, key


def download_order_key(collection: str) -> tuple[int, str]:
    """Sort key for a stable product download order."""
    try:
        return (DGT_DOWNLOAD_ORDER.index(collection), collection)
    except ValueError:
        return (len(DGT_DOWNLOAD_ORDER), collection)


def sanitize_name(name: str) -> str:
    """Make a filesystem-safe area name, keeping it readable."""
    normalized = unicodedata.normalize("NFKD", name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", ascii_name).strip("._-")
    return cleaned or "area"


def latest_versions(ids: Sequence[str]) -> tuple[list[str], list[str]]:
    """Keep the highest ``_vNN`` revision per tile; return ``(kept, dropped)``.

    The unversioned item is revision 0. Sorting is stable and deterministic.
    """
    best: dict[str, tuple[int, str]] = {}
    for item_id in ids:
        match = re.search(r"_v(\d+)$", item_id)
        base = item_id[: match.start()] if match else item_id
        version = int(match.group(1)) if match else 0
        if base not in best or version > best[base][0]:
            best[base] = (version, item_id)
    kept = sorted(value[1] for value in best.values())
    kept_set = set(kept)
    dropped = sorted(item_id for item_id in ids if item_id not in kept_set)
    return kept, dropped


class _LoginFormParser(HTMLParser):
    """Extract the Keycloak login form action and hidden fields."""

    def __init__(self) -> None:
        super().__init__()
        self.action: str | None = None
        self.fields: dict[str, str] = {}
        self._inside = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "form" and attributes.get("id") == "kc-form-login":
            self._inside = True
            self.action = attributes.get("action")
        elif tag == "input" and self._inside:
            name = attributes.get("name")
            if name and attributes.get("type") == "hidden":
                self.fields[name] = attributes.get("value") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self._inside:
            self._inside = False


def parse_login_form(html: str) -> tuple[str | None, dict[str, str]]:
    """Return ``(action, hidden_fields)`` for the CDD login form."""
    parser = _LoginFormParser()
    parser.feed(html or "")
    return parser.action, parser.fields


def divide_bbox(
    bbox: tuple[float, float, float, float], max_km2: float = DGT_MAX_CHUNK_KM2
) -> list[tuple[float, float, float, float]]:
    """Split a WGS84 bbox into sub-bboxes of about ``max_km2``."""
    if max_km2 <= 0:
        raise ConfigError(f"max_km2 must be positive, got {max_km2}")
    min_lon, min_lat, max_lon, max_lat = bbox
    mean_lat = (min_lat + max_lat) / 2.0
    km_per_deg = 111.32
    width_km = abs(max_lon - min_lon) * km_per_deg * math.cos(math.radians(mean_lat))
    height_km = abs(max_lat - min_lat) * km_per_deg
    if width_km <= 0 or height_km <= 0 or width_km * height_km <= max_km2:
        return [bbox]
    side = math.sqrt(max_km2)
    ncols = max(1, int(math.ceil(width_km / side)))
    nrows = max(1, int(math.ceil(height_km / side)))
    dlon = (max_lon - min_lon) / ncols
    dlat = (max_lat - min_lat) / nrows
    return [
        (
            min_lon + col * dlon,
            min_lat + row * dlat,
            min_lon + (col + 1) * dlon,
            min_lat + (row + 1) * dlat,
        )
        for row in range(nrows)
        for col in range(ncols)
    ]


@dataclass
class DownloadResult:
    """Counts and tile names from one download run."""

    planned: int = 0
    ok: int = 0
    skipped: int = 0
    failed: int = 0
    missing: int = 0
    failed_tiles: list[str] = field(default_factory=list)
    missing_tiles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "planned": self.planned,
            "ok": self.ok,
            "skipped": self.skipped,
            "failed": self.failed,
            "missing": self.missing,
            "failed_tiles": list(self.failed_tiles),
            "missing_tiles": list(self.missing_tiles),
        }


class DgtCddClient:
    """Authenticated DGT CDD STAC client with a streaming downloader."""

    def __init__(
        self,
        *,
        session: Any | None = None,
        project_root: Path | None = None,
        timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._session = session
        self._credentials: DgtCredentials | None = None
        self._project_root = project_root
        self._timeout = timeout
        self._sleep = sleep

    @staticmethod
    def _requests_module() -> Any:
        return require("requests", extra="dgt", feature="DGT download")

    @property
    def session(self) -> Any:
        if self._session is None:
            self._session = self._requests_module().Session()
        return self._session

    def authenticate(self, credentials: DgtCredentials | None = None) -> bool:
        """Log in to the CDD and leave the session authenticated.

        Credentials come from the explicit argument or the layered settings
        (environment > project-local > user). See
        `structure_from_embeddings.base.settings`.
        """
        if credentials is not None:
            creds = credentials
        else:
            from ..base.settings import load_credentials  # noqa: PLC0415

            loaded = load_credentials(project_root=self._project_root, required=False)
            if loaded is None:
                raise ConfigError(
                    "DGT credentials not configured. Run `sfe config init` "
                    "(user profile, recommended) or `sfe config init --scope local`, "
                    "or set DGT_CDD_USERNAME and DGT_CDD_PASSWORD."
                )
            creds = DgtCredentials(loaded.username, loaded.password)
        session = self.session
        session.headers.update(DGT_HEADERS)
        session.get(DGT_CDD_BASE, timeout=self._timeout).raise_for_status()
        params = urllib.parse.urlencode(
            {
                "client_id": DGT_CDD_CLIENT_ID,
                "response_type": "code",
                "redirect_uri": DGT_CDD_REDIRECT,
                "scope": "openid profile email",
            }
        )
        page = session.get(DGT_CDD_AUTH + "/auth?" + params, timeout=self._timeout)
        page.raise_for_status()
        action, fields = parse_login_form(page.text)
        if not action:
            if str(page.url).startswith(DGT_CDD_BASE) and self.stac_ok():
                self._credentials = creds
                return True
            raise DataError("CDD login form not found; the login page may have changed")
        if action.startswith("/"):
            action = DGT_AUTH_HOST + action
        fields = dict(fields)
        fields["username"] = creds.username
        fields["password"] = creds.password
        login_headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Origin": DGT_AUTH_HOST,
            "Referer": page.url,
        }
        response = session.post(
            action, data=fields, headers=login_headers, allow_redirects=True, timeout=self._timeout
        )
        response.raise_for_status()
        if not str(response.url).startswith(DGT_CDD_BASE):
            raise DataError("CDD login did not redirect back to the CDD; check the credentials")
        if not self.stac_ok():
            raise DataError("CDD login succeeded but the STAC search is not authorised")
        self._credentials = creds
        return True

    def stac_ok(self) -> bool:
        """True when the session can query the STAC search (HTTP 200)."""
        try:
            response = self.session.post(
                DGT_CDD_SEARCH,
                json={"bbox": [-9.0, 38.0, -8.0, 39.0], "limit": 1},
                timeout=self._timeout,
            )
            return bool(response.status_code == 200)
        except Exception:  # noqa: BLE001
            return False

    def _reauthenticate(self) -> bool:
        if self._credentials is None:
            return False
        try:
            return self.authenticate(self._credentials)
        except Exception:  # noqa: BLE001
            return False

    def search(self, bbox: Sequence[float], collections: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """STAC search for one bbox; retry server errors and transient stalls."""
        payload: dict[str, Any] = {"bbox": list(bbox), "limit": DGT_STAC_LIMIT}
        if collections:
            payload["collections"] = list(collections)
        last_error: Exception | None = None
        for attempt in range(DGT_SEARCH_RETRIES):
            try:
                response = self.session.post(DGT_CDD_SEARCH, json=payload, timeout=120)
                if response.status_code in (401, 403):
                    if self._reauthenticate():
                        continue
                    response.raise_for_status()
                if response.status_code >= 500 or response.status_code == 429:
                    raise DataError(f"HTTP {response.status_code} from the CDD search")
                response.raise_for_status()
                data = response.json()
                return list(data.get("features", []) or [])
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < DGT_SEARCH_RETRIES - 1:
                    self._sleep(10 * (2**attempt))
        raise DataError(f"CDD search failed after {DGT_SEARCH_RETRIES} attempts: {last_error}")

    @staticmethod
    def _item_id(feature: Mapping[str, Any]) -> str:
        for link in feature.get("links", []) or []:
            if link.get("rel") == "self" and link.get("href"):
                return str(link["href"]).rstrip("/").split("/")[-1]
        return str(feature.get("id") or "unknown")

    def collect_assets(
        self,
        bbox: tuple[float, float, float, float],
        collections: Sequence[str] | None = None,
        *,
        latest_only: bool = True,
    ) -> dict[tuple[str, str, str], list[str]]:
        """Return ``{(collection, item_id, extension): [urls]}`` for a bbox.

        Assets are keyed by output file so duplicate hrefs and per-search tokens
        collapse into one tile with several candidate URLs.
        """
        assets: dict[tuple[str, str, str], list[str]] = {}
        planned_collections = list(collections or [])
        server_side = [c for c in planned_collections if c not in DGT_UNFILTERED_COLLECTIONS]
        client_side = [c for c in planned_collections if c in DGT_UNFILTERED_COLLECTIONS]
        for chunk in divide_bbox(bbox):
            features: list[dict[str, Any]] = []
            if server_side or not planned_collections:
                features.extend(self.search(chunk, server_side or None))
            if client_side:
                features.extend(
                    feature
                    for feature in self.search(chunk, None)
                    if feature.get("collection") in client_side
                )
            for feature in features:
                collection = str(feature.get("collection") or "unknown")
                item_id = self._item_id(feature)
                for asset in (feature.get("assets") or {}).values():
                    url = asset.get("href")
                    if not url:
                        continue
                    key = (collection, item_id, asset_extension(asset.get("type")))
                    urls = assets.setdefault(key, [])
                    if url not in urls:
                        urls.append(str(url))
        if latest_only:
            assets = self._drop_old_versions(assets)
        return assets

    @staticmethod
    def _drop_old_versions(
        assets: dict[tuple[str, str, str], list[str]]
    ) -> dict[tuple[str, str, str], list[str]]:
        by_collection: dict[tuple[str, str], list[str]] = {}
        for collection, item_id, extension in assets:
            by_collection.setdefault((collection, extension), []).append(item_id)
        drop: set[tuple[str, str, str]] = set()
        for (collection, extension), ids in by_collection.items():
            _kept, dropped = latest_versions(ids)
            for item_id in dropped:
                drop.add((collection, item_id, extension))
        return {key: urls for key, urls in assets.items() if key not in drop}

    def _download(self, urls: Sequence[str], destination: Path, *, overwrite: bool) -> str:
        if destination.is_file() and not overwrite:
            if file_looks_valid(destination):
                return "skip"
        destination.parent.mkdir(parents=True, exist_ok=True)
        part = destination.with_suffix(destination.suffix + ".part")
        reauthenticated = False
        last_reason: str | None = None
        for cycle in range(DGT_DOWNLOAD_RETRIES):
            for url in urls:
                try:
                    with self.session.get(url, stream=True, timeout=120) as response:
                        if response.status_code in (403, 404):
                            head = next(response.iter_content(4096), b"")
                            code, key = parse_storage_error(head)
                            if code:
                                return f"missing: {code} {key or '?'}"
                        if response.status_code in (401, 403):
                            last_reason = f"HTTP {response.status_code}"
                            if not reauthenticated:
                                reauthenticated = True
                                self._reauthenticate()
                            continue
                        response.raise_for_status()
                        content_type = (response.headers.get("Content-Type") or "").lower()
                        stream = response.iter_content(chunk_size=1 << 20)
                        head = next(stream, b"")
                        if "text/html" in content_type or not looks_like_asset(head):
                            last_reason = "not a tile (login page or unexpected content)"
                            if not reauthenticated:
                                reauthenticated = True
                                self._reauthenticate()
                            continue
                        with part.open("wb") as handle:
                            handle.write(head)
                            for chunk in stream:
                                if chunk:
                                    handle.write(chunk)
                    os.replace(part, destination)
                    return "ok"
                except Exception as exc:  # noqa: BLE001
                    last_reason = str(exc)
            if cycle < DGT_DOWNLOAD_RETRIES - 1:
                self._sleep(2**cycle)
        if part.exists():
            part.unlink(missing_ok=True)
        if last_reason:
            import logging

            logging.getLogger(__name__).warning("%s failed: %s", destination.name, last_reason)
        return "fail"

    def download_assets(
        self,
        assets: Mapping[tuple[str, str, str], Sequence[str]],
        destination_root: str | Path,
        *,
        overwrite: bool = False,
        flat: bool = False,
    ) -> DownloadResult:
        """Download a collected asset mapping into a per-product or flat layout."""
        root = Path(destination_root)
        result = DownloadResult(planned=len(assets))
        by_collection: dict[str, list[tuple[str, str, Sequence[str]]]] = {}
        for (collection, item_id, extension), urls in assets.items():
            by_collection.setdefault(collection, []).append((item_id, extension, urls))
        for collection in sorted(by_collection, key=download_order_key):
            subdir = root if flat else root / collection
            subdir.mkdir(parents=True, exist_ok=True)
            for item_id, extension, urls in sorted(by_collection[collection], key=lambda row: row[0]):
                destination = subdir / f"{item_id}{extension}"
                status = self._download(urls, destination, overwrite=overwrite)
                tile = destination.name
                if status == "ok":
                    result.ok += 1
                elif status == "skip":
                    result.skipped += 1
                elif status.startswith("missing: "):
                    result.failed += 1
                    result.missing += 1
                    # the storage error and its object key go into the failed list too
                    result.missing_tiles.append(f"{tile} ({status[len('missing: '):]})")
                    result.failed_tiles.append(result.missing_tiles[-1])
                else:
                    result.failed += 1
                    result.failed_tiles.append(tile)
        return result

    def download(
        self,
        bbox: tuple[float, float, float, float],
        collections: Sequence[str],
        destination: str | Path,
        *,
        area_name: str = "area",
        overwrite: bool = False,
        flat: bool = False,
        latest_only: bool = True,
        dry_run: bool = False,
    ) -> DownloadResult:
        """Collect and download a bbox; write a manifest and failed-tile list."""
        destination = Path(destination)
        assets = self.collect_assets(bbox, collections, latest_only=latest_only)
        if dry_run:
            result = DownloadResult(planned=len(assets))
            for collection, item_id, extension in sorted(assets):
                print(f"{collection}/{item_id}{extension}")
            return result
        result = self.download_assets(assets, destination, overwrite=overwrite, flat=flat)
        destination.mkdir(parents=True, exist_ok=True)
        write_text_atomic(
            destination / f"{sanitize_name(area_name)}_download.txt",
            "\n".join(
                [
                    f"Area: {area_name}",
                    "Source: DGT CDD (cdd.dgterritorio.gov.pt)",
                    "WGS84 bbox: " + ", ".join(f"{value:.6f}" for value in bbox),
                    "Collections: " + ", ".join(collections),
                    f"Tiles planned: {result.planned}",
                    f"Downloaded: {result.ok}; skipped: {result.skipped}; "
                    f"failed: {result.failed}; missing: {result.missing}",
                ]
            )
            + "\n",
        )
        if result.failed_tiles:
            write_text_atomic(destination / f"{sanitize_name(area_name)}_failed.txt",
                              "\n".join(result.failed_tiles) + "\n")
        return result

    def download_aoi(
        self,
        aoi_path: str | Path,
        destination: str | Path,
        collections: Sequence[str] = ("MDT-2m", "MDS-2m"),
        *,
        area_name: str | None = None,
        overwrite: bool = False,
        flat: bool = False,
        latest_only: bool = True,
        dry_run: bool = False,
    ) -> DownloadResult:
        """Download all tiles intersecting an AOI vector (requires geopandas)."""
        gpd = require("geopandas", extra="geo", feature="AOI download")
        path = Path(aoi_path)
        if not path.is_file():
            raise DataError(f"AOI not found: {path}")
        aoi = gpd.read_file(path, engine="pyogrio")
        if aoi.crs is None:
            raise DataError("AOI has no CRS")
        minx, miny, maxx, maxy = (float(v) for v in aoi.to_crs(WGS84).total_bounds)
        name = area_name or path.stem
        return self.download(
            (minx, miny, maxx, maxy),
            collections,
            destination,
            area_name=name,
            overwrite=overwrite,
            flat=flat,
            latest_only=latest_only,
            dry_run=dry_run,
        )


__all__ = [
    "DgtCddClient",
    "DownloadResult",
    "asset_extension",
    "divide_bbox",
    "download_order_key",
    "file_looks_valid",
    "latest_versions",
    "looks_like_asset",
    "parse_login_form",
    "parse_storage_error",
    "sanitize_name",
]
