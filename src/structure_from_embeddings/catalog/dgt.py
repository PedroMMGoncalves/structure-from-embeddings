"""DGT CDD access contract, credentials and downloader constants.

The DGT Data Center (CDD) exposes a STAC search and an authenticated Keycloak
login. The downloader is a Python port of the ArcGIS Tool 01 behaviour; the
original toolbox is GPL-3.0-or-later, and the port is distributed under the
same licence.

Reference
---------
``lidar-terrain-arcgis-tools`` (Tool 01, ``DownloadDGTData``), Copyright 2026
Pedro Gonçalves, GPL-3.0-or-later, DOI 10.5281/zenodo.20694266,
https://github.com/PedroMMGoncalves/lidar-terrain-arcgis-tools

This port is distributed under the same licence as the toolbox it comes from,
GPL-3.0-or-later, as part of structure-from-embeddings; see ``NOTICE`` and
``docs/CREDITS.md``. The earlier Apache-2.0 Soil@Int client
(``soilint/core/catalogs/dgt_cdd.py``) was the second reference for the port.

Credentials
-----------
No credential file is included in this repository. At runtime the layered
settings in ``structure_from_embeddings.base.settings`` resolve credentials from the environment,
the project-local ``config/local/credentials.toml``, or the user profile
``credentials.toml`` (in that order). No secret is logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .http import USER_AGENT

DGT_CDD_BASE = "https://cdd.dgterritorio.gov.pt"
DGT_CDD_SEARCH = DGT_CDD_BASE + "/dgt-be/v1/search"
DGT_CDD_AUTH = (
    "https://auth.cdd.dgterritorio.gov.pt/realms/dgterritorio/protocol/openid-connect"
)
DGT_CDD_CLIENT_ID = "aai-oidc-dgt"
DGT_CDD_REDIRECT = DGT_CDD_BASE + "/auth/callback"
DGT_AUTH_HOST = "https://auth.cdd.dgterritorio.gov.pt"

DGT_STAC_LIMIT = 1000
DGT_MAX_CHUNK_KM2 = 200.0
DGT_DOWNLOAD_RETRIES = 4
DGT_SEARCH_RETRIES = 3

DGT_ASSET_EXT: dict[str, str] = {
    "image/tiff; application=geotiff": ".tif",
    "image/tiff;application=geotiff": ".tif",
    "image/tiff": ".tif",
    "application/vnd.laszip": ".laz",
    "application/vnd.las": ".las",
}
DGT_ASSET_SIGNATURES: tuple[bytes, ...] = (
    b"II*\x00",
    b"MM\x00*",
    b"II+\x00",
    b"MM\x00+",
    b"LASF",
)
DGT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
    "Accept-Language": "pt-PT,pt;q=0.8,en;q=0.6",
}

DGT_UNFILTERED_COLLECTIONS: tuple[str, ...] = ("ORTOSAT-2023",)
DGT_DOWNLOAD_ORDER: tuple[str, ...] = ("MDT-50cm", "MDS-50cm", "MDT-2m", "MDS-2m", "LAZ")
# the 2 m terrain and surface models that define the grid of a DGT landscape
TERRAIN_COLLECTIONS: tuple[str, ...] = ("MDT-2m", "MDS-2m")


@dataclass(frozen=True)
class DgtCredentials:
    """CDD username/password, with the password hidden from ``repr``."""

    username: str
    password: str = field(repr=False)


__all__ = [
    "DGT_ASSET_EXT",
    "DGT_ASSET_SIGNATURES",
    "DGT_AUTH_HOST",
    "DGT_CDD_AUTH",
    "DGT_CDD_BASE",
    "DGT_CDD_CLIENT_ID",
    "DGT_CDD_REDIRECT",
    "DGT_CDD_SEARCH",
    "DGT_DOWNLOAD_ORDER",
    "DGT_HEADERS",
    "DGT_MAX_CHUNK_KM2",
    "DGT_STAC_LIMIT",
    "DGT_UNFILTERED_COLLECTIONS",
    "DgtCredentials",
    "TERRAIN_COLLECTIONS",
]
