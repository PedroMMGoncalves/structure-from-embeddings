"""Regions of the pool draws and of the attribution test (data only, standard library).

``INDEX_REGIONS``: the regions outside Portugal whose LiDAR tiles are listed
as direct links or lie on disk, with what ``sfe data sample --region``
needs to draw pool landscapes there. ``REGION_OF_CRS``: the region a
landscape's CRS places it in. The command line reads ``INDEX_REGIONS`` when
it starts (the ``--region`` help), so this module imports nothing else.
"""

from __future__ import annotations

# Regions outside Portugal whose LiDAR tiles are listed as direct links.
INDEX_REGIONS: dict[str, dict[str, object]] = {
    "castilla-leon": {
        "index": "https://ss3.scayle.es/lidarcyl/LidarPNOA2_CyL_URLs_20260205.txt",
        "crs": "EPSG:25830", "area": (-7.10, 40.05, -1.75, 43.25), "prefix": "e",
        "tile_km": 2.0, "min_returns": 400, "check_served": True, "label": "Pool CyL",
        "source": "PNOA 2nd coverage (2017-2021) served by the Castilla y Leon portal",
    },
    "navarra": {
        "index": "configs/indexes/navarra_2024.txt",
        "crs": "EPSG:25830", "area": (-2.50, 41.90, -0.72, 43.32), "prefix": "n",
        "tile_km": 1.0, "min_returns": 2000, "check_served": False, "label": "Pool Navarra",
        "source": "Navarra 2024 regional survey (filescartografia.navarra.es, CC BY 4.0)",
    },
    "catalunya": {
        "index": "configs/indexes/catalunya_2021_2023.txt",
        "crs": "EPSG:25831", "area": (0.15, 40.50, 3.35, 42.90), "prefix": "c",
        "tile_km": 1.0, "min_returns": 2000, "check_served": False, "label": "Pool Catalunya",
        # the names give only the campaign (2021-2023): read the year from the points
        "year_from_points": True,
        "source": "ICGC territorial LiDAR v3 (2021-2023, CC BY 4.0)",
    },
    # whole-island folders of hand-downloaded PNOA 2023 tiles (see docs/LOCAL_LIDAR.md)
    "la-palma": {
        "local_dir": "local_lidar/pnoa_canarias/La_Palma",
        "crs": "EPSG:4083", "area": (-18.01, 28.45, -17.72, 28.86), "prefix": "a",
        "tile_km": 1.0, "min_returns": 2000, "check_served": False, "label": "Pool La Palma",
        "source": "PNOA 3rd coverage 2023, La Palma",
    },
    "la-gomera": {
        "local_dir": "local_lidar/pnoa_canarias/La_Gomera",
        "crs": "EPSG:4083", "area": (-17.35, 28.01, -17.09, 28.22), "prefix": "b",
        "tile_km": 1.0, "min_returns": 2000, "check_served": False, "label": "Pool La Gomera",
        "source": "PNOA 3rd coverage 2023, La Gomera",
    },
    "euskadi": {
        "index": "configs/indexes/euskadi_2017.txt",
        "crs": "EPSG:25830", "area": (-3.45, 42.47, -1.73, 43.46), "prefix": "v",
        "tile_km": 0.5, "min_returns": 1000, "check_served": False, "label": "Pool Euskadi",
        "source": "geoEuskadi LiDAR 2017 (anonymous FTP, about 3 points/m2)",
    },
}

REGION_OF_CRS = {"EPSG:3763": "Portugal", "EPSG:25830": "Spain", "EPSG:25831": "Spain",
                 "EPSG:4083": "Canary Islands"}

__all__ = ["INDEX_REGIONS", "REGION_OF_CRS"]
