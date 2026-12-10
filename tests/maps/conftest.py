"""A tiny COS GeoPackage over the grid of the synthetic landscape ``north`` (tests/conftest.py).

The grid is 60 x 60 cells of 40 m with its top-left corner at (0, 100 000) in
EPSG:3763. The polygons, in file order, are vertical bands of 10 cell columns:

========  ==========  =========================
columns   COS code    forest type
========  ==========  =========================
0-9       2.1.1.1     none (crops)
10-19     5.1.2.1     maritime pine
20-29     5.1.1.6     eucalypt
30-39     5.1.1.1     cork oak
40-49     5.1.1.7     acacia
50-59     (none)      no COS class
========  ==========  =========================

and, drawn last over the west half of column 10, a strip of 5.1.1.3
(deciduous oak): column 10 is half oak and half pine, a tie that goes to the
first code in sorted order (5.1.1.3).
"""

from __future__ import annotations

from pathlib import Path

import pytest

LEFT, TOP, N_SIDE, CELL_M = 0.0, 100_000.0, 60, 40.0
BANDS = (
    ("2.1.1.1", 0, 10),
    ("5.1.2.1", 10, 20),
    ("5.1.1.6", 20, 30),
    ("5.1.1.1", 30, 40),
    ("5.1.1.7", 40, 50),
)
OAK_STRIP = ("5.1.1.3", 400.0, 420.0)  # x from, x to: the west half of column 10


@pytest.fixture(scope="session")
def cos_gpkg(tmp_path_factory) -> Path:
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    from shapely.geometry import box

    bottom = TOP - N_SIDE * CELL_M
    codes = [code for code, _, _ in BANDS] + [OAK_STRIP[0]]
    geometries = [box(LEFT + first * CELL_M, bottom, LEFT + end * CELL_M, TOP) for _, first, end in BANDS]
    geometries.append(box(OAK_STRIP[1], bottom, OAK_STRIP[2], TOP))
    path = tmp_path_factory.mktemp("cos") / "cos2025v1.gpkg"
    gpd.GeoDataFrame({"cos25v1_n4_c": codes, "cos25v1_n4_l": codes}, geometry=geometries, crs="EPSG:3763").to_file(
        path, layer="cos2025v1", driver="GPKG", engine="pyogrio"
    )
    return path
