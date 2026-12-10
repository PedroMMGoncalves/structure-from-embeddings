"""On demand: the two embedding sources read one small box of mainland Portugal, and the AlphaEarth years audited.

Run with ``SFE_RUN_LIVE=1``; both sources are public and need no account.
The box is 200 m square near Caramulo, inland, so every pixel has a value.
AlphaEarth lists its UTM zone 29N and opens the headers of its COGs once
(a minute or two); the reads themselves are a few blocks. Nothing is kept:
the reader's files go to a temporary folder.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("SFE_RUN_LIVE") != "1", reason="set SFE_RUN_LIVE=1 to run live integration tests"),
]
LON, LAT = -8.24, 40.104  # the box of the pt-dgt live test
YEAR = 2024
CELLS = 5  # 5 x 5 cells of 40 m: 20 x 20 pixels of 10 m


def _box() -> tuple:
    from pyproj import Transformer

    from structure_from_embeddings.base.constants import PT_TM06
    from structure_from_embeddings.geo.grid import embedding_grid

    x, y = Transformer.from_crs("EPSG:4326", PT_TM06, always_xy=True).transform(LON, LAT)
    return embedding_grid(round(x, -1), round(y, -1), CELLS, CELLS, 40.0)


def test_the_alphaearth_years_are_listed_per_zone() -> None:
    gpd = pytest.importorskip("geopandas")
    gcsfs = pytest.importorskip("gcsfs")
    from shapely.geometry import box

    from structure_from_embeddings.base.constants import EMBEDDING_YEARS
    from structure_from_embeddings.catalog.alphaearth import tile_counts

    aoi = gpd.GeoDataFrame(geometry=[box(LON - 0.01, LAT - 0.01, LON + 0.01, LAT + 0.01)], crs="EPSG:4326")
    counts = tile_counts(aoi, list(EMBEDDING_YEARS), fs=gcsfs.GCSFileSystem(token="anon"))
    print("AlphaEarth COGs per year and zone:", counts)
    assert set(zone for _year, zone in counts) == {"29N"}
    assert all(counts[(year, "29N")] > 0 for year in EMBEDDING_YEARS), counts


def test_alphaearth_gives_64_bands_in_the_dequantised_range() -> None:
    pytest.importorskip("gcsfs")
    pytest.importorskip("geopandas")
    from structure_from_embeddings.base.constants import PT_TM06
    from structure_from_embeddings.catalog.alphaearth_reader import AlphaEarthReader
    from structure_from_embeddings.data.embeddings import alphaearth_grid

    transform, height, width, bounds, _factor = _box()
    with AlphaEarthReader():
        grid = alphaearth_grid(bounds, YEAR, transform, height, width, PT_TM06)
    assert grid.shape == (64, height, width) and grid.dtype == np.float32
    assert np.isfinite(grid).all()  # inland: no NoData
    assert float(np.abs(grid).max()) <= 1.0 and float(np.abs(grid).max()) > 0.0


def test_tessera_gives_128_finite_bands_from_the_pinned_store() -> None:
    pytest.importorskip("geotessera")
    from structure_from_embeddings.base.constants import PT_TM06
    from structure_from_embeddings.data.embeddings import tessera_grid

    transform, height, width, bounds, _factor = _box()
    grid = tessera_grid(bounds, YEAR, transform, height, width, PT_TM06)
    assert grid.shape == (128, height, width) and grid.dtype == np.float32
    assert np.isfinite(grid).all()
    assert float(np.abs(grid).max()) > 0.0  # not a block of zeros
