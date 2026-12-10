import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.catalog.alphaearth import (
    _list_zone_tiffs,
    dequantize_embeddings,
    utm_zone_for_lonlat,
    utm_zones_for_aoi,
)


def test_dequantize_maps_nodata_to_nan() -> None:
    out = dequantize_embeddings(np.array([-128, 0, 127, 64], dtype=np.int8))
    assert np.isnan(out[0])
    assert out[1] == 0.0
    assert out[2] == pytest.approx((127 / 127.5) ** 2)
    assert out[3] == pytest.approx((64 / 127.5) ** 2)


def test_utm_zone_portugal() -> None:
    assert utm_zone_for_lonlat(-9.0, 40.0) == "29N"
    assert utm_zone_for_lonlat(-9.0, -40.0) == "29S"


def test_utm_zone_out_of_range() -> None:
    with pytest.raises(ConfigError):
        utm_zone_for_lonlat(200.0, 0.0)


def test_utm_zones_for_aoi_requires_crs() -> None:
    class FakeAoi:
        crs = None

        def to_crs(self, _crs):  # pragma: no cover - should not be reached
            raise AssertionError

    with pytest.raises(ConfigError):
        utm_zones_for_aoi(FakeAoi())  # type: ignore[arg-type]


def test_list_zone_tiffs_preserves_gcs_scheme() -> None:
    class FakeFS:
        def ls(self, _path, detail=False):
            return [
                "alphaearth_foundations/satellite_embedding/v1/annual/2024/29N/a.tiff",
                "alphaearth_foundations/satellite_embedding/v1/annual/2024/29N/readme.txt",
            ]

    entries = _list_zone_tiffs("gs://alphaearth_foundations/annual/2024/29N", FakeFS())
    assert entries == [
        "gs://alphaearth_foundations/satellite_embedding/v1/annual/2024/29N/a.tiff"
    ]


def test_the_tile_audit_counts_the_cogs_of_each_year_and_zone_without_opening_one() -> None:
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from structure_from_embeddings.catalog.alphaearth import DEFAULT_BASE_URI, tile_counts

    class FakeFS:
        def ls(self, path, detail=False):
            if path.endswith("/2024/29N"):
                return [f"{path[5:]}/a.tiff", f"{path[5:]}/b.tiff", f"{path[5:]}/notes.txt"]
            raise FileNotFoundError(path)  # 2025 not published yet

        def open(self, *_args, **_kwargs):  # pragma: no cover - the audit opens no COG
            raise AssertionError

    aoi = gpd.GeoDataFrame(geometry=[box(-8.25, 40.10, -8.24, 40.11)], crs="EPSG:4326")
    counts = tile_counts(aoi, [2024, 2025], fs=FakeFS())
    assert counts == {(2024, "29N"): 2, (2025, "29N"): 0}
    assert DEFAULT_BASE_URI.endswith("/v1/annual")
    with pytest.raises(ConfigError, match="2016"):
        tile_counts(aoi, [2016], fs=FakeFS())
