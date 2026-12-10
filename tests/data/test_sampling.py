import numpy as np
import pytest
import yaml

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data.sampling import (
    classify,
    cover_shares,
    dgt_checker,
    item_flight_year,
    region_of,
    registry_text,
    sample_landscapes,
    separation_km,
)


def test_separation_is_zero_for_touching_boxes_and_grows_with_distance() -> None:
    a = (-8.0, 40.0, -7.95, 40.045)
    assert separation_km(a, a) == 0.0
    assert separation_km(a, (-7.95, 40.0, -7.9, 40.045)) == 0.0
    north = (-8.0, 40.145, -7.95, 40.19)  # 0.1 degree further north, about 11 km
    assert separation_km(a, north) == pytest.approx(0.1 * 110.57, rel=1e-6)


def test_cover_shares_and_classify_apply_the_rules() -> None:
    shares = cover_shares(["5.1.1.6", "6.1.1.1", "2.1.1.1"], [50.0, 30.0, 20.0], 100.0)
    assert shares["5"] == pytest.approx(0.5) and shares["land"] == pytest.approx(1.0)
    box = (-8.0, 41.0, -7.95, 41.045)
    candidate = classify(box, shares, min_land=0.95, min_wildland=0.5)
    assert candidate is not None and candidate.stratum == "north-forest"
    farmland = cover_shares(["2.1.1.1", "6.1.1.1"], [70.0, 30.0], 100.0)
    assert classify(box, farmland, min_land=0.95, min_wildland=0.5) is None
    coast = cover_shares(["5.1.1.6"], [60.0], 100.0)
    assert classify(box, coast, min_land=0.95, min_wildland=0.5) is None
    assert region_of(40.6) == "north" and region_of(39.5) == "centre" and region_of(37.2) == "south"


def test_item_flight_year_comes_from_tile_ids() -> None:
    assert item_flight_year(["MDS-2m-1-07-2024", "MDS-2m-2-07-2024", "MDS-2m-3-01-2025"]) == (
        2024, pytest.approx(2 / 3)
    )
    assert item_flight_year(["no-date"]) == (None, 0.0)


def test_dgt_checker_needs_both_collections_complete_and_one_year() -> None:
    def search(ids_by_collection):
        return lambda bbox, collections: [{"id": i} for i in ids_by_collection[collections[0]]]

    full = [f"X-{i}-07-2024" for i in range(25)]
    box = (-8.0, 40.0, -7.95, 40.045)
    assert dgt_checker(search({"MDT-2m": full, "MDS-2m": full}))(box) == 2024
    assert dgt_checker(search({"MDT-2m": full, "MDS-2m": full[:5]}))(box) is None
    mixed = full[:12] + [f"X-{i}-07-2023" for i in range(13)]
    assert dgt_checker(search({"MDT-2m": mixed, "MDS-2m": mixed}))(box) is None


def _fake_shares(bbox):
    # forest in the north-west, shrubland elsewhere, sea west of -9.3
    if bbox[0] < -9.3:
        return {"land": 0.4, "5": 0.4}
    key = "5" if bbox[1] > 40.0 and bbox[0] < -8.0 else "6"
    return {"land": 1.0, key: 0.8, "2": 0.2}


def test_sample_landscapes_is_reproducible_and_keeps_its_distances() -> None:
    existing = [(-8.245, 40.065, -8.195, 40.110)]
    kwargs = dict(shares_of=_fake_shares, year_of=lambda bbox: 2024, existing=existing, seed=3)
    drawn = sample_landscapes(12, **kwargs)
    assert len(drawn) == 12
    assert [d.bbox for d in drawn] == [d.bbox for d in sample_landscapes(12, **kwargs)]
    assert [d.name for d in drawn] == [f"s{i:03d}" for i in range(1, 13)]
    for i, d in enumerate(drawn):
        assert d.bbox[0] >= -9.3
        assert separation_km(d.bbox, existing[0]) >= 5.0
        assert all(separation_km(d.bbox, o.bbox) >= 1.0 for o in drawn[i + 1 :])
    assert len({d.stratum for d in drawn}) >= 3


def test_sample_landscapes_skips_boxes_without_lidar() -> None:
    drawn = sample_landscapes(
        3, shares_of=_fake_shares, year_of=lambda bbox: None if bbox[1] > 39 else 2025, seed=1
    )
    assert drawn and all(d.bbox[1] <= 39 and d.year == 2025 for d in drawn)


def test_registry_text_loads_as_a_pool_registry(tmp_path) -> None:
    from structure_from_embeddings.data.landscapes import load_registry

    drawn = sample_landscapes(2, shares_of=_fake_shares, year_of=lambda b: 2024, seed=5)
    path = tmp_path / "pool.yaml"
    path.write_text(registry_text(drawn, seed=5, rules="test"), encoding="utf-8")
    registry = load_registry(path)
    assert set(registry) == {"s001", "s002"}
    assert all(ls.pool and not ls.test_only and ls.year == 2024 for ls in registry.values())
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["landscapes"]["s001"]["test_only"] = True
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="pool"):
        load_registry(path)


def test_worldcover_values_map_to_the_cos_classes() -> None:
    from structure_from_embeddings.data.sampling import worldcover_shares, worldcover_tile

    values = np.array([10, 10, 20, 30, 40, 0, 60, 80])
    shares = worldcover_shares(values)
    assert shares["5"] == pytest.approx(2 / 8) and shares["6"] == pytest.approx(1 / 8)
    assert shares["3"] == pytest.approx(1 / 8) and shares["land"] == pytest.approx(7 / 8)
    assert worldcover_tile(-5.2, 40.3) == "N39W006" and worldcover_tile(-2.9, 41.9) == "N39W003"


def test_index_checker_needs_every_tile_served_and_one_year() -> None:
    from pyproj import Transformer

    from structure_from_embeddings.data.sampling import index_checker

    bbox = (-5.200, 40.300, -5.150, 40.345)
    to_grid = Transformer.from_crs("EPSG:4326", "EPSG:25830", always_xy=True)
    xs, ys = to_grid.transform([bbox[0], bbox[2]], [bbox[1], bbox[3]])
    urls = []
    for x in range(int(min(xs) // 2000) * 2, int(max(xs) // 2000) * 2 + 2, 2):
        for y in range(int(min(ys) // 2000) * 2 + 2, int(max(ys) // 2000) * 2 + 4, 2):
            urls.append(f"https://h/se/PNOA-2020-CYL-SE-{x:03d}-{y:04d}-ORT-CLR-RGBI.laz")
    assert index_checker(urls, "EPSG:25830")(bbox) == 2020
    assert index_checker(urls[1:], "EPSG:25830")(bbox) is None  # a tile missing
    assert index_checker(urls, "EPSG:25830", served=lambda u: False)(bbox) is None


def test_registry_text_carries_source_defaults(tmp_path) -> None:
    from structure_from_embeddings.data.landscapes import load_registry

    drawn = sample_landscapes(1, shares_of=_fake_shares, year_of=lambda b: 2019, seed=2, prefix="e")
    text = registry_text(
        drawn, seed=2, rules="test", label="Pool CyL",
        defaults={"source": "index", "laz_index": "https://h/list.txt", "crs": "EPSG:25830",
                  "min_returns": 400},
    )
    path = tmp_path / "es.yaml"
    path.write_text(text, encoding="utf-8")
    (landscape,) = load_registry(path).values()
    assert landscape.name == "e001" and landscape.source == "index" and landscape.pool
    assert landscape.crs == "EPSG:25830" and landscape.min_returns == 400


def test_one_km_tiles_and_years_anywhere_in_the_name(tmp_path) -> None:
    from structure_from_embeddings.catalog.tile_index import select_tiles, tile_year
    from structure_from_embeddings.data.landscapes import load_registry

    url = "https://h/5_LIDAR/las_cam_536-4713_2024_NAV_EPSG25830.laz"
    assert tile_year(url) == 2024
    assert tile_year("https://h/PNOA-2019-CYL-NE-344-4686-ORT-CLR-RGBI.laz") == 2019
    assert select_tiles([url], (536500.0, 4712500.0, 536600.0, 4712600.0), 1.0) == [url]
    assert select_tiles([url], (536500.0, 4711500.0, 536600.0, 4711600.0), 1.0) == []
    path = tmp_path / "r.yaml"
    path.write_text(
        "landscapes:\n  a: {year: 2024, bbox: [-1.7, 43.1, -1.6, 43.2], source: index,"
        " laz_index: x.txt, tile_km: 1}\n",
        encoding="utf-8",
    )
    assert load_registry(path)["a"].tile_km == 1.0


def test_icgc_tiles_are_named_by_their_lower_left_corner() -> None:
    from structure_from_embeddings.catalog.tile_index import tile_bounds

    url = "https://h/full10km2551/lidar-territorial-v3r1-full1km259514-2021-2023.laz"
    assert tile_bounds(url, 1.0) == (259000.0, 4514000.0, 260000.0, 4515000.0)


def test_gps_year_reads_adjusted_standard_time() -> None:
    from structure_from_embeddings.data.sampling import gps_year

    # 2021-07-01 00:00 UTC is 1309132818 GPS seconds (18 leap seconds ignored: same year)
    adjusted = np.array([1309132800.0 - 1.0e9] * 3)
    assert gps_year(adjusted) == 2021


def test_index_checker_can_take_the_year_from_elsewhere() -> None:
    from structure_from_embeddings.data.sampling import index_checker

    url = "https://h/full10km2551/lidar-territorial-v3r1-full1km259514-2021-2023.laz"
    from pyproj import Transformer

    to_wgs = Transformer.from_crs("EPSG:25831", "EPSG:4326", always_xy=True)
    lon0, lat0 = to_wgs.transform(259200.0, 4514200.0)
    lon1, lat1 = to_wgs.transform(259800.0, 4514800.0)
    bbox = (lon0, lat0, lon1, lat1)
    assert index_checker([url], "EPSG:25831", tile_km=1.0)(bbox) == 2021  # from the name
    assert index_checker([url], "EPSG:25831", tile_km=1.0, year_from=lambda t: 2022)(bbox) == 2022
    assert index_checker([url], "EPSG:25831", tile_km=1.0, year_from=lambda t: None)(bbox) is None


def test_geoeuskadi_tiles_use_hectometre_corners_and_the_folder_year() -> None:
    from structure_from_embeddings.catalog.tile_index import tile_bounds, tile_year

    url = "ftp://ftp.geo.euskadi.eus/lidar/LIDAR/LIDAR_2017_ETRS89/037/4850-47995.laz"
    assert tile_bounds(url, 0.5) == (485000.0, 4799500.0, 485500.0, 4800000.0)
    assert tile_year(url) == 2017


def test_pool_landscapes_are_sampled_as_they_are_read(landscapes, data_root) -> None:
    from dataclasses import replace

    from structure_from_embeddings.data.loading import load_landscapes

    marked = [replace(ls, pool=True) if ls.name == "north" else ls for ls in landscapes]
    full = load_landscapes(landscapes, data_root)
    cut = load_landscapes(marked, data_root, pool_max_cells=50)
    assert (cut["landscape"] == "north").sum() == 50
    others = full[full["landscape"] != "north"]
    assert (cut["landscape"] != "north").sum() == len(others)  # test landscapes keep every cell
