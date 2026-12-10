"""Tile indexes read offline: the shipped tile lists; the indexes that need a request give None (T7 in part)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from structure_from_embeddings.catalog.indexes import (
    list_tiles,
    readable_offline,
    remote,
    tiles_within,
)
from structure_from_embeddings.catalog.providers import (
    find_provider,
    load_providers,
    parse_entry,
    shipped_folder,
)


def test_a_shipped_tile_list_gives_its_tiles_with_footprints_and_years() -> None:
    navarra = find_provider(load_providers(), "es-navarra")
    latest = navarra.survey()
    tiles = list_tiles(navarra, latest)
    assert tiles is not None
    lines = [line for line in navarra.resolve(str(latest.index["url"])).read_text(encoding="utf-8").splitlines()
             if line.strip()]
    assert len(tiles) == len(lines) > 10_000
    first = next(t for t in tiles if t.name.startswith("las_cam_536-4713_2024"))
    assert first.bounds == (536_000.0, 4_712_000.0, 537_000.0, 4_713_000.0)  # upper-left corner, 1 km
    assert first.year == 2024 and first.survey == "2024" and first.bytes is None and first.source.startswith("https://")
    older = list_tiles(navarra, navarra.survey("2017"))
    assert older is not None and {t.year for t in older} == {2017}
    euskadi = find_provider(load_providers(), "es-euskadi")
    small = list_tiles(euskadi, euskadi.survey())
    assert small is not None and {round(t.bounds[2] - t.bounds[0]) for t in small} == {500}
    pytest.importorskip("shapely")
    from shapely.geometry import box

    picked = tiles_within(tiles, box(536_100.0, 4_712_100.0, 536_900.0, 4_712_900.0))
    assert [t.name for t in picked] == [first.name]


def test_an_area_on_the_tile_lines_meets_only_its_own_tiles_after_a_round_trip_through_degrees() -> None:
    """The coverage lookup reprojects each piece from EPSG:4326 into the provider's CRS: the slivers the round
    trip leaves across the tile lines (a fraction of a mm) are not tiles of the area (validation B11)."""
    pytest.importorskip("shapely")
    from shapely.geometry import box

    from structure_from_embeddings.geo.area import reproject

    navarra = find_provider(load_providers(), "es-navarra")
    tiles = list_tiles(navarra, navarra.survey("2024"))
    assert tiles is not None
    area = box(599_000.0, 4_764_000.0, 602_000.0, 4_767_000.0)  # 3 x 3 tiles of 1 km, edges on the tile lines
    round_trip = reproject(reproject(area, "EPSG:25830", "EPSG:4326")[0], "EPSG:4326", "EPSG:25830")[0]
    picked = sorted(t.name for t in tiles_within(tiles, round_trip))
    expected = sorted(f"las_cam_{x}-{y}_2024_NAV_EPSG25830.laz" for x in (599, 600, 601) for y in (4765, 4766, 4767))
    assert picked == expected
    # a real strip across a tile line is kept: 2 m into the next row of tiles
    strip = sorted(t.name for t in tiles_within(tiles, box(599_000.0, 4_764_000.0, 602_000.0, 4_767_002.0)))
    assert len(strip) == 12 and "las_cam_600-4768_2024_NAV_EPSG25830.laz" in strip


def test_a_tile_takes_the_year_in_its_name_only_where_the_entry_says_the_index_gives_it(tmp_path: Path) -> None:
    """year_from: index reads the name; else the survey's single year, or None for a survey of several years."""
    catalunya = find_provider(load_providers(), "es-catalunya")
    assert catalunya.year_from == "gps-time" and catalunya.survey().years == (2021, 2023)
    tiles = list_tiles(catalunya, catalunya.survey())
    assert tiles is not None and len(tiles) > 30_000
    assert all("-2021-" in t.name for t in tiles[:10])  # the campaign is in the names, not the flight year
    assert {t.year for t in tiles} == {None}  # flown in 2021, 2022 or 2023: known once the points are read
    raw = yaml.safe_load((shipped_folder() / "es-castilla-leon.yaml").read_text(encoding="utf-8"))
    names = ["PNOA_2018_CYL_NE_354-4614_ORT_CLR_RGBI.laz", "PNOA_2020_CYL_SW_356-4614_ORT_CLR_RGBI.laz",
             "PNOA_CYL_SW_358-4614_ORT_CLR_RGBI.laz"]
    (tmp_path / "cyl.txt").write_text("".join(f"https://example.org/lidar/{n}\n" for n in names), encoding="utf-8")
    raw["surveys"][0]["index"] = {"kind": "file", "url": "cyl.txt"}
    castilla = parse_entry(raw, tmp_path / "es-castilla-leon.yaml", origin="user")
    assert castilla.year_from == "index" and castilla.survey().years == (2017, 2021)
    listed = list_tiles(castilla, castilla.survey())
    assert listed is not None and [t.year for t in listed] == [2018, 2020, None]  # a name without a year: None
    raw["year_from"] = "survey"
    spans = parse_entry(raw, tmp_path / "es-castilla-leon.yaml", origin="user")
    assert {t.year for t in list_tiles(spans, spans.survey()) or ()} == {None}  # names not read; five years
    raw["surveys"][0]["years"] = [2019, 2019]
    single = parse_entry(raw, tmp_path / "es-castilla-leon.yaml", origin="user")
    assert {t.year for t in list_tiles(single, single.survey()) or ()} == {2019}  # the survey's one year


def test_an_index_that_needs_a_request_is_not_listed_offline() -> None:
    providers = load_providers()
    for provider_id in ("pt-dgt", "es-castilla-leon"):
        provider = find_provider(providers, provider_id)
        assert not readable_offline(provider.survey()) and list_tiles(provider, provider.survey()) is None
    assert remote("https://x/y.txt") and remote("FTP://x") and not remote("indexes/x.txt")
