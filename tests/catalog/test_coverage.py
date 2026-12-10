"""Coverage lookup, shares, the split of landscapes and the grid CRS rule (T6; SPEC_v1 5.1.3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyproj")

import shapely  # noqa: E402
from shapely.geometry import box  # noqa: E402

from structure_from_embeddings.base.errors import ConfigError  # noqa: E402
from structure_from_embeddings.catalog.coverage import (  # noqa: E402
    MIN_PIECE_KM2,
    NO_PROVIDER,
    NO_TILE,
    PROVIDER_CRS_RULE,
    WGS84,
    area_grid_for,
    bbox_area,
    cover,
    coverage_geometry,
    geodesic_km2,
    grid_crs_for,
    lookup_order,
    split,
)
from structure_from_embeddings.catalog.indexes import list_tiles, tiles_within  # noqa: E402
from structure_from_embeddings.catalog.providers import find_provider, load_providers, parse_entry  # noqa: E402
from structure_from_embeddings.geo.area import AUTO_CRS_RULE, GIVEN_CRS_RULE, Area, reproject  # noqa: E402

# fixture places (min_lon, min_lat, max_lon, max_lat)
PT = (-8.25, 40.05, -8.15, 40.12)  # mainland Portugal
ES_NA = (-1.70, 42.78, -1.60, 42.85)  # Navarra
SEA = (-10.60, 39.40, -10.50, 39.50)  # the Atlantic
PT_ES = (-6.35, 41.45, -6.15, 41.55)  # across the border of Portugal and Castilla y Leon
ALTSASU = (-2.18, 42.89, -2.16, 42.91)  # Navarra at its border with Euskadi: both coverages (priority 20) hold it
NAVARRA_2017_ONLY = (-1.3436, 43.1872, -1.3336, 43.1972)  # the north of Navarra: 2017 tiles, no 2024 tile


def _shares_sum_to_one(found, area: Area) -> None:
    """The shares are fractions of the study area: its parts and its uncovered rest hold all of it, and once.

    ``cover`` divides by the sum of the pieces, so the sum alone cannot fail: the total is checked against the
    area itself, in the grid CRS, and the pieces must not overlap.
    """
    assert abs(sum(p.share for p in found.parts) + found.uncovered_share - 1.0) < 1e-9
    whole = reproject(reproject(area.geometry, area.crs, WGS84)[0], WGS84, found.crs)[0].area / 1e6
    assert found.km2 == pytest.approx(whole, rel=1e-6)
    assert found.km2 == pytest.approx(sum(p.km2 for p in found.parts) + sum(u.km2 for u in found.uncovered))
    pieces = [p.geometry for p in found.parts] + [u.geometry for u in found.uncovered]
    for number, first in enumerate(pieces):
        for second in pieces[number + 1:]:
            assert first.intersection(second).area < 1.0  # m2: no area counted twice


def test_fixture_places_give_the_expected_parts() -> None:
    providers = load_providers()
    portugal = cover(bbox_area(PT), providers)
    assert portugal.shares() == {"pt-dgt": pytest.approx(1.0)} and not portugal.uncovered
    assert portugal.crs == "EPSG:3763" and portugal.crs_rule == PROVIDER_CRS_RULE.format(provider="pt-dgt")
    assert portugal.parts[0].survey.id == "national"
    navarra = cover(bbox_area(ES_NA), providers)
    assert list(navarra.shares()) == ["es-navarra"] and navarra.crs == "EPSG:25830"
    assert navarra.parts[0].survey.id == "2024"  # the latest survey
    sea = cover(bbox_area(SEA), providers)
    assert not sea.parts and sea.uncovered[0].cause == NO_PROVIDER and sea.uncovered_share == pytest.approx(1.0)
    assert sea.crs == "EPSG:32629" and sea.crs_rule == AUTO_CRS_RULE
    border = cover(bbox_area(PT_ES), providers)
    assert set(border.shares()) == {"pt-dgt", "es-castilla-leon"}
    assert all(0.3 < share < 0.7 for share in border.shares().values())
    for found, place in ((portugal, PT), (navarra, ES_NA), (sea, SEA), (border, PT_ES)):
        _shares_sum_to_one(found, bbox_area(place))


def test_a_landscape_across_a_boundary_splits_into_one_per_provider() -> None:
    pieces, warnings = split("cross", bbox_area(PT_ES, "cross"), load_providers())
    assert sorted((p.name, p.crs) for p in pieces) == [("cross_es-castilla-leon", "EPSG:25830"),
                                                        ("cross_pt-dgt", "EPSG:3763")]
    assert warnings[0] == ("cross crosses es-castilla-leon and pt-dgt: split into cross_es-castilla-leon and "
                           "cross_pt-dgt")
    assert len({p.survey.id for p in pieces}) == 2  # each piece one survey of its own provider
    inside, warnings = split("lousa", bbox_area(PT, "lousa"), load_providers())
    assert [p.name for p in inside] == ["lousa"] and warnings == []


def _provider(tmp_path: Path, provider_id: str, square: tuple[float, float, float, float], priority: int,
              grid_crs: str = "EPSG:32631", surveys: list | None = None):
    """A synthetic provider covering a box of degrees near (0, 0)."""
    folder = tmp_path / "providers"
    (folder / "coverage").mkdir(parents=True, exist_ok=True)
    (folder / "coverage" / f"{provider_id}.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                                                    "geometry": box(*square).__geo_interface__}]}), encoding="utf-8")
    raw = {
        "schema": 1, "id": provider_id, "name": provider_id, "country": "XX", "priority": priority,
        "verified": False, "coverage": f"coverage/{provider_id}.geojson", "access": {"type": "direct", "test": "head"},
        "crs": grid_crs, "grid_crs": grid_crs, "format": "laz", "classification": {"ground": [2], "exclude": [7]},
        "year_from": "survey", "tile": {"size_m": [1000, 1000], "naming": {  # t_123-4567_.laz: upper-left, km
            "pattern": "*[-_]{x:3}[-_]{y:4}[-_]*", "unit_m": 1000, "corner": "upper-left"}},
        "surveys": surveys or [{"id": "s1", "years": [2020, 2020], "index": {"kind": "file", "url": "https://x/t.txt"}},
                               {"id": "s2", "years": [2023, 2023], "index": {"kind": "file", "url": "https://x/u.txt"}}],
        "licence": {"name": "test"},
    }
    return parse_entry(raw, folder / f"{provider_id}.yaml", origin="user")


def _area(bounds: tuple[float, float, float, float], name: str = "area") -> Area:
    return bbox_area(bounds, name)


def test_priority_decides_overlaps_and_ties_go_to_the_newest_survey_then_the_id(tmp_path: Path) -> None:
    low = _provider(tmp_path, "aa-low", (0.0, 0.0, 0.2, 0.2), 10)
    high = _provider(tmp_path, "bb-high", (0.1, 0.0, 0.3, 0.2), 20, grid_crs="EPSG:32630")
    found = cover(_area((0.05, 0.05, 0.25, 0.15)), [low, high])
    assert found.shares() == {"bb-high": pytest.approx(0.75, abs=0.01), "aa-low": pytest.approx(0.25, abs=0.01)}
    assert found.crs == "EPSG:32630"  # the grid CRS of the largest share
    assert found.parts[0].provider.id == "bb-high" and found.parts[0].survey.id == "s2"  # the latest survey
    tie = _provider(tmp_path, "cc-tie", (0.1, 0.0, 0.3, 0.2), 10)
    tied = cover(_area((0.12, 0.05, 0.18, 0.15)), [tie, low])
    assert list(tied.shares()) == ["aa-low"]  # same priority and surveys: the first id
    newer = _provider(tmp_path, "zz-newer", (0.1, 0.0, 0.3, 0.2), 10,
                      surveys=[{"id": "s3", "years": [2024, 2024], "index": {"kind": "file", "url": "https://x/v.txt"}}])
    assert list(cover(_area((0.12, 0.05, 0.18, 0.15)), [tie, low, newer]).shares()) == ["zz-newer"]
    assert [p.id for p in lookup_order([low, high, newer, tie])] == ["bb-high", "zz-newer", "aa-low", "cc-tie"]
    named = cover(_area((0.05, 0.05, 0.25, 0.15)), [low, high], survey="s1")
    assert {p.survey.id for p in named.parts} == {"s1"}
    with pytest.raises(ConfigError, match="has no survey 'nope'"):
        cover(_area((0.05, 0.05, 0.25, 0.15)), [low, high], survey="nope")
    _shares_sum_to_one(found, _area((0.05, 0.05, 0.25, 0.15)))
    _shares_sum_to_one(tied, _area((0.12, 0.05, 0.18, 0.15)))
    _shares_sum_to_one(named, _area((0.05, 0.05, 0.25, 0.15)))


def test_a_small_part_goes_to_the_uncovered_rest(tmp_path: Path) -> None:
    big = _provider(tmp_path, "aa-big", (0.0, 0.0, 1.0, 1.0), 10)
    sliver = _provider(tmp_path, "bb-sliver", (0.0, 0.0, 0.004, 0.02), 20)  # 0.98 km2: under 1 km2 and 1% of the area
    found = cover(_area((0.0, 0.0, 0.5, 0.5)), [big, sliver])
    assert list(found.shares()) == ["aa-big"]
    assert [u.cause for u in found.uncovered] == ["small part of bb-sliver"]
    assert 0.0 < found.uncovered_share < 0.01
    _shares_sum_to_one(found, _area((0.0, 0.0, 0.5, 0.5)))
    edge = cover(_area((0.003, 0.0, 0.006, 0.05)), [big, sliver])  # the same sliver is a third of a small area
    assert set(edge.shares()) == {"aa-big", "bb-sliver"}
    _shares_sum_to_one(edge, _area((0.003, 0.0, 0.006, 0.05)))


def test_the_grid_crs_is_given_or_the_largest_providers_or_the_utm_zone(tmp_path: Path) -> None:
    one = _provider(tmp_path, "aa-one", (0.0, 0.0, 1.0, 1.0), 10, grid_crs="EPSG:32631")
    area = _area((0.1, 0.1, 0.2, 0.2))
    assert grid_crs_for(area, [one]) == ("EPSG:32631", PROVIDER_CRS_RULE.format(provider="aa-one"))
    assert grid_crs_for(area, [one], "EPSG:3857") == ("EPSG:3857", GIVEN_CRS_RULE)
    assert grid_crs_for(area, [one], "auto")[0] == "EPSG:32631"
    assert grid_crs_for(_area((5.1, 0.1, 5.2, 0.2)), [one]) == ("EPSG:32631", AUTO_CRS_RULE)  # nobody: UTM 31N
    assert grid_crs_for(_area((-3.1, 0.1, -3.0, 0.2)), [one]) == ("EPSG:32630", AUTO_CRS_RULE)
    with pytest.raises(ConfigError, match="projected"):
        grid_crs_for(area, [one], "EPSG:4326")
    grid = area_grid_for(area, [one])
    assert grid.crs == "EPSG:32631" and grid.crs_rule == PROVIDER_CRS_RULE.format(provider="aa-one")
    assert grid.left % 40 == 0 and grid.top % 40 == 0
    found = cover(area, [one], crs="EPSG:32630")  # an override moves the shares into its CRS
    assert found.crs == "EPSG:32630" and found.crs_rule == GIVEN_CRS_RULE
    _shares_sum_to_one(found, area)


def test_an_area_in_another_crs_is_looked_up_in_degrees(tmp_path: Path) -> None:
    one = _provider(tmp_path, "aa-one", (0.0, 0.0, 1.0, 1.0), 10)
    projected = reproject(box(0.2, 0.2, 0.4, 0.4), "EPSG:4326", "EPSG:32631")[0]
    area = Area(projected, "EPSG:32631", "", "utm", 1, 0, 0)
    found = cover(area, [one])
    assert found.shares() == {"aa-one": pytest.approx(1.0)}
    _shares_sum_to_one(found, area)


def _listed(tmp_path: Path, name: str, square: tuple[float, float, float, float], years: tuple[int, int]) -> dict:
    """A survey whose shipped tile list holds the 1 km tiles (EPSG:32631) over a box of degrees near (0, 0)."""
    import math

    left, bottom, right, top = reproject(box(*square), WGS84, "EPSG:32631")[0].bounds
    names = [f"https://example.org/{name}/t_{x:03d}-{y + 1:04d}_.laz"
             for x in range(math.floor(left / 1000), math.ceil(right / 1000))
             for y in range(math.floor(bottom / 1000), math.ceil(top / 1000))]
    folder = tmp_path / "providers" / "indexes"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return {"id": name, "years": list(years), "index": {"kind": "file", "url": f"indexes/{name}.txt"}}


def _footprints(part) -> object:
    return shapely.union_all([box(*tile.bounds) for tile in part.tiles])


def test_tiles_move_the_area_they_miss_to_the_uncovered_rest(tmp_path: Path) -> None:
    one = _provider(tmp_path, "aa-one", (0.0, 0.0, 1.0, 1.0), 10,
                    surveys=[_listed(tmp_path, "west", (0.10, 0.10, 0.15, 0.20), (2020, 2020))])
    found = cover(_area((0.1, 0.1, 0.2, 0.2)), [one])
    assert found.parts[0].share == pytest.approx(0.5, abs=0.06)  # the tiles snap outward by up to 1 km
    assert [u.cause for u in found.uncovered] == [f"{NO_TILE}aa-one"]
    assert found.parts[0].tiles and found.parts[0].geometry.difference(_footprints(found.parts[0])).area < 1.0
    _shares_sum_to_one(found, _area((0.1, 0.1, 0.2, 0.2)))
    remote = _provider(tmp_path, "bb-remote", (0.0, 0.0, 1.0, 1.0), 10)  # an index read with a request
    whole = cover(_area((0.1, 0.1, 0.2, 0.2)), [remote])
    assert whole.parts[0].tiles is None and whole.parts[0].share == pytest.approx(1.0)  # its coverage stands
    none = _provider(tmp_path, "cc-none", (0.0, 0.0, 1.0, 1.0), 10,
                     surveys=[_listed(tmp_path, "far", (0.60, 0.60, 0.65, 0.65), (2020, 2020))])
    nothing = cover(_area((0.1, 0.1, 0.2, 0.2)), [none])
    assert not nothing.parts and [u.cause for u in nothing.uncovered] == [f"{NO_TILE}cc-none"]
    for each in (whole, nothing):
        _shares_sum_to_one(each, _area((0.1, 0.1, 0.2, 0.2)))


def test_the_gap_of_a_provider_goes_to_the_next_one_whose_tiles_cover_it(tmp_path: Path) -> None:
    """Equal priorities, the same coverage: each place goes to a provider with a tile there, the newest first."""
    old = _provider(tmp_path, "aa-old", (0.0, 0.0, 0.3, 0.2), 20,
                    surveys=[_listed(tmp_path, "everywhere", (0.0, 0.0, 0.3, 0.2), (2017, 2017))])
    new = _provider(tmp_path, "bb-new", (0.0, 0.0, 0.3, 0.2), 20,
                    surveys=[_listed(tmp_path, "west-half", (0.0, 0.0, 0.15, 0.2), (2024, 2024))])
    found = cover(_area((0.05, 0.05, 0.25, 0.15)), [old, new])
    assert [p.provider.id for p in found.parts] == ["bb-new", "aa-old"]  # the newest survey first
    assert found.shares()["bb-new"] == pytest.approx(0.5, abs=0.06) and found.uncovered_share < 1e-6
    for part in found.parts:  # each part is where its own provider has tiles
        assert part.geometry.difference(_footprints(part)).area < 1.0
    _shares_sum_to_one(found, _area((0.05, 0.05, 0.25, 0.15)))
    pieces, _warnings = split("both", _area((0.05, 0.05, 0.25, 0.15), "both"), [old, new])
    assert sorted(p.name for p in pieces) == ["both_aa-old", "both_bb-new"]
    east = _provider(tmp_path, "cc-east", (0.0, 0.0, 0.3, 0.2), 20,
                     surveys=[_listed(tmp_path, "east", (0.2, 0.0, 0.3, 0.2), (2017, 2017))])
    west = _provider(tmp_path, "dd-west", (0.0, 0.0, 0.3, 0.2), 20,
                     surveys=[_listed(tmp_path, "west", (0.0, 0.0, 0.1, 0.2), (2024, 2024))])
    strip = cover(_area((0.05, 0.05, 0.25, 0.15)), [east, west])  # nobody has a tile in the middle
    assert {p.provider.id for p in strip.parts} == {"cc-east", "dd-west"}
    assert [u.cause for u in strip.uncovered] == [f"{NO_TILE}dd-west"]  # the gap of the first that held it
    assert 0.3 < strip.uncovered_share < 0.55
    _shares_sum_to_one(strip, _area((0.05, 0.05, 0.25, 0.15)))


def test_what_the_latest_survey_misses_goes_to_an_older_survey_of_the_same_provider(tmp_path: Path) -> None:
    """Step 3 with two surveys of different tile extents: a part uses the latest survey whose tiles cover it."""
    two = _provider(tmp_path, "aa-two", (0.0, 0.0, 0.3, 0.2), 20, surveys=[
        _listed(tmp_path, "old-all", (0.0, 0.0, 0.3, 0.2), (2017, 2017)),
        _listed(tmp_path, "new-west", (0.0, 0.0, 0.15, 0.2), (2024, 2024))])
    both = _area((0.05, 0.05, 0.25, 0.15), "both")
    found = cover(both, [two])
    assert [(p.provider.id, p.survey.id) for p in found.parts] == [("aa-two", "new-west"), ("aa-two", "old-all")]
    assert found.parts[0].share == pytest.approx(0.5, abs=0.06) and not found.uncovered
    assert found.shares() == {"aa-two": pytest.approx(1.0)}
    for part in found.parts:  # each part is where the tiles of its own survey are, and the parts do not overlap
        assert part.geometry.difference(_footprints(part)).area < 1.0
    assert found.parts[0].geometry.intersection(found.parts[1].geometry).area < 1.0
    _shares_sum_to_one(found, both)
    east = _area((0.2, 0.05, 0.25, 0.15))  # only the older survey has tiles here
    older = cover(east, [two])
    assert [p.survey.id for p in older.parts] == ["old-all"] and not older.uncovered
    assert older.crs_rule == PROVIDER_CRS_RULE.format(provider="aa-two")  # not the UTM fallback
    assert grid_crs_for(east, [two]) == ("EPSG:32631", PROVIDER_CRS_RULE.format(provider="aa-two"))
    later = _provider(tmp_path, "bb-later", (0.0, 0.0, 0.3, 0.2), 20,  # same priority, an older latest survey
                      surveys=[_listed(tmp_path, "later-all", (0.0, 0.0, 0.3, 0.2), (2020, 2020))])
    assert [(p.provider.id, p.survey.id) for p in cover(east, [later, two]).parts] == [("aa-two", "old-all")]
    named = cover(both, [two], survey="new-west")  # a named survey: its gaps stay gaps
    assert [p.survey.id for p in named.parts] == ["new-west"]
    assert [u.cause for u in named.uncovered] == [f"{NO_TILE}aa-two"] and 0.4 < named.uncovered_share < 0.55
    _shares_sum_to_one(older, east)
    _shares_sum_to_one(named, both)
    pieces, warnings = split("both", both, [two])
    assert [(p.name, p.survey.id) for p in pieces] == [("both_aa-two_new-west", "new-west"),
                                                        ("both_aa-two_old-all", "old-all")]
    assert warnings == ["both crosses aa-two survey new-west and aa-two survey old-all: split into "
                        "both_aa-two_new-west and both_aa-two_old-all"]


def test_a_gap_of_every_survey_is_one_gap_and_the_grid_crs_sums_the_parts_of_a_provider(tmp_path: Path) -> None:
    ends = _provider(tmp_path, "aa-ends", (0.0, 0.0, 0.3, 0.2), 20, surveys=[
        _listed(tmp_path, "ends-east", (0.2, 0.0, 0.3, 0.2), (2017, 2017)),
        _listed(tmp_path, "ends-west", (0.0, 0.0, 0.1, 0.2), (2024, 2024))])
    strip = cover(_area((0.05, 0.05, 0.25, 0.15)), [ends])  # neither survey has a tile in the middle
    assert [p.survey.id for p in strip.parts] == ["ends-west", "ends-east"]
    assert [u.cause for u in strip.uncovered] == [f"{NO_TILE}aa-ends"] and 0.3 < strip.uncovered_share < 0.55
    _shares_sum_to_one(strip, _area((0.05, 0.05, 0.25, 0.15)))
    two = _provider(tmp_path, "aa-two", (0.0, 0.0, 0.3, 0.2), 20, surveys=[
        _listed(tmp_path, "old-all", (0.0, 0.0, 0.3, 0.2), (2017, 2017)),
        _listed(tmp_path, "new-west", (0.0, 0.0, 0.15, 0.2), (2024, 2024))])
    high = _provider(tmp_path, "zz-high", (0.0, 0.0, 0.11, 0.2), 30, grid_crs="EPSG:32630")  # its whole coverage
    found = cover(_area((0.0, 0.05, 0.25, 0.15)), [two, high])
    largest_part = max(found.parts, key=lambda part: part.share)
    assert largest_part.provider.id == "zz-high" and found.shares()["aa-two"] > largest_part.share
    assert found.crs == "EPSG:32631" and found.crs_rule == PROVIDER_CRS_RULE.format(provider="aa-two")
    _shares_sum_to_one(found, _area((0.0, 0.05, 0.25, 0.15)))


def test_a_place_only_an_older_shipped_survey_covers_goes_to_that_survey() -> None:
    """The north of Navarra has tiles of the 2017 survey and none of 2024: es-navarra 2017 serves it."""
    from structure_from_embeddings.data.plan import make_plan  # noqa: PLC0415

    providers = load_providers()
    navarra = find_provider(providers, "es-navarra")
    area = bbox_area(NAVARRA_2017_ONLY, "north")
    local = reproject(area.geometry, WGS84, navarra.crs)[0]
    assert not tiles_within(list_tiles(navarra, navarra.survey("2024")) or [], local)
    assert tiles_within(list_tiles(navarra, navarra.survey("2017")) or [], local)
    found = cover(area, providers)
    assert [(p.provider.id, p.survey.id) for p in found.parts] == [("es-navarra", "2017")]
    assert found.shares() == {"es-navarra": pytest.approx(1.0, abs=1e-6)} and found.uncovered_share < 1e-6
    assert found.crs == navarra.grid_crs == "EPSG:25830"
    _shares_sum_to_one(found, area)
    assert grid_crs_for(area, providers) == ("EPSG:25830", PROVIDER_CRS_RULE.format(provider="es-navarra"))
    pieces, warnings = split("north", area, providers)
    assert [(p.name, p.survey.id, p.crs) for p in pieces] == [("north", "2017", "EPSG:25830")] and warnings == []
    assert not [w for w in make_plan(area, providers).warnings if "lists no tile" in w]


def test_at_a_border_of_equal_priorities_a_place_goes_to_the_provider_whose_tiles_cover_it() -> None:
    """T6 at the Navarra/Euskadi border: nothing the tiles of es-navarra cover is uncovered or given to es-euskadi."""
    providers = load_providers()
    euskadi, navarra = find_provider(providers, "es-euskadi"), find_provider(providers, "es-navarra")
    assert euskadi.priority == navarra.priority
    area = bbox_area(ALTSASU, "altsasu")
    held = area.geometry.intersection(coverage_geometry(euskadi)).intersection(coverage_geometry(navarra))
    assert geodesic_km2(held) > 0.5  # km2 that both coverages hold (es-euskadi took them when ties went by id)
    found = cover(area, providers)
    assert found.crs == navarra.grid_crs == navarra.crs
    local = reproject(area.geometry, WGS84, navarra.crs)[0]
    latest = list_tiles(navarra, navarra.survey())
    assert latest is not None
    served = shapely.union_all([box(*t.bounds) for t in tiles_within(latest, local)]).intersection(local)
    assert served.area > 0.9 * local.area
    elsewhere = [p.geometry for p in found.parts if p.provider.id != navarra.id] + [u.geometry for u in found.uncovered]
    assert sum(g.intersection(served).area for g in elsewhere) < 100.0  # m2: none of the 3.6 km2 its tiles cover
    navarra_part = next(p for p in found.parts if p.provider.id == navarra.id)
    assert navarra_part.survey.id == "2024" and navarra_part.share > 0.9
    for part in found.parts:
        assert part.tiles and part.geometry.difference(_footprints(part)).area < 100.0
    _shares_sum_to_one(found, area)
    pieces, _warnings = split("altsasu", area, providers)
    assert {p.provider.id for p in pieces} == {navarra.id}


def test_a_piece_under_a_quarter_km2_is_dropped_with_a_warning(tmp_path: Path) -> None:
    left = _provider(tmp_path, "aa-left", (0.0, 0.0, 0.1, 1.0), 10)
    right = _provider(tmp_path, "bb-right", (0.1, 0.0, 1.0, 1.0), 10, grid_crs="EPSG:32631")
    area = _area((0.0985, 0.10, 0.12, 0.12))  # about 0.4 km2 in aa-left (1.5 x 2.2 km), the rest in bb-right
    pieces, warnings = split("edge", area, [left, right])
    assert {p.name for p in pieces} == {"edge_aa-left", "edge_bb-right"}
    assert warnings == ["edge crosses aa-left and bb-right: split into edge_aa-left and edge_bb-right"]
    tiny = _area((0.0995, 0.10, 0.12, 0.12))  # 0.06 km2 in aa-left: dropped
    pieces, warnings = split("tiny", tiny, [left, right])
    assert [p.name for p in pieces] == ["tiny_bb-right"]
    assert any(f"under {MIN_PIECE_KM2} km2: dropped" in w for w in warnings)
    outside = _area((-0.02, 0.1, 0.02, 0.12))  # half of it has no provider
    pieces, warnings = split("half", outside, [left])
    assert [p.name for p in pieces] == ["half"] and any("has no provider" in w for w in warnings)


def test_the_seams_between_footprints_read_from_headers_are_closed(tmp_path: Path) -> None:
    """Header bounds lie a little inside each tile: the seams between them are no gap that another provider takes."""
    pytest.importorskip("laspy")
    from structure_from_embeddings.catalog.local import add_local

    from .clouds import write_cloud

    for number in range(2):  # two 1 km tiles whose points stop 1 m short of each edge: a seam of 2 m between them
        write_cloud(tmp_path / "clouds" / f"t{number}.laz", -5999.0 + 1000.0 * number, 46001.0, size=998.0)
    add_local("seams", tmp_path / "clouds", tmp_path / "ws", log=lambda text: None)
    area = Area(box(-5990.0, 46010.0, -4010.0, 46990.0), "EPSG:3763", "", "area", 1, 0, 0)
    found = cover(area, load_providers(tmp_path / "ws"))
    assert [part.provider.id for part in found.parts] == ["local-seams"]
    assert found.parts[0].share == pytest.approx(1.0) and not found.uncovered
    _shares_sum_to_one(found, area)
