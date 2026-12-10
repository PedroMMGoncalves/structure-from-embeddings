"""Where a tile list puts its tiles: the ``tile.naming`` of each entry, in any naming (P1, T5, T7)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.catalog import indexes
from structure_from_embeddings.catalog.indexes import list_tiles
from structure_from_embeddings.catalog.naming import TileNaming, naming_from
from structure_from_embeddings.catalog.providers import load_providers, parse_entry, shipped_folder

# the tiles of each shipped list, every one of them placed by its entry's naming
SHIPPED_LISTS = {("es-catalunya", "v3"): 33_122, ("es-euskadi", "2017"): 33_498, ("es-navarra", "2017"): 13_162,
                 ("es-navarra", "2024"): 12_428}


def test_every_line_of_the_shipped_lists_lies_where_the_earlier_decoder_put_it() -> None:
    """The namings moved from code into the entries: not one footprint of the four shipped lists changes."""
    from structure_from_embeddings.catalog.tile_index import tile_bounds

    providers = {p.id: p for p in load_providers()}
    for (provider_id, survey_id), count in SHIPPED_LISTS.items():
        provider = providers[provider_id]
        survey = provider.survey(survey_id)
        lines = [line.strip() for line in provider.resolve(str(survey.index["url"])).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        tiles = list_tiles(provider, survey)
        assert tiles is not None and len(tiles) == len(lines) == count
        tile_km = float(provider.tile["size_m"][0]) / 1000.0
        assert [t.bounds for t in tiles] == [tile_bounds(line, tile_km) for line in lines], provider_id
    castilla = providers["es-castilla-leon"]  # its list is read online: names of both of its styles
    assert castilla.naming is not None
    for name in ("PNOA-2019-CYL-SW-232-4486-ORT-CLR-RGBI.laz", "PNOA_2018_CYL_SE_410-4520_ORT_CLR_RGBI"):
        assert castilla.naming.bounds("https://h/x/" + name, 2000.0, 2000.0) == tile_bounds(name, 2.0)
    assert castilla.naming.year("https://h/x/PNOA_2018_CYL_SE_410-4520_ORT_CLR_RGBI") == 2018


def test_the_registry_reads_no_naming_of_its_own() -> None:
    """The provider path places tiles by the entry alone: it imports nothing of the research decoder."""
    tree = ast.parse(Path(indexes.__file__).read_text(encoding="utf-8"))
    imported = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not [name for name in imported if "tile_index" in name]


@pytest.mark.parametrize(("pattern", "name", "corner"), [
    ("TILE_{x}_{y}.laz", "tile_650_6860.LAZ", (650.0, 6860.0)),  # case is ignored
    ("*_{x:3}{y:4}_*", "a_b_6506860_c.laz", (650.0, 6860.0)),  # fixed widths: the digits split where they say
    ("{x}-{y}.la[sz]", "650-6860.las", (650.0, 6860.0)),
    ("{x}-{y}.la[!z]", "650-6860.las", (650.0, 6860.0)),
    ("{year}_??_{x}_{y}.laz", "2021_NE_650_6860.laz", (650.0, 6860.0)),
])
def test_a_pattern_matches_the_whole_file_name_as_a_glob(pattern: str, name: str, corner: tuple[float, float]) -> None:
    naming = TileNaming(pattern, 1000.0, "lower-left")
    left, bottom, right, top = naming.bounds("https://h/a/" + name, 1000.0, 500.0) or (0, 0, 0, 0)
    assert (left / 1000.0, bottom / 1000.0) == corner and (right - left, top - bottom) == (1000.0, 500.0)


def test_unit_corner_offset_and_year_place_the_tile() -> None:
    upper = TileNaming("*[-_]{x:3}[-_]{y:4}[-_]*", 1000.0, "upper-left")
    assert upper.bounds("las_536_4713_x.laz", 1000.0, 1000.0) == (536_000.0, 4_712_000.0, 537_000.0, 4_713_000.0)
    assert upper.bounds("las_5360_4713_x.laz", 1000.0, 1000.0) is None  # {x:3} is three digits
    shifted = TileNaming("x{x:3}{y:3}.laz", 1000.0, "lower-left", (0.0, 4_000_000.0))
    assert shifted.bounds("X259514.laz", 1000.0, 1000.0) == (259_000.0, 4_514_000.0, 260_000.0, 4_515_000.0)
    metres = TileNaming("{y}_{x}.laz", 1.0, "lower-left")  # the order of the placeholders is the name's
    assert metres.bounds("6860250_650125.laz", 250.0, 250.0) == (650_125.0, 6_860_250.0, 650_375.0, 6_860_500.0)
    dated = TileNaming("{x}_{y}_{year}.laz", 1000.0, "lower-left")
    assert dated.year("https://h/LIDAR_2017_X/650_6860_2021.laz") == 2021  # its {year}, not the folder's
    plain = TileNaming("{x}_{y}.laz", 1000.0, "lower-left")
    assert plain.year("https://h/LIDAR_2017_X/037/650_6860.laz") == 2017 and plain.year("https://h/a/650_6860.laz") is None
    assert plain.year("https://h/a/flight_2019_650_6860.laz") == 2019


@pytest.mark.parametrize(("naming", "message"), [
    ("as listed", "must say where the file name of a tile puts its corner"),
    ({"pattern": "TILE_{x}.laz", "unit_m": 1000, "corner": "lower-left"}, r"lacks \{y\}"),
    ({"pattern": "TILE_{x}_{y}_{z}.laz", "unit_m": 1000, "corner": "lower-left"}, "unknown placeholder"),
    ({"pattern": "{x}_{x}_{y}", "unit_m": 1000, "corner": "lower-left"}, r"names \{x\} twice"),
    ({"pattern": "{x}_{y}_[", "unit_m": 1000, "corner": "lower-left"}, "without a set"),
    ({"pattern": "{x}_{y}", "unit_m": 0, "corner": "lower-left"}, "unit_m must be the metres"),
    ({"pattern": "{x}_{y}", "unit_m": 1000, "corner": "centre"}, "corner must be one of lower-left, upper-left"),
    ({"pattern": "{x}_{y}", "unit_m": 1000, "corner": "lower-left", "offset_m": [1]}, "offset_m must be"),
    ({"pattern": "{x}_{y}", "unit_m": 1000}, "lacks corner"),
    ({"pattern": "{x}_{y}", "unit_m": 1000, "corner": "lower-left", "unit": "km"}, "unknown keys unit"),
])
def test_an_entry_whose_tile_list_cannot_be_placed_is_refused_on_load(naming: object, message: str) -> None:
    raw = yaml.safe_load((shipped_folder() / "es-navarra.yaml").read_text(encoding="utf-8"))
    raw["tile"] = {"size_m": [1000, 1000], "naming": naming}
    with pytest.raises(ConfigError, match=rf"tile\.naming .*{message}"):
        parse_entry(raw, "xx-test.yaml")


def test_text_stays_allowed_where_the_index_gives_footprints_and_a_list_needs_a_size() -> None:
    dgt = parse_entry(yaml.safe_load((shipped_folder() / "pt-dgt.yaml").read_text(encoding="utf-8")), "x.yaml")
    assert dgt.tile["naming"] == "as served" and dgt.naming is None  # a STAC index gives each footprint
    raw = yaml.safe_load((shipped_folder() / "es-navarra.yaml").read_text(encoding="utf-8"))
    del raw["tile"]["size_m"]
    with pytest.raises(ConfigError, match=r"tile\.size_m is needed by the tile list of survey 2017"):
        parse_entry(raw, "xx-test.yaml")
    assert naming_from({"pattern": "{x}_{y}", "unit_m": 1, "corner": "upper-left"}).offset_m == (0.0, 0.0)


def _user_entry(workspace: Path, naming: object, lines: list[str], *, year_from: str = "survey",
                years: tuple[int, int] = (2022, 2022)) -> None:
    """A user entry in another country's naming: Lambert-93 tiles of 1 km named by their lower-left corner in km."""
    folder = workspace / "providers"
    (folder / "indexes").mkdir(parents=True, exist_ok=True)
    (folder / "indexes" / "new.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    entry = {
        "schema": 1, "id": "xx-new", "name": "A survey named another way", "country": "XX", "priority": 30,
        "verified": False, "coverage": "from-index", "access": {"type": "direct", "test": "head"},
        "crs": "EPSG:2154", "grid_crs": "EPSG:2154", "format": "laz",
        "classification": {"ground": [2], "exclude": [7]}, "year_from": year_from,
        "surveys": [{"id": "s1", "years": list(years), "index": {"kind": "file", "url": "indexes/new.txt"}}],
        "tile": {"size_m": [1000, 1000], "naming": naming}, "licence": {"name": "test data"},
    }
    (folder / "xx-new.yaml").write_text(yaml.safe_dump(entry), encoding="utf-8")


def test_a_user_tile_list_in_another_naming_is_placed_by_its_entry(tmp_path: Path) -> None:
    pytest.importorskip("pyproj")
    from shapely.geometry import box

    from structure_from_embeddings.catalog.coverage import WGS84, bbox_area, cover
    from structure_from_embeddings.data.plan import make_plan
    from structure_from_embeddings.geo.area import reproject

    lines = [f"https://lidar.example/dalles/TILE_{x:04d}_{y:04d}.laz" for x in range(650, 670)
             for y in range(6860, 6875)]
    _user_entry(tmp_path, {"pattern": "TILE_{x}_{y}.laz", "unit_m": 1000, "corner": "lower-left"}, lines)
    providers = load_providers(tmp_path)
    mine = next(p for p in providers if p.id == "xx-new")
    tiles = list_tiles(mine, mine.survey())
    assert tiles is not None and len(tiles) == 300
    assert tiles[0].bounds == (650_000.0, 6_860_000.0, 651_000.0, 6_861_000.0) and tiles[0].year == 2022
    inner = reproject(box(652_500.0, 6_862_500.0, 664_500.0, 6_872_500.0), "EPSG:2154", WGS84)[0].bounds
    area = bbox_area(inner, "inner")
    found = cover(area, providers)
    assert found.shares() == {"xx-new": pytest.approx(1.0, abs=1e-6)} and not found.uncovered
    assert found.crs == "EPSG:2154"
    assert not [w for w in make_plan(area, providers).warnings if "lists no tile" in w]


def test_a_list_without_extensions_dates_each_tile_by_the_name_as_listed(tmp_path: Path) -> None:
    """The pattern matches a line as listed, so its {year} is read there, not on the source the extension joins."""
    lines = ["https://lidar.example/d/20216506860", "https://lidar.example/d/20226516860"]
    _user_entry(tmp_path, {"pattern": "{year}{x:3}{y:4}", "unit_m": 1000, "corner": "lower-left"}, lines,
                year_from="index", years=(2021, 2022))
    mine = next(p for p in load_providers(tmp_path) if p.id == "xx-new")
    tiles = list_tiles(mine, mine.survey())
    assert tiles is not None
    assert [(t.bounds[:2], t.year, t.name, t.source) for t in tiles] == [
        ((650_000.0, 6_860_000.0), 2021, "20216506860.laz", "https://lidar.example/d/20216506860.laz"),
        ((651_000.0, 6_860_000.0), 2022, "20226516860.laz", "https://lidar.example/d/20226516860.laz")]
    # without {year}: the year between separators of the file name with its extension, before the folder's
    _user_entry(tmp_path, {"pattern": "{x}_{y}_*", "unit_m": 1000, "corner": "lower-left"},
                ["https://lidar.example/LIDAR_2017_X/650_6860_2021"], year_from="index", years=(2017, 2022))
    mine = next(p for p in load_providers(tmp_path) if p.id == "xx-new")
    assert [(t.year, t.source) for t in list_tiles(mine, mine.survey()) or []] == [
        (2021, "https://lidar.example/LIDAR_2017_X/650_6860_2021.laz")]


def test_a_list_of_which_no_line_matches_the_naming_is_refused(tmp_path: Path) -> None:
    lines = ["https://lidar.example/dalles/LHD_0650_6860.laz", "https://lidar.example/dalles/LHD_0651_6860.laz"]
    _user_entry(tmp_path, {"pattern": "TILE_{x}_{y}.laz", "unit_m": 1000, "corner": "lower-left"}, lines)
    mine = next(p for p in load_providers(tmp_path) if p.id == "xx-new")
    with pytest.raises(ConfigError, match=r"xx-new: no line of the tile list of survey s1 \(indexes/new\.txt\) "
                                          r"matches tile\.naming 'TILE_\{x\}_\{y\}\.laz'; its first line: "
                                          r"'https://lidar\.example/dalles/LHD_0650_6860\.laz'"):
        list_tiles(mine, mine.survey())
    _user_entry(tmp_path, "TILE_{x_km}_{y_km}.laz", lines)  # a naming in words: refused when the entry loads
    with pytest.raises(ConfigError, match=r"xx-new\.yaml: tile\.naming must say where the file name"):
        load_providers(tmp_path)
