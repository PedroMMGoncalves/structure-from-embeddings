"""The provider registry: the schema, the shipped entries and the worked examples, user entries (T6)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.catalog.providers import (
    LOCAL_PRIORITY,
    entry_files,
    find_provider,
    load_providers,
    parse_entry,
    read_entry,
    shipped_folder,
)
from structure_from_embeddings.data.regions import INDEX_REGIONS

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs" / "examples" / "providers"


def _raw(name: str) -> dict:
    return yaml.safe_load((shipped_folder() / f"{name}.yaml").read_text(encoding="utf-8"))


def test_every_shipped_entry_and_both_worked_examples_validate() -> None:
    shipped = [read_entry(path) for path in entry_files(shipped_folder())]
    ids = [provider.id for provider in shipped]
    assert len(set(ids)) == len(ids)
    assert set(ids) == {"pt-dgt", "es-castilla-leon", "es-catalunya", "es-euskadi", "es-navarra"}
    assert all(provider.verified is None and not provider.example for provider in shipped)  # none checked online yet
    examples = [read_entry(path) for path in entry_files(EXAMPLES)]
    assert {p.id for p in examples} == {"fr-ign-lidarhd", "nl-ahn"} and all(p.example for p in examples)
    assert {p.surveys[0].kind for p in examples} == {"wfs", "template"}
    for path in entry_files(EXAMPLES):
        assert path.read_text(encoding="utf-8").startswith("# EXAMPLE, NOT SHIPPED, ENDPOINTS TO BE VERIFIED")
    loaded = load_providers()
    assert [p.id for p in loaded] == sorted(ids, key=lambda i: (-read_entry(shipped_folder() / f"{i}.yaml").priority, i))
    assert not {p.id for p in loaded} & {p.id for p in examples}  # the examples are never loaded


def test_the_shipped_entries_carry_what_the_package_already_reads() -> None:
    dgt = find_provider(load_providers(), "pt-dgt")
    assert (dgt.country, dgt.crs, dgt.grid_crs, dgt.access["type"], dgt.access["account"]) == (
        "PT", "EPSG:3763", "EPSG:3763", "account", "pt-dgt")
    assert dgt.survey().kind == "stac" and dgt.survey().years == (2024, 2025)
    from structure_from_embeddings.catalog.dgt import DGT_CDD_SEARCH

    assert dgt.survey().index["url"] == DGT_CDD_SEARCH
    assert (dgt.access["login"], dgt.access["legacy"]) == ("dgt-cdd", "dgt")  # the CDD login; the old [dgt] table
    navarra = find_provider(load_providers(), "es-navarra")
    assert navarra.survey().id == "2024" and navarra.survey("2017").years == (2017, 2017)
    with pytest.raises(ConfigError, match="no survey '2030'"):
        navarra.survey("2030")
    assert all(p.priority > dgt.priority for p in load_providers() if p.country == "ES")  # regional over national


@pytest.mark.parametrize("region", [name for name, entry in INDEX_REGIONS.items() if "index" in entry])
def test_each_listed_region_has_an_entry_that_follows_index_regions(region: str) -> None:
    facts = INDEX_REGIONS[region]
    provider = find_provider(load_providers(), f"es-{region}")
    assert provider.crs == provider.grid_crs == facts["crs"]
    assert provider.tile["size_m"] == [float(facts["tile_km"]) * 1000] * 2
    assert provider.min_returns == facts["min_returns"]
    index = str(facts["index"])
    urls = [str(survey.index["url"]) for survey in provider.surveys]
    if index.startswith("http"):
        assert index in urls and provider.survey().index.get("check_served") == facts["check_served"]
    else:  # a list of the repository: the entry ships the same bytes
        shipped = provider.resolve(next(url for url in urls if Path(url).name == Path(index).name))
        assert shipped.read_bytes() == (ROOT / index).read_bytes()
    assert ("year_from_points" in facts) == (provider.year_from == "gps-time")


def test_local_folders_of_index_regions_are_not_shipped() -> None:
    """The island folders of INDEX_REGIONS are files on one machine: tool 1.3 makes local entries of them."""
    local = [name for name, entry in INDEX_REGIONS.items() if "local_dir" in entry]
    assert local and not {f"es-{name}" for name in local} & {p.id for p in load_providers()}


@pytest.mark.parametrize(("change", "message"), [
    ({"colour": "red"}, "unknown keys colour"),
    ({"schema": 2}, "schema must be 1"),
    ({"id": "PT_DGT"}, "id 'PT_DGT' does not match"),
    ({"priority": "high"}, "priority must be a whole number"),
    ({"verified": "yesterday"}, "verified must be false or the date"),
    ({"region": "ES-NC"}, "not a region of the country PT"),
    ({"crs": "3763"}, "crs '3763' does not match"),
    ({"format": "e57"}, "format must be one of"),
    ({"coverage": "coverage/pt.shp"}, "coverage must be from-index or a GeoJSON"),
    ({"classification": {"ground": [2], "exclude": [2, 7]}}, "as ground and as excluded"),
    ({"classification": {"ground": [2], "vegetation": [1, 2]}}, r"classes \[2\] as ground and as vegetation"),
    ({"classification": {"ground": [2], "vegetation": [1], "exclude": [1, 7]}}, "as vegetation and as excluded"),
    ({"classification": {"ground": [2], "vegetation": []}}, "classification.vegetation must be a list of classes"),
    ({"classification": {"ground": [2], "canopy": [1]}}, "classification has unknown keys canopy"),
    ({"surveys": []}, "surveys must be a list of one survey or more"),
    ({"surveys": [{"id": "a", "years": [2025, 2024], "index": {"kind": "file", "url": "x.txt"}}]}, "must be \\[first"),
    ({"surveys": [{"id": "a", "years": [2024, 2024], "index": {"kind": "stac", "url": "x"}}]}, "needs collection"),
    ({"surveys": [{"id": "a", "years": [2024, 2024], "index": {"kind": "ftp"}}]}, "kind must be one of"),
    ({"access": {"type": "account", "test": "head"}}, "access.account must be text"),
    ({"access": {"type": "account", "account": "pt-dgt", "test": "login-search"}}, "access.login must be text"),
    ({"access": {"type": "direct", "test": "head", "legacy": "Old Table"}}, "access.legacy 'Old Table' does not"),
    ({"access": {"type": "direct", "test": "head", "password": "x"}}, "access has unknown keys password"),
    ({"bytes_per_km2": -1}, "must be a positive number"),
    ({"licence": {"url": "x"}}, "licence.name must be text"),
])
def test_a_wrong_entry_is_refused_naming_the_key(change: dict, message: str) -> None:
    raw = {**_raw("pt-dgt"), **change}
    with pytest.raises(ConfigError, match=message):
        parse_entry(raw, "pt-test.yaml")


def test_an_entry_names_its_vegetation_classes_or_takes_the_asprs_ones() -> None:
    """A survey that puts its vegetation in another class says so in its entry; the gridding rule reads it."""
    from structure_from_embeddings.lidar.blocks import ClassRule

    raw = {**_raw("pt-dgt"), "classification": {"ground": [2], "vegetation": [1], "exclude": [7, 18]}}
    named = parse_entry(raw, "nl-test.yaml").classification
    assert named["vegetation"] == (1,) and ClassRule.from_entry(named).kept == (1, 2)
    plain = parse_entry(_raw("pt-dgt"), "pt-test.yaml").classification
    assert "vegetation" not in plain and ClassRule.from_entry(plain).kept == (2, 3, 4, 5)
    assert read_entry(EXAMPLES / "nl-ahn.yaml").classification["vegetation"] == (1,)


def test_a_missing_key_and_the_keys_a_local_entry_may_leave_out() -> None:
    raw = _raw("pt-dgt")
    del raw["licence"]
    with pytest.raises(ConfigError, match="lacks licence"):
        parse_entry(raw, "x.yaml")
    raw = _raw("pt-dgt")
    del raw["tile"]
    with pytest.raises(ConfigError, match="only a local entry may leave it out"):
        parse_entry(raw, "x.yaml")
    local = {key: value for key, value in _raw("pt-dgt").items() if key not in ("country", "tile")}
    local.update(access={"type": "local", "test": "folder"}, coverage="from-index",
                 surveys=[{"id": "local", "years": [2023, 2023],
                           "index": {"kind": "folder", "path": "D:/x", "tiles": "x_index.gpkg"}}])
    assert parse_entry(local, "x.yaml").local
    assert parse_entry({**_raw("pt-dgt"), "verified": "2026-11-20"}, "x.yaml").verified == "2026-11-20"
    assert parse_entry({**_raw("es-navarra"), "bytes_per_km2": "[measure]"}, "x.yaml").bytes_per_km2 is None


def _user_entry(workspace: Path, name: str, raw: dict) -> Path:
    folder = workspace / "providers"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _coverage(workspace: Path) -> str:
    target = workspace / "providers" / "coverage" / "square.geojson"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}',
                      encoding="utf-8")
    return "coverage/square.geojson"


def test_user_entries_join_the_shipped_ones_and_replace_them_only_when_they_say_so(tmp_path: Path) -> None:
    mine = {**copy.deepcopy(_raw("pt-dgt")), "id": "xx-mine", "country": "XX", "priority": 50,
            "coverage": _coverage(tmp_path)}
    _user_entry(tmp_path, "xx-mine", mine)
    loaded = load_providers(tmp_path)
    assert [p.id for p in loaded][0] == "xx-mine" and find_provider(loaded, "xx-mine").origin == "user"
    assert "pt-dgt" in {p.id for p in loaded}
    clash = _user_entry(tmp_path, "pt-dgt-copy", {**mine, "id": "pt-dgt"})
    with pytest.raises(ConfigError, match="add `replaces: pt-dgt`"):
        load_providers(tmp_path)
    _user_entry(tmp_path, "pt-dgt-copy", {**mine, "id": "pt-dgt", "replaces": "pt-dgt"})
    replaced = find_provider(load_providers(tmp_path), "pt-dgt")
    assert replaced.origin == "user" and replaced.priority == 50
    clash.unlink()
    _user_entry(tmp_path, "other", {**mine, "id": "xx-other", "replaces": "xx-nowhere"})
    with pytest.raises(ConfigError, match="not a shipped provider"):
        load_providers(tmp_path)
    _user_entry(tmp_path, "other", {**mine})
    with pytest.raises(ConfigError, match="two provider entries have the id xx-mine"):
        load_providers(tmp_path)
    _user_entry(tmp_path, "other", {**mine, "id": "xx-other", "example": True})
    with pytest.raises(ConfigError, match="worked example"):
        load_providers(tmp_path)
    _user_entry(tmp_path, "other", {**mine, "id": "xx-other", "coverage": "coverage/none.geojson"})
    with pytest.raises(ConfigError, match="coverage file .* not found"):
        load_providers(tmp_path)
    (tmp_path / "providers" / "other.yaml").write_text("id: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot be read"):
        load_providers(tmp_path)


def test_a_local_entry_has_the_highest_priority() -> None:
    assert max(p.priority for p in load_providers()) < LOCAL_PRIORITY
