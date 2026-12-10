"""Local point clouds: headers, the local entry and its footprints, its tiles, and its priority (T6, T7 in part)."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pytest

pytest.importorskip("laspy")
pytest.importorskip("pyogrio")

from structure_from_embeddings.base.errors import ConfigError  # noqa: E402
from structure_from_embeddings.catalog.coverage import bbox_area, cover  # noqa: E402
from structure_from_embeddings.catalog.indexes import list_tiles, readable_offline, tiles_within  # noqa: E402
from structure_from_embeddings.catalog.local import add_local, point_cloud_files  # noqa: E402
from structure_from_embeddings.catalog.providers import find_provider, load_providers  # noqa: E402
from structure_from_embeddings.lidar.headers import (  # noqa: E402
    GPS_ADJUSTED,
    GPS_NONE,
    GPS_WEEK,
    gps_year,
    read_header,
    sample_date,
)

from .clouds import write_cloud  # noqa: E402

# a 3 x 1 km strip of EPSG:3763 near Lousa, inside mainland Portugal
X0, Y0 = -6000.0, 46000.0


def _folder(tmp_path: Path, **options) -> Path:
    folder = tmp_path / "clouds"
    write_cloud(folder / "a.las", X0, Y0, **options)
    write_cloud(folder / "b.laz", X0 + 1000.0, Y0, **options)
    write_cloud(folder / "sub" / "c.las", X0 + 2000.0, Y0, **options)
    return folder


def _digests(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_the_header_gives_bounds_crs_and_the_kind_of_gps_time(tmp_path: Path) -> None:
    adjusted = read_header(write_cloud(tmp_path / "a.las", 100.0, 200.0, size=500.0))
    assert adjusted.bounds == (100.0, 200.0, 600.0, 700.0) and adjusted.points == 400
    assert (adjusted.crs, adjusted.crs_kind, adjusted.gps_time, adjusted.format) == (
        "EPSG:3763", "projected", GPS_ADJUSTED, "las")
    assert sample_date(adjusted.path) == dt.date(2023, 6, 15)
    week = read_header(write_cloud(tmp_path / "w.laz", 0.0, 0.0, gps="week"))
    assert week.gps_time == GPS_WEEK and week.format == "laz" and sample_date(week.path) is None
    assert read_header(write_cloud(tmp_path / "n.las", 0.0, 0.0, gps="none", crs=None)).gps_time == GPS_NONE
    assert read_header(tmp_path / "n.las").crs_kind == "none"
    geographic = read_header(write_cloud(tmp_path / "g.las", -8.0, 40.0, size=0.01, crs=4326))
    assert geographic.crs_kind == "geographic"
    (tmp_path / "bad.las").write_bytes(b"not a point cloud")
    with pytest.raises(Exception, match="not a readable LAS/LAZ file"):
        read_header(tmp_path / "bad.las")


def test_the_gps_year_moved_with_its_meaning() -> None:
    import numpy as np

    from structure_from_embeddings.data import sampling

    adjusted = np.array([3.04e8, 3.05e8, 3.06e8])  # adjusted standard seconds in 2021
    assert gps_year(adjusted) == sampling.gps_year(adjusted) == 2021


def test_a_folder_becomes_a_local_entry_with_one_footprint_per_file(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    before = _digests(folder)
    workspace = tmp_path / "ws"
    assert [p.name for p in point_cloud_files(folder, False)] == ["a.las", "b.laz"]
    added = add_local("lousa-test", folder, workspace, recursive=True)
    assert (added.files, added.crs, added.years, added.km2) == (3, "EPSG:3763", (2023, 2023), pytest.approx(3.0))
    assert added.entry == workspace / "providers" / "local-lousa-test.yaml"
    assert added.index == workspace / "providers" / "local-lousa-test_index.gpkg"
    assert sorted(p.name for p in (workspace / "providers").iterdir()) == [
        "local-lousa-test.yaml", "local-lousa-test_index.gpkg"]  # no part file left
    provider = find_provider(load_providers(workspace), "local-lousa-test")
    assert provider.local and provider.priority == 100 and provider.coverage == "from-index"
    assert provider.year_from == "gps-time" and provider.licence == {"name": "user data"}
    assert provider.classification["ground"] == (2,) and provider.classification["exclude"] == (7, 18)
    survey = provider.survey()
    assert survey.kind == "folder" and readable_offline(survey)
    tiles = list_tiles(provider, survey)
    assert [t.name for t in tiles] == ["a.las", "b.laz", "sub/c.las"]
    assert tiles[2].source == str(folder / "sub" / "c.las") and tiles[2].bounds == (X0 + 2000, Y0, X0 + 3000, Y0 + 1000)
    assert {t.year for t in tiles} == {2023} and tiles[0].date == "2023-06-15" and tiles[0].bytes > 0
    from shapely.geometry import box

    assert [t.name for t in tiles_within(tiles, box(X0 + 1500, Y0 + 100, X0 + 1600, Y0 + 200))] == ["b.laz"]
    assert tiles_within(tiles, box(X0 + 1000, Y0 + 1000, X0 + 1100, Y0 + 1100)) == []  # touching is not inside
    assert _digests(folder) == before  # the files are read in place, never changed


def test_the_local_entry_wins_where_it_overlaps_a_shipped_provider(tmp_path: Path) -> None:
    add_local("lousa-test", _folder(tmp_path), tmp_path / "ws", recursive=True)
    providers = load_providers(tmp_path / "ws")
    from structure_from_embeddings.geo.area import reproject

    footprints = reproject(__import__("shapely").geometry.box(X0 - 1000, Y0 - 1000, X0 + 4000, Y0 + 2000),
                           "EPSG:3763", "EPSG:4326")[0]
    found = cover(bbox_area(footprints.bounds), providers)
    shares = found.shares()
    assert set(shares) == {"local-lousa-test", "pt-dgt"} and shares["local-lousa-test"] == pytest.approx(0.2, abs=0.03)
    assert found.crs == "EPSG:3763"  # pt-dgt has the largest share here
    inside = reproject(__import__("shapely").geometry.box(X0 + 100, Y0 + 100, X0 + 2900, Y0 + 900),
                       "EPSG:3763", "EPSG:4326")[0]
    assert cover(bbox_area(inside.bounds), providers).shares() == {"local-lousa-test": pytest.approx(1.0, abs=0.01)}


def test_refusals_name_what_to_give(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ConfigError, match="No LAS/LAZ file in"):
        add_local("empty", empty, workspace)
    with pytest.raises(ConfigError, match="must be 3 to 40"):
        add_local("Bad_Name", empty, workspace)
    no_crs = _folder(tmp_path / "1", crs=None)
    with pytest.raises(ConfigError, match="Files have no coordinate system: give one"):
        add_local("no-crs", no_crs, workspace, recursive=True)
    given = add_local("given-crs", no_crs, workspace, recursive=True, crs="EPSG:3763")
    assert given.crs == "EPSG:3763"
    with pytest.raises(ConfigError, match="projected"):
        add_local("degrees", no_crs, workspace, crs="EPSG:4326")
    geographic = tmp_path / "2"
    write_cloud(geographic / "g.las", -8.0, 40.0, size=0.01, crs=4326)
    with pytest.raises(ConfigError, match="g.las is geographic: point clouds must be projected in metres"):
        add_local("geographic", geographic, workspace)
    week = _folder(tmp_path / "3", gps="week")
    with pytest.raises(ConfigError, match="GPS time is week time .* give the year"):
        add_local("week", week, workspace, recursive=True)
    dated = add_local("week", week, workspace, recursive=True, year=2019)
    assert dated.years == (2019, 2019) and dated.provider.year_from == "survey"
    mixed = tmp_path / "4"
    write_cloud(mixed / "a.las", X0, Y0)
    write_cloud(mixed / "b.las", 500_000.0, 4_500_000.0, crs=25830)
    with pytest.raises(ConfigError, match="2 coordinate systems"):
        add_local("mixed", mixed, workspace)
    with pytest.raises(ConfigError, match="ground and excluded"):
        add_local("classes", week, workspace, year=2019, ground=(2,), exclude=(2, 7))


def test_a_name_with_a_hyphen_at_an_end_is_refused_before_any_file_is_read(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """local-NAME must be a provider id, and a name starting with '-' would be read as an option."""
    from structure_from_embeddings.catalog import local
    from structure_from_embeddings.catalog.providers import ID_PATTERN

    folder = _folder(tmp_path)

    def unread(path: Path) -> None:
        raise AssertionError(f"{path} was read")

    monkeypatch.setattr(local, "read_header", unread)
    for wrong in ("abc-", "-abc", "---", "ab", "a" * 41, "Bad_Name"):
        with pytest.raises(ConfigError, match="must be 3 to 40 .* start and end with a letter or digit"):
            add_local(wrong, folder, tmp_path / "ws", recursive=True)
    assert not (tmp_path / "ws").exists()
    for right in ("abc", "a-b", "a--b", "x" * 40, "2024-lidar"):
        assert local.check_name(right) == right and ID_PATTERN.match(local.local_id(right)), right


def test_a_name_in_use_needs_force_and_overlaps_are_reported(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    folder = _folder(tmp_path)
    add_local("lousa-test", folder, workspace)
    with pytest.raises(ConfigError, match="exists .* or give --force to replace it"):
        add_local("lousa-test", folder, workspace)
    write_cloud(folder / "a_copy.las", X0 + 50.0, Y0)  # 95% over a.las: a duplicate flight
    replaced = add_local("lousa-test", folder, workspace, force=True)
    assert replaced.files == 3 and replaced.warnings == ("2 files overlap others by more than 10%: duplicate flights?",)
    assert len(list_tiles(replaced.provider, replaced.provider.survey())) == 3
