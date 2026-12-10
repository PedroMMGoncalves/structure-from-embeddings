"""The index readers that make a request (T7): one STAC search in two pages, one tile list by URL, the cache.

The answers are recorded in the tests; no request leaves the process.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from structure_from_embeddings.base.errors import Cancelled, ConfigError, DataError
from structure_from_embeddings.catalog.indexes import (
    CACHE_DAYS,
    cache_file,
    find_tiles,
    index_cache,
    list_tiles,
    request,
    stac_tiles,
)
from structure_from_embeddings.catalog.providers import (
    find_provider,
    load_providers,
    parse_entry,
    shipped_folder,
)

pytest.importorskip("pyproj")

DAY = 86400.0
NOW = 1_800_000_000.0
SHA = "ab" * 32
# one STAC page as a search answers it: an item with its native box, one with only the WGS84 box, one revised
# tile in two revisions, one item without a point-cloud asset; and the link to the second page
PAGE_1 = {
    "type": "FeatureCollection",
    "features": [
        {"id": "LAZ_A", "bbox": [-8.21, 40.10, -8.19, 40.12],
         "properties": {"datetime": "2024-06-15T11:00:00Z", "proj:epsg": 3763,
                        "proj:bbox": [-6500.0, 48000.0, -4900.0, 50100.0]},
         "assets": {"laz": {"href": "https://stac.example/LAZ_A.laz?token=1", "type": "application/vnd.laszip",
                            "file:size": 12345, "file:checksum": "1220" + SHA}}},
        {"id": "LAZ_B", "bbox": [-8.19, 40.10, -8.17, 40.12],
         "properties": {"datetime": "2025-02-01T10:00:00Z"},
         "assets": {"data": {"href": "https://stac.example/LAZ_B.laz"}}},
        {"id": "LAZ_C", "bbox": [-8.21, 40.08, -8.19, 40.10], "properties": {"datetime": "2024-07-01T00:00:00Z"},
         "assets": {"laz": {"href": "https://stac.example/LAZ_C.laz", "type": "application/vnd.laszip"}}},
        {"id": "MDT_A", "bbox": [-8.21, 40.10, -8.19, 40.12], "properties": {"datetime": "2024-06-15T11:00:00Z"},
         "assets": {"tif": {"href": "https://stac.example/MDT_A.tif", "type": "image/tiff"}}},
    ],
    "links": [{"rel": "next", "href": "https://stac.example/search", "method": "POST", "merge": True,
               "body": {"token": "page2"}}],
}
PAGE_2 = {
    "type": "FeatureCollection",
    "features": [
        {"id": "LAZ_C_v2", "bbox": [-8.21, 40.08, -8.19, 40.10], "properties": {"datetime": "2024-07-02T00:00:00Z"},
         "assets": {"laz": {"href": "https://stac.example/LAZ_C_v2.laz", "type": "application/vnd.laszip"}}},
    ],
    "links": [{"rel": "self", "href": "https://stac.example/search"}],
}
TILE_LIST = "\n".join([
    "https://files.example/lidar/PNOA_2019_CYL_SW_200-4622_ORT-CLR-RGBI",  # no extension: the format is added
    "https://files.example/lidar/PNOA_2020_CYL_SW_202-4622_ORT-CLR-RGBI.laz",
    "https://files.example/lidar/PNOA_2021_CYL_SW_260-4700_ORT-CLR-RGBI.laz",  # far from the box
    "a line that names no tile",
])


class Answer:
    def __init__(self, status: int = 200, payload: Any = None, text: str = "", headers: dict | None = None) -> None:
        self.status_code, self._payload, self.text = status, payload, text
        self.headers = headers or {}
        self.closed = False

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON")
        return copy.deepcopy(self._payload)

    def close(self) -> None:
        self.closed = True


class Recorded:
    """A session that gives recorded answers in order and keeps each request."""

    def __init__(self, *answers: Answer | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str, Any]] = []

    def _next(self, method: str, url: str, body: Any) -> Answer:
        self.calls.append((method, url, copy.deepcopy(body)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def post(self, url: str, json: Any = None, timeout: float | None = None) -> Answer:  # noqa: ARG002
        return self._next("POST", url, json)

    def get(self, url: str, timeout: float | None = None) -> Answer:  # noqa: ARG002
        return self._next("GET", url, None)


def _entry(name: str, **change: Any) -> Any:
    raw = yaml.safe_load((shipped_folder() / f"{name}.yaml").read_text(encoding="utf-8"))
    raw.update(change)
    return parse_entry(raw, shipped_folder() / f"{name}.yaml")


def _stac() -> Any:
    raw = yaml.safe_load((shipped_folder() / "pt-dgt.yaml").read_text(encoding="utf-8"))
    raw["surveys"][0]["index"]["url"] = "https://stac.example/search"
    raw["surveys"][0]["index"]["page_limit"] = 4
    return parse_entry(raw, shipped_folder() / "pt-dgt.yaml")


BOX = (-8.22, 40.07, -8.16, 40.13)


def test_a_stac_search_reads_every_page_by_the_fields_of_the_entry() -> None:
    provider = _stac()
    session = Recorded(Answer(payload=PAGE_1), Answer(payload=PAGE_2))
    tiles = stac_tiles(provider, provider.survey(), BOX, session)
    assert [call[:2] for call in session.calls] == [("POST", "https://stac.example/search")] * 2
    assert session.calls[0][2] == {"bbox": list(BOX), "limit": 4, "collections": ["LAZ"]}
    assert session.calls[1][2] == {**session.calls[0][2], "token": "page2"}  # the next link's body, merged
    by_name = {tile.name: tile for tile in tiles}
    assert set(by_name) == {"LAZ_A", "LAZ_B", "LAZ_C_v2"}  # no tif; the older revision of C is dropped
    first = by_name["LAZ_A"]
    assert first.bounds == (-6500.0, 48000.0, -4900.0, 50100.0)  # the native box of the item
    assert (first.source, first.bytes, first.sha256, first.year, first.date) == (
        "https://stac.example/LAZ_A.laz?token=1", 12345, SHA, 2024, "2024-06-15")
    second = by_name["LAZ_B"]  # the asset found by its href; the box moved from WGS84 into EPSG:3763
    assert second.year == 2025 and second.bytes is None and second.sha256 is None
    from pyproj import Transformer

    west, south = Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True).transform(-8.19, 40.10)
    assert abs(second.bounds[0] - west) < 50 and abs(second.bounds[1] - south) < 50 < second.bounds[2] - west


def test_a_stac_box_in_degrees_lands_on_the_tile_grid_the_entry_declares() -> None:
    """The DGT items give only a WGS84 box: reprojected, it is a metre or so wider than its 1 km tile, so a landscape
    on the tile lines would meet the eight tiles around it. A box this close to a tile of the entry's grid
    (tile.size_m) is that tile (validation B11)."""
    pytest.importorskip("shapely")
    from pyproj import Transformer
    from shapely.geometry import box

    from structure_from_embeddings.catalog.indexes import stac_tile, tiles_within

    provider = _stac()
    to_degrees = Transformer.from_crs("EPSG:3763", "EPSG:4326", always_xy=True)

    def item(name: str, west: float, south: float, east: float, north: float) -> dict[str, Any]:
        corners = [to_degrees.transform(x, y) for x in (west, east) for y in (south, north)]
        bbox = [min(c[0] for c in corners), min(c[1] for c in corners), max(c[0] for c in corners),
                max(c[1] for c in corners)]
        return {"id": name, "bbox": bbox, "properties": {"datetime": "2024-07-01T00:00:00Z"},
                "assets": {"laz": {"href": f"https://stac.example/{name}.laz", "type": "application/vnd.laszip"}}}

    tiles = [stac_tile(provider, provider.survey(), item(f"T{i}{j}", -11_000.0 + 1000 * i, 46_000.0 + 1000 * j,
                                                          -10_000.0 + 1000 * i, 47_000.0 + 1000 * j))
             for i in range(3) for j in range(3)]
    middle = next(t for t in tiles if t is not None and t.name == "T11")
    assert middle.bounds == (-10_000.0, 47_000.0, -9_000.0, 48_000.0)
    on_the_lines = tiles_within([t for t in tiles if t is not None], box(-10_000.0, 47_000.0, -9_000.0, 48_000.0))
    assert [t.name for t in on_the_lines] == ["T11"]
    odd = stac_tile(provider, provider.survey(), item("ODD", -10_400.0, 47_300.0, -9_100.0, 48_900.0))
    assert odd is not None and abs(odd.bounds[0] + 10_400.0) > 1.0  # not a tile of the grid: the box as it moved


def test_a_stac_search_is_kept_for_30_days_and_serves_the_boxes_inside(tmp_path: Path) -> None:
    provider = _stac()
    cache = index_cache(tmp_path)
    session = Recorded(Answer(payload=PAGE_1), Answer(payload=PAGE_2))
    tiles = find_tiles(provider, provider.survey(), BOX, cache=cache, session=session, now=NOW)
    assert len(tiles) == 3 and len(session.calls) == 2
    stored = json.loads(cache_file(cache, provider, provider.survey()).read_text(encoding="utf-8"))
    assert stored["queries"][0]["bbox"] == list(BOX) and set(stored["tiles"]) == {"LAZ_A", "LAZ_B", "LAZ_C_v2"}
    inner = (-8.205, 40.105, -8.195, 40.115)  # inside the box searched: no request, only the tiles it meets
    again = find_tiles(provider, provider.survey(), inner, cache=cache, session=Recorded(), now=NOW + DAY)
    assert [tile.name for tile in again] == ["LAZ_A"] and again[0] == next(t for t in tiles if t.name == "LAZ_A")
    later = Recorded(Answer(payload={"features": [], "links": []}))
    assert find_tiles(provider, provider.survey(), inner, cache=cache, session=later,
                      now=NOW + (CACHE_DAYS + 1) * DAY) == []
    assert len(later.calls) == 1  # stale: searched again


def test_a_tile_list_given_by_url_is_downloaded_once_and_read_like_a_shipped_one(tmp_path: Path) -> None:
    provider = find_provider(load_providers(), "es-castilla-leon")
    survey = provider.survey()
    assert list_tiles(provider, survey) is None  # a coverage lookup or a plan never makes the request
    cache = index_cache(tmp_path)
    now = time.time()  # a list is fresh by the time of its file
    session = Recorded(Answer(text=TILE_LIST))
    box = (-6.62, 41.66, -6.54, 41.70)  # around x 200-204 km, y 4620-4622 km of UTM zone 30
    tiles = find_tiles(provider, survey, box, cache=cache, session=session, now=now)
    assert session.calls == [("GET", survey.index["url"], None)]
    assert [tile.name for tile in tiles] == ["PNOA_2019_CYL_SW_200-4622_ORT-CLR-RGBI.laz",
                                             "PNOA_2020_CYL_SW_202-4622_ORT-CLR-RGBI.laz"]
    assert tiles[0].bounds == (200_000.0, 4_620_000.0, 202_000.0, 4_622_000.0) and tiles[0].year == 2019
    assert cache_file(cache, provider, survey).read_text(encoding="utf-8") == TILE_LIST
    assert find_tiles(provider, survey, box, cache=cache, session=Recorded(), now=now + DAY) == tiles
    stale = Recorded(Answer(text=""))
    old = now - (CACHE_DAYS + 1) * DAY
    os.utime(cache_file(cache, provider, survey), (old, old))
    assert find_tiles(provider, survey, box, cache=cache, session=stale, now=now) == [] and len(stale.calls) == 1


def test_a_shipped_list_is_read_offline_for_a_box() -> None:
    navarra = find_provider(load_providers(), "es-navarra")
    box = (-1.66, 42.80, -1.64, 42.82)  # near Pamplona
    found = find_tiles(navarra, navarra.survey(), box, session=Recorded())
    every = list_tiles(navarra, navarra.survey()) or []
    assert 4 <= len(found) <= 12 and set(found) <= set(every)


def test_requests_are_retried_and_a_refusal_names_its_code() -> None:
    provider = _stac()
    waits: list[float] = []
    session = Recorded(Answer(503, headers={"Retry-After": "7"}), OSError("reset"), Answer(200, payload={}))
    answer = request(provider, lambda: session.get("u"), "x", sleep=waits.append)
    assert answer.status_code == 200 and waits[0] == 7.0 and 4.0 <= waits[1] < 5.0
    with pytest.raises(DataError, match="x: HTTP 404") as refused:
        request(provider, lambda: Recorded(Answer(404)).get("u"), "x", sleep=waits.append)
    assert refused.value.status == 404  # type: ignore[attr-defined]
    session = Recorded(*[ConnectionError("down")] * 4)
    with pytest.raises(DataError, match=r"no answer \(ConnectionError\)"):
        request(provider, lambda: session.get("u"), "x", sleep=waits.append)
    assert len(session.calls) == 4  # the first try and limits.retries = 3 retries


def _cancel_at_first_wait() -> tuple[Any, Any, list[float]]:
    """A cancel check and a sleep that requests the cancel; the waits it was asked for."""
    waits: list[float] = []

    def check() -> None:
        if waits:
            raise Cancelled("cancelled")

    return check, waits.append, waits


def test_a_cancel_during_a_retry_wait_stops_a_request_before_the_next_call() -> None:
    provider = _stac()
    check, sleep, waits = _cancel_at_first_wait()
    session = Recorded(Answer(503, headers={"Retry-After": "600"}), Answer(200, payload={}))
    with pytest.raises(Cancelled):
        request(provider, lambda: session.get("u"), "x", sleep=sleep, check=check)
    assert waits == [5.0] and len(session.calls) == 1  # one slice of the 600 s
    waits.clear()
    session = Recorded(Answer(503, headers={"Retry-After": "12"}), Answer(200, payload={}))
    assert request(provider, lambda: session.get("u"), "x", sleep=waits.append, check=lambda: None).status_code == 200
    assert waits == [5.0, 5.0, 2.0]


def test_an_index_read_checks_for_a_cancel_before_and_between_its_requests(tmp_path: Path) -> None:
    provider = _stac()
    check, sleep, _waits = _cancel_at_first_wait()
    session = Recorded(Answer(payload=PAGE_1), Answer(503, headers={"Retry-After": "30"}), Answer(payload=PAGE_2))
    with pytest.raises(Cancelled):  # the second page waits for its retry and is cancelled there
        find_tiles(provider, provider.survey(), BOX, cache=index_cache(tmp_path), session=session, now=NOW,
                   sleep=sleep, check=check)
    assert len(session.calls) == 2
    listed = find_provider(load_providers(), "es-castilla-leon")

    def cancelled() -> None:
        raise Cancelled("cancelled")

    with pytest.raises(Cancelled):
        find_tiles(listed, listed.survey(), (-6.62, 41.66, -6.54, 41.70), session=Recorded(), check=cancelled)


def test_an_index_kind_without_a_reader_is_refused() -> None:
    raw = yaml.safe_load((shipped_folder() / "pt-dgt.yaml").read_text(encoding="utf-8"))
    raw["surveys"] = [{"id": "x", "years": [2021, 2021], "index": {"kind": "wfs", "url": "https://x", "layer": "y"}}]
    provider = parse_entry(raw, "x.yaml")
    with pytest.raises(ConfigError, match="has a wfs index, which this version does not read"):
        find_tiles(provider, provider.survey(), BOX, session=Recorded())
