import numpy as np
import pytest

from structure_from_embeddings.catalog.sentinel2 import (
    S2_BANDS,
    reflectance,
    select_scenes,
    sentinel2_columns,
    summarise_stack,
)


def _scene(day: str, tile: str, cloud: float, name: str = "x") -> dict:
    return {
        "id": f"S2A_{tile}_{day.replace('-', '')}_0_{name}",
        "properties": {
            "datetime": f"{day}T11:20:00Z", "grid:code": f"MGRS-{tile}", "eo:cloud_cover": cloud,
        },
    }


def test_select_scenes_keeps_the_clearest_scene_per_date_and_tile() -> None:
    items = [
        _scene("2024-06-01", "29TNE", 20.0, "cloudy"),
        _scene("2024-06-01", "29TNE", 2.0, "clear"),
        _scene("2024-06-01", "29TNF", 9.0, "other-tile"),
        _scene("2024-07-01", "29TNE", 5.0, "july"),
    ]
    kept = [item["id"].rsplit("_", 1)[1] for item in select_scenes(items)]
    assert kept == ["clear", "other-tile", "july"]


def test_select_scenes_thins_evenly_and_keeps_both_ends_of_the_year() -> None:
    items = [_scene(f"2024-{month:02d}-15", "29TNE", 1.0) for month in range(1, 13)]
    kept = select_scenes(items, max_scenes=4)
    days = [item["properties"]["datetime"][:10] for item in kept]
    assert len(days) == 4
    assert days[0] == "2024-01-15" and days[-1] == "2024-12-15"
    assert select_scenes([]) == []


def test_summarise_stack_percentiles_indices_and_masked_pixels() -> None:
    n_bands = len(S2_BANDS)
    stack = np.full((3, n_bands, 1, 2), np.nan, dtype=np.float32)
    for scene, level in enumerate((0.1, 0.2, 0.3)):
        stack[scene, :, 0, 0] = level
    stack[:, S2_BANDS.index("nir"), 0, 0] = 0.6
    stack[:, S2_BANDS.index("red"), 0, 0] = 0.2
    summary = summarise_stack(stack)
    columns = sentinel2_columns()
    assert summary.shape == (len(columns), 1, 2)
    assert len(columns) == (n_bands + 3) * 3
    value = dict(zip(columns, summary[:, 0, 0], strict=True))
    assert value["s2_blue_med"] == pytest.approx(0.2)
    assert value["s2_blue_p10"] == pytest.approx(0.12)
    assert value["s2_blue_p90"] == pytest.approx(0.28)
    assert value["s2_ndvi_med"] == pytest.approx(0.5)  # (0.6 - 0.2) / (0.6 + 0.2)
    assert np.isnan(summary[:, 0, 1]).all()  # masked in every scene


def test_reflectance_applies_the_offset_only_when_the_catalogue_has_not() -> None:
    digital = np.array([1500.0])
    meta = {"scale": 0.0001, "offset": -0.1}
    assert reflectance(digital, meta, offset_applied=False)[0] == pytest.approx(0.05)
    assert reflectance(digital, meta, offset_applied=True)[0] == pytest.approx(0.15)
    assert reflectance(digital, {}, offset_applied=False)[0] == pytest.approx(0.15)


class _Page:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self.payload


def test_search_follows_next_links(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fake STAC with 250 items in two pages: the second page is read through the
    `next` link of the first, as Earth Search returns it (POST, the body with a token)."""
    requests = pytest.importorskip("requests")
    from structure_from_embeddings.catalog import sentinel2

    days = [f"2024-01-01T{i // 60:02d}:{i % 60:02d}:00Z" for i in range(250)]
    items = [{"id": f"S2A_29TNE_{i}", "properties": {"datetime": day}} for i, day in enumerate(days)]
    bodies: list[dict] = []

    def post(url: str, json: dict, timeout: float) -> _Page:  # noqa: A002
        bodies.append(json)
        if "next" not in json:
            link = {"rel": "next", "method": "POST", "href": url, "merge": False,
                    "body": {**json, "next": "page-2"}}
            return _Page({"features": items[:200], "links": [{"rel": "self", "href": url}, link]})
        assert json["next"] == "page-2"
        return _Page({"features": items[200:], "links": [{"rel": "self", "href": url}]})

    monkeypatch.setattr(requests, "post", post)
    found = sentinel2.search_sentinel2((-8.1, 40.0, -8.0, 40.1), 2024)
    assert [item["id"] for item in found] == [item["id"] for item in items]
    assert len(bodies) == 2
    assert bodies[1]["bbox"] == [-8.1, 40.0, -8.0, 40.1]  # the search is the same, one page on


def test_search_merges_a_next_body_and_follows_a_get_link(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = pytest.importorskip("requests")
    from structure_from_embeddings.catalog import sentinel2

    calls: list[tuple[str, str, dict | None]] = []

    def post(url: str, json: dict, timeout: float) -> _Page:  # noqa: A002
        calls.append(("POST", url, json))
        if "token" not in json:
            return _Page({"features": [{"id": "a"}], "links": [
                {"rel": "next", "method": "POST", "href": url, "merge": True, "body": {"token": "t2"}}]})
        return _Page({"features": [{"id": "b"}], "links": [
            {"rel": "next", "href": "https://example.org/search?page=3"}]})

    def get(url: str, timeout: float) -> _Page:
        calls.append(("GET", url, None))
        return _Page({"features": [{"id": "c"}], "links": []})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", get)
    found = sentinel2.search_sentinel2((-8.1, 40.0, -8.0, 40.1), 2024)
    assert [item["id"] for item in found] == ["a", "b", "c"]
    assert calls[1][2] is not None and calls[1][2]["token"] == "t2"
    assert calls[1][2]["collections"] == [sentinel2.S2_COLLECTION]  # merged, not replaced
    assert calls[2][:2] == ("GET", "https://example.org/search?page=3")


def _days(items: list[dict], tile: str | None = None) -> list[str]:
    return sorted({item["properties"]["datetime"][:10] for item in items
                   if tile is None or f"_{tile}_" in item["id"]})


def _longest_gap(days: list[str]) -> int:
    import datetime as dt

    ordinals = [dt.date.fromisoformat(day).toordinal() for day in days]
    return max(b - a for a, b in zip(ordinals, ordinals[1:], strict=False))


def test_an_edge_tile_does_not_use_up_the_date_budget_of_the_main_tile() -> None:
    """Review G09 part 1: tile A covers the landscape with 16 clear dates; tile B touches
    its edge, shares those dates and has three more in autumn. The cells of tile A alone
    must keep all 16 of its dates (13 when the budget is shared between the tiles)."""
    a_days = ["2024-01-19", "2024-02-03", "2024-03-24", "2024-04-23", "2024-05-23", "2024-06-02",
              "2024-06-12", "2024-07-02", "2024-07-17", "2024-07-27", "2024-08-06", "2024-08-16",
              "2024-10-15", "2024-11-09", "2024-12-14", "2024-12-24"]
    b_extra = ["2024-08-26", "2024-09-30", "2024-12-04"]
    items = [_scene(day, "29TNG", 5.0) for day in a_days]
    items += [_scene(day, "29TPG", 5.0) for day in a_days + b_extra]
    kept = select_scenes(items)
    assert _days(kept, "29TNG") == a_days
    assert len(_days(kept, "29TPG")) == 16  # each tile has its own budget, filled: 16 of its 19 dates


def test_thinning_is_even_in_time_not_in_list_position() -> None:
    """Review G09 part 3: one clear date a month from January to May and from October to
    December, one every five days from June to September (33 dates). Thinned to 16 by list
    position they keep 11 summer dates and miss February, April and November."""
    import datetime as dt

    days = [f"2024-{month:02d}-15" for month in range(1, 6)]
    day = dt.date(2024, 6, 1)
    while day <= dt.date(2024, 9, 30):
        days.append(day.isoformat())
        day += dt.timedelta(days=5)
    days += [f"2024-{month:02d}-15" for month in range(10, 13)]
    kept = _days(select_scenes([_scene(day, "29TNE", 1.0) for day in days]))
    assert len(kept) == 16  # the budget is filled (14 dates before the fill)
    assert sorted({int(day[5:7]) for day in kept}) == list(range(1, 13))
    assert _longest_gap(kept) <= 31  # by list position: 61 days
    assert kept[0] == "2024-01-15" and kept[-1] == "2024-12-15"


def test_one_datatake_in_two_tiles_counts_once_per_pixel() -> None:
    """Review G09 part 2: an overlap pixel sees the datatake of 2 June in two tiles. With
    one value per date its red percentiles are those of three dates (0.10, 0.20, 0.30)."""
    from structure_from_embeddings.catalog.sentinel2 import merge_by_date

    n_bands = len(S2_BANDS)
    days = ["2024-06-02", "2024-06-02", "2024-07-02", "2024-08-02"]
    stack = np.full((4, n_bands, 1, 2), np.nan, dtype=np.float32)
    for scene, level in enumerate((0.10, 0.10, 0.20, 0.30)):
        stack[scene, :, 0, :] = level
    stack[1, :, 0, 1] = np.nan  # the second tile does not reach the other pixel
    merged = merge_by_date(stack, days)
    assert merged.shape == (3, n_bands, 1, 2)
    value = dict(zip(sentinel2_columns(), summarise_stack(merged)[:, 0, 0], strict=True))
    assert value["s2_red_p10"] == pytest.approx(0.12)
    assert value["s2_red_med"] == pytest.approx(0.20)
    assert value["s2_red_p90"] == pytest.approx(0.28)
    assert np.array_equal(summarise_stack(merged)[:, 0, 1], summarise_stack(merged)[:, 0, 0])
    with pytest.raises(ValueError, match="date"):
        merge_by_date(stack, days[:3])


def test_the_grid_counts_a_datatake_in_two_tiles_once(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """sentinel2_grid merges the scenes of one date before it summarises: the stacked
    datatake of two tiles must not weight the percentiles of the pixel they share."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from structure_from_embeddings.catalog import sentinel2

    transform = from_origin(1000.0, 5000.0, 10.0, 10.0)

    def asset(path, value: float, dtype: str) -> dict:
        profile = {"driver": "GTiff", "height": 2, "width": 2, "count": 1, "dtype": dtype,
                   "crs": "EPSG:3763", "transform": transform}
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(np.full((1, 2, 2), value, dtype=dtype))
        return {"href": str(path), "raster:bands": [{"scale": 0.0001, "offset": 0.0}]}

    scenes = []
    for day, tile, level in (("2024-06-02", "29TNE", 0.10), ("2024-06-02", "29TNF", 0.10),
                             ("2024-07-02", "29TNE", 0.20), ("2024-08-02", "29TNE", 0.30)):
        folder = tmp_path / f"{tile}_{day}"
        folder.mkdir()
        assets = {"scl": asset(folder / "scl.tif", 4, "uint8")}
        for band in S2_BANDS:
            assets[band] = asset(folder / f"{band}.tif", level * 10_000, "uint16")
        scene = _scene(day, tile, 1.0)
        scene["assets"] = assets
        scenes.append(scene)
    monkeypatch.setattr(sentinel2, "search_sentinel2", lambda bbox, year: scenes)
    grid = sentinel2.sentinel2_grid((-8.1, 40.0, -8.0, 40.1), 2024, transform, 2, 2, crs="EPSG:3763")
    value = dict(zip(sentinel2_columns(), grid[:, 0, 0], strict=True))
    assert value["s2_red_p10"] == pytest.approx(0.12, abs=1e-6)
    assert value["s2_red_med"] == pytest.approx(0.20, abs=1e-6)
    assert value["s2_red_p90"] == pytest.approx(0.28, abs=1e-6)


def test_the_date_budget_is_filled_from_the_times_left_unserved() -> None:
    """Where dates cluster, two evenly spaced times can be nearest to one date; each time left
    unserved then takes the unused date nearest to it, in the order of the times (the earlier date
    on a tie), so the budget is used whenever the tile has more dates. With fewer dates, all stay."""
    from structure_from_embeddings.catalog.sentinel2 import thin_dates

    days = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-12-31"]
    # three times, 1 Jan, 1 Jul and 31 Dec, take three dates (1 Jul is nearer 4 Jan than 31 Dec)
    assert thin_dates(days, 3) == ["2024-01-01", "2024-01-04", "2024-12-31"]
    # four times, 1 Jan, 1 May, 31 Aug and 31 Dec: 31 Dec is taken by 31 Aug, so the last time takes the
    # unused date nearest to it, 3 Jan (14 dates of 16 before the fill)
    assert thin_dates(days, 4) == ["2024-01-01", "2024-01-03", "2024-01-04", "2024-12-31"]
    assert thin_dates(days, 5) == days and thin_dates(days[:2], 16) == days[:2]
    ties = ["2024-01-01", "2024-01-03", "2024-01-05", "2024-01-07"]
    assert thin_dates(ties, 3) == ["2024-01-01", "2024-01-03", "2024-01-07"]  # 4 Jan: 3 Jan before 5 Jan


def test_reflectance_has_a_floor_of_one_quantum() -> None:
    """Issue #88 (review G10): reflectance below zero (2025 scenes, offset -0.1) is floored at one quantum,
    the scale, before any ratio."""
    found = reflectance(np.array([500.0, 1000.0, 1500.0]), {"scale": 1e-4, "offset": -0.1}, offset_applied=False)
    np.testing.assert_allclose(found, [1e-4, 1e-4, 0.05])


def test_indices_stay_within_minus_one_and_one_for_dark_pixels() -> None:
    """Dark pixels near zero reflectance gave indices between -11.6 and +11.9; floored, every index lies in
    [-1, 1]. An index outside it (a stack built without the floor) becomes missing and is counted."""
    n_bands = len(S2_BANDS)
    digital = np.array([[900.0, 1100.0, 1001.0], [1100.0, 900.0, 999.0]])  # two scenes, three dark pixels
    meta = {"scale": 1e-4, "offset": -0.1}
    stack = np.full((2, n_bands, 1, 3), np.nan, dtype=np.float32)
    for scene in range(2):
        for band in range(n_bands):
            stack[scene, band, 0] = reflectance(digital[scene] + 10 * band, meta, offset_applied=False)
    summary = summarise_stack(stack)
    indices = [i for i, name in enumerate(sentinel2_columns()) if name.split("_")[1] in ("ndvi", "ndmi", "nbr")]
    values = summary[indices]
    assert np.isfinite(values).all() and (np.abs(values) <= 1.0).all()
    raw = np.full((1, n_bands, 1, 2), 0.01, dtype=np.float32)
    raw[0, S2_BANDS.index("red"), 0, 0] = -0.011  # not floored: NDVI (0.01 + 0.011) / (0.01 - 0.011) = -21
    counted: dict = {}
    summary = summarise_stack(raw, out_of_range=counted)
    value = dict(zip(sentinel2_columns(), summary[:, 0, 0], strict=True))
    assert np.isnan(value["s2_ndvi_med"]) and counted == {"ndvi": 1}


def test_the_log_of_each_scene_gives_its_processing_baseline_and_offset_flag() -> None:
    """#88: the per-scene log line of `data baselines`, its only provenance of the scenes, names the processing
    baseline and whether the catalogue already removed the offset."""
    from structure_from_embeddings.catalog.sentinel2 import scene_provenance

    scene = {"id": "S2B_29TNE_20250310_0_L2A",
             "properties": {"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": True}}
    assert scene_provenance(scene) == ("S2B_29TNE_20250310_0_L2A (processing baseline 05.11, offset applied by "
                                       "the catalogue: yes)")
    assert scene_provenance({"id": "x", "properties": {}}).endswith("(processing baseline unknown, offset applied "
                                                                  "by the catalogue: no)")
