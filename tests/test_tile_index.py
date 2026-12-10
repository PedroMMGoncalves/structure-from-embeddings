from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.catalog.tile_index import (
    read_index,
    select_tiles,
    tile_bounds,
    tile_year,
)

BASE = "https://example.org/lidar/"
INDEX = [
    BASE + "sw/PNOA-2019-CYL-SW-232-4486-ORT-CLR-RGBI.laz",
    BASE + "sw/PNOA-2019-CYL-SW-234-4486-ORT-CLR-RGBI.laz",
    BASE + "se/PNOA_2018_CYL_SE_410-4520_ORT_CLR_RGBI",  # underscores, no extension
    BASE + "se/PNOA_2018_CYL_SE_410-4520_ORT_CLR_RGBI",  # duplicate line
    "",
    "not a tile",
]


def test_tile_bounds_and_year_from_both_naming_styles() -> None:
    assert tile_bounds(INDEX[0]) == (232_000.0, 4_484_000.0, 234_000.0, 4_486_000.0)
    assert tile_bounds(INDEX[2]) == (410_000.0, 4_518_000.0, 412_000.0, 4_520_000.0)
    assert tile_year(INDEX[0]) == 2019 and tile_year(INDEX[2]) == 2018
    assert tile_bounds("readme.txt") is None and tile_year("readme.txt") is None


def test_select_tiles_keeps_overlapping_tiles_once_and_adds_the_extension() -> None:
    inside = select_tiles(INDEX, (233_000.0, 4_484_500.0, 234_500.0, 4_485_500.0))
    assert [u.rsplit("/", 1)[-1] for u in inside] == [
        "PNOA-2019-CYL-SW-232-4486-ORT-CLR-RGBI.laz",
        "PNOA-2019-CYL-SW-234-4486-ORT-CLR-RGBI.laz",
    ]
    other = select_tiles(INDEX, (410_500.0, 4_518_500.0, 411_000.0, 4_519_000.0))
    assert other == [BASE + "se/PNOA_2018_CYL_SE_410-4520_ORT_CLR_RGBI.laz"]


def test_a_tile_that_only_touches_the_box_edge_is_not_selected() -> None:
    assert select_tiles(INDEX, (236_000.0, 4_484_000.0, 238_000.0, 4_486_000.0)) == []
    assert select_tiles(INDEX, (0.0, 0.0, 1.0, 1.0)) == []


def test_read_index_from_a_file_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "index.txt"
    path.write_text("\n".join(INDEX), encoding="utf-8")
    assert read_index(str(path))[0] == INDEX[0]
    with pytest.raises(DataError, match="not found"):
        read_index(str(tmp_path / "absent.txt"))


def test_download_tiles_keeps_tiles_on_disk_and_names_a_tile_that_fails(tmp_path: Path, monkeypatch) -> None:
    from structure_from_embeddings.catalog import tile_index

    class Refused(OSError):  # what requests raises for an error status: an OSError with the response
        response = type("Response", (), {"status_code": 403})()

    fetched: list[str] = []

    def download_to(url: str, destination: Path, **kwargs) -> Path:
        if "refused" in url:
            raise Refused("403")
        if url.startswith("ftp://") and "lost" in url:
            raise OSError("timed out")
        fetched.append(url)
        destination.write_bytes(b"laz")
        return destination

    monkeypatch.setattr(tile_index, "download_to", download_to)
    (tmp_path / "kept.laz").write_bytes(b"old")
    paths = tile_index.download_tiles(["https://a.org/x/kept.laz", "ftp://b.org/y/new.laz"], tmp_path)
    assert [p.name for p in paths] == ["kept.laz", "new.laz"] and fetched == ["ftp://b.org/y/new.laz"]
    with pytest.raises(DataError, match=r"tile t\.laz is listed but not served \(HTTP 403\)"):
        tile_index.download_tiles(["https://a.org/refused/t.laz"], tmp_path)
    with pytest.raises(DataError, match=r"tile lost\.laz could not be fetched: timed out"):
        tile_index.download_tiles(["ftp://b.org/y/lost.laz"], tmp_path)


def test_served_folders_ask_once_per_folder(monkeypatch) -> None:
    from structure_from_embeddings.catalog import tile_index

    asked: list[str] = []
    monkeypatch.setattr(tile_index, "head_ok", lambda url: asked.append(url) or "refused" not in url)
    urls = ["https://a.org/ok/one.laz", "https://a.org/ok/two.laz", "https://a.org/refused/three"]
    assert tile_index.served_folders(urls) == {"ok"}
    assert asked == ["https://a.org/ok/one.laz", "https://a.org/refused/three.laz"]
