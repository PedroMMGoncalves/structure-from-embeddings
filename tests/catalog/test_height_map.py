from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.catalog import height_map
from structure_from_embeddings.catalog.height_map import height_map_tile


def test_height_map_tile_names_the_south_west_corner() -> None:
    assert height_map_tile(-8.2, 40.1) == "N39W009"
    assert height_map_tile(-8.6, 37.3) == "N36W009"
    assert height_map_tile(-6.8, 41.9) == "N39W009"
    assert height_map_tile(-16.9, 32.7) == "N30W018"
    assert height_map_tile(10.5, -1.0) == "S03E009"


def test_an_empty_tile_is_not_kept_and_its_cells_stay_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    downloads: list[str] = []

    def empty_download(url: str, destination: Path, **_: object) -> Path:
        downloads.append(url)
        destination.write_bytes(b"")  # what the server answers for some tiles
        return destination

    monkeypatch.setattr(height_map, "download_to", empty_download)
    cached = tmp_path / "ETH_GlobalCanopyHeight_10m_2020_N39W012_Map.tif"
    cached.write_bytes(b"")  # a 0-byte tile kept by an earlier build
    lines: list[str] = []
    assert height_map.fetch_height_map_tile("N39W012", tmp_path, lines.append) is None
    assert not cached.exists()  # neither the old nor the new empty file stays in the cache
    assert len(downloads) == 1
    assert "cached file was empty or unreadable" in lines[0] and "not kept" in lines[1]
    (tmp_path / "ETH_GlobalCanopyHeight_10m_2020_N42W009_Map.tif").write_bytes(b"not a tiff")
    assert height_map.fetch_height_map_tile("N42W009", tmp_path, lines.append) is None
    grid = height_map.height_map_grid((-9.5, 41.0, -9.4, 41.1), from_origin(0, 400, 10, 10), 40, 40, tmp_path,
                                      log=lines.append)
    assert grid.shape == (1, 40, 40) and np.isnan(grid).all()
