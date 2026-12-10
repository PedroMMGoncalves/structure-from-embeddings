"""Issue #93: the counting of the files of the plain path, tile by tile (``data.tile_counts``)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")

from structure_from_embeddings.data.tile_counts import count_tile, saved_tile  # noqa: E402
from structure_from_embeddings.lidar.layers import count_laz_returns  # noqa: E402

LEFT, TOP = 1000.0, 2000.0
GRID = {"dtm": np.zeros((40, 40), np.float32), "left": LEFT, "top": TOP, "pixel_m": 2.0, "n_rows": 2, "n_cols": 2,
        "subcells": 4}


def _cloud(path: Path, n: int = 5000) -> Path:
    rng = np.random.default_rng(1)
    header = laspy.LasHeader(point_format=1, version="1.2")
    header.scales, header.offsets = np.array([0.01] * 3), np.array([LEFT, TOP - 80, 0.0])
    las = laspy.LasData(header)
    las.x, las.y = LEFT + rng.uniform(0, 80, n), TOP - rng.uniform(0, 80, n)
    las.z = rng.uniform(0.0, 20.0, n)
    las.classification = np.where(np.arange(n) % 2 == 0, 2, 5).astype(np.uint8)
    las.return_number, las.number_of_returns = np.ones(n, np.uint8), np.ones(n, np.uint8)
    las.write(path)
    return path


def test_a_file_whose_header_box_is_short_keeps_every_return_it_counts(tmp_path: Path) -> None:
    """Review M2: the window of a file comes from its header, which can be stale; the returns outside it are
    not dropped: the tile is counted again on the whole grid, so its products hold every return the table
    counts, and its record says why."""
    path = _cloud(tmp_path / "t.las")
    raw = bytearray(path.read_bytes())
    max_y = struct.unpack_from("<d", raw, 195)[0]
    struct.pack_into("<d", raw, 195, max_y - 25.0)  # max y of the header 25 m short
    path.write_bytes(bytes(raw))
    counts, firsts = count_laz_returns(path, **GRID)
    tile = count_tile(path, tmp_path / "c.npz", GRID)
    layers = np.zeros((8, 8, 6), np.int64)
    r0, c0 = tile.window
    layers[r0:r0 + tile.extraction.rows, c0:c0 + tile.extraction.cols] = tile.extraction.layers("all").reshape(
        tile.extraction.rows, tile.extraction.cols, -1)
    np.testing.assert_array_equal(layers.reshape(-1, 6), counts)
    assert tile.extraction.kept[:, 0].sum() == 5000 and "whole grid" in tile.survey[0]["window"]
    again = saved_tile(tmp_path / "c.npz")
    assert again is not None and again.extraction.layers("first").sum() == firsts.sum()
    from structure_from_embeddings.data.build import survey_record

    assert survey_record(again.survey)["counted_on_the_whole_grid"] == ["t.las"]


def test_the_ranges_of_the_attributes_survive_a_cache_and_a_block(tmp_path: Path) -> None:
    """Review M3: the ranges the extraction saw (intensity, scan angle, GPS time) are kept with its arrays, so
    a resumed build, whose tiles come from their caches, records them, and names none of them as absent."""
    from structure_from_embeddings.data.products import absent_attributes
    from structure_from_embeddings.data.tile_counts import TileCounts, landscape_counts, save_tile
    from structure_from_embeddings.lidar.extract import (
        Extraction,
        PixelProducts,
        add_height_points,
        flags_of,
    )

    extraction = Extraction(4, 4)
    add_height_points(extraction, np.array([0, 1]), np.array([1.0, 5.0]), flags_of(np.array([1, 1]), np.array([1, 1])),
                      np.array([1, 4]), np.array([300, 500]))
    extraction.add_kept(np.array([0, 1]), first=np.array([True, True]), return_number=np.array([1, 1]),
                        number_of_returns=np.array([1, 1]), scan=np.array([5.0, -3.0]), source=np.array([3, 4]),
                        gps=np.array([3e8, 3.1e8]), attributes={})
    seen = extraction.finish().seen
    assert Extraction.from_arrays(extraction.arrays()).seen == seen
    lost = {"kept": 2, "by_class": {}, "return_numbers": True, "later": 0, "owned": 0}
    save_tile(tmp_path / "t.npz", TileCounts(extraction, PixelProducts(20, 20), (0, 0), lost, [{}]))
    again = saved_tile(tmp_path / "t.npz")
    assert again is not None
    total = landscape_counts({"n_rows": 1, "n_cols": 1})
    total.add(again)
    assert total.extraction.finish().seen == seen == {"intensity": [300.0, 500.0], "scan_degrees": [-3.0, 5.0],
                                                      "gps": [3e8, 3.1e8], "gps_week": [None, None]}
    assert absent_attributes(total.extraction, {"gps_time": ["adjusted standard"]}) == []
