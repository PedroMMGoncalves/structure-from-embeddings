"""CL-10: the AlphaEarth reads of neighbouring tiles share the header index of the zone and the bytes fetched.

The bucket is a fake: three small COGs of one UTM zone in a folder, listed
and served in byte ranges by ``Bucket``, which counts every range it serves.
Without a reader, each read stands in for GDAL's /vsigs: every range GDAL
reads is fetched from the bucket again (``RemoteOpener``), and each header
of the zone is opened for the listing (counted by a stand-in of
``catalog.alphaearth._open_cog``).
"""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("geopandas")

from rasterio.abc import MultiByteRangeResourceContainer  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from structure_from_embeddings.catalog import alphaearth  # noqa: E402
from structure_from_embeddings.catalog.alphaearth_reader import AlphaEarthReader, active_reader  # noqa: E402
from structure_from_embeddings.data.embeddings import alphaearth_grid  # noqa: E402

YEAR = 2024
ZONE_DIR = f"{alphaearth.DEFAULT_BASE_URI}/{YEAR}/29N"
GRID_CRS = "EPSG:3763"
SIDE = 128  # pixels of a COG, in blocks of 32: 64 KiB a block of 64 bands
_OPEN = rasterio.open


class Bucket:
    """The zone's COGs (URI to local file), listed with size and generation, served in ranges."""

    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files
        self.generation: dict[str, str] = {uri: "1" for uri in files}
        self.ranges: list[tuple[str, int, int]] = []

    def ls(self, path: str, detail: bool = False) -> list:
        names = sorted(uri.split("://", 1)[1] for uri in self.files if uri.rsplit("/", 1)[0] == path)
        if not names:
            raise FileNotFoundError(path)
        if not detail:
            return names
        return [{"name": name, "type": "file", "size": self.files[f"gs://{name}"].stat().st_size,
                 "generation": self.generation[f"gs://{name}"]} for name in names]

    def cat_file(self, path: str, start: int, end: int) -> bytes:
        self.ranges.append((path, start, end))
        with self.files[path].open("rb") as file:
            file.seek(start)
            return file.read(end - start)


class RemoteFile(io.RawIOBase):
    """GDAL's /vsigs without a cache: each range read is fetched from the bucket."""

    def __init__(self, bucket: Bucket, uri: str) -> None:
        super().__init__()
        self.bucket, self.uri, self.pos = bucket, uri, 0
        self.size = bucket.files[uri].stat().st_size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = max(0, (0, self.pos, self.size)[whence] + offset)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.pos + size, self.size)
        data = self.bucket.cat_file(self.uri, self.pos, end) if end > self.pos else b""
        self.pos += len(data)
        return data

    def get_byte_ranges(self, offsets: list[int], sizes: list[int]) -> list[bytes]:
        return [self.bucket.cat_file(self.uri, o, min(o + n, self.size)) for o, n in zip(offsets, sizes, strict=True)]


class RemoteOpener(MultiByteRangeResourceContainer):
    def __init__(self, bucket: Bucket, uri: str) -> None:
        self.bucket, self.uri = bucket, uri

    def open(self, path, mode="rb", **_):
        return RemoteFile(self.bucket, self.uri)

    def isfile(self, path):
        return True

    def isdir(self, path):
        return False

    def ls(self, path):
        return []

    def mtime(self, path):
        return 0

    def rm(self, path):
        raise PermissionError(path)

    def size(self, path):
        if path == "test/test":
            raise FileNotFoundError(path)
        return self.bucket.files[self.uri].stat().st_size


def _cog(path: Path, left: float, top: float, seed: int) -> None:
    data = np.random.default_rng(seed).integers(-128, 128, size=(64, SIDE, SIDE), dtype=np.int8)
    with _OPEN(path, "w", driver="GTiff", width=SIDE, height=SIDE, count=64, dtype="int8", crs="EPSG:32629",
               transform=from_origin(left, top, 10.0, 10.0), nodata=-128, tiled=True, blockxsize=32,
               blockysize=32, compress="deflate", interleave="pixel") as cog:
        cog.write(data)


@pytest.fixture(scope="module")
def cogs(tmp_path_factory) -> dict[str, Path]:
    """Two COGs side by side and one 30 km away, in the zone's folder of the bucket."""
    folder = tmp_path_factory.mktemp("bucket")
    found = {}
    for seed, (name, left) in enumerate((("a", 500_000.0), ("b", 501_280.0), ("far", 530_000.0))):
        path = folder / f"{name}.tiff"
        _cog(path, left, 4_400_000.0, seed)
        found[f"{ZONE_DIR}/{name}.tiff"] = path
    return found


@pytest.fixture
def remote(cogs, monkeypatch):
    """The fake bucket behind every read, the header opens counted, the reads without a reader fetched each time."""
    bucket = Bucket(cogs)
    opens: list[str] = []

    def open_cog(uri, fs=None):
        opens.append(uri)
        return _OPEN(cogs[uri])

    def open_dataset(fp, *args, **kwargs):
        if isinstance(fp, str) and fp.startswith("remote:"):
            uri = fp[len("remote:"):]
            return _OPEN(uri.split("://", 1)[1], opener=RemoteOpener(bucket, uri))
        return _OPEN(fp, *args, **kwargs)

    monkeypatch.setattr(alphaearth, "_open_cog", open_cog)
    monkeypatch.setattr(alphaearth, "to_vsigs", lambda uri: f"remote:{uri}")
    monkeypatch.setattr(rasterio, "open", open_dataset)
    monkeypatch.setitem(sys.modules, "gcsfs", types.SimpleNamespace(GCSFileSystem=lambda **_: bucket))
    return types.SimpleNamespace(bucket=bucket, opens=opens)


def _windows() -> list[tuple[float, float, float, float]]:
    """Two neighbouring 600 m windows of the grid CRS across the line between the two near COGs."""
    from rasterio.warp import transform

    xs, ys = transform("EPSG:32629", GRID_CRS, [501_280.0], [4_399_360.0])
    x, y = round(xs[0] / 10.0) * 10.0, round(ys[0] / 10.0) * 10.0
    return [(x - 700.0, y - 300.0, x - 100.0, y + 300.0), (x - 100.0, y - 300.0, x + 500.0, y + 300.0)]


def _grid(bounds: tuple[float, float, float, float]) -> np.ndarray:
    west, south, east, north = bounds
    width, height = round((east - west) / 10.0), round((north - south) / 10.0)
    return alphaearth_grid(bounds, YEAR, from_origin(west, north, 10.0, 10.0), height, width, GRID_CRS)


def _overlaps(ranges: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """The ranges that fetch again a byte an earlier range of the same COG fetched."""
    seen: dict[str, list[tuple[int, int]]] = {}
    again = []
    for uri, start, end in ranges:
        if any(start < last and first < end for first, last in seen.get(uri, [])):
            again.append((uri, start, end))
        seen.setdefault(uri, []).append((start, end))
    return again


def test_two_neighbouring_tiles_open_each_header_once_and_fetch_each_byte_once(remote, tmp_path) -> None:
    """Today each tile opened the three headers of the zone and fetched again the blocks the other fetched."""
    first, second = _windows()
    with AlphaEarthReader(tmp_path / "alone", fs=remote.bucket):
        _grid(second)
    alone = sum(end - start for _uri, start, end in remote.bucket.ranges)
    remote.bucket.ranges.clear()
    remote.opens.clear()
    with AlphaEarthReader(tmp_path / "cogs", fs=remote.bucket):
        _grid(first)
        before = sum(end - start for _uri, start, end in remote.bucket.ranges)
        _grid(second)
    assert sorted(remote.opens) == sorted(remote.bucket.files)  # each header of the zone once, not once a tile
    assert remote.bucket.ranges and not _overlaps(remote.bucket.ranges)  # no byte fetched twice
    after = sum(end - start for _uri, start, end in remote.bucket.ranges) - before
    assert 0 < after < alone  # the second tile fetched only what the first had not: the blocks they share were kept


def test_the_arrays_are_the_same_with_the_reader_cold_warm_and_disabled(remote, tmp_path) -> None:
    windows = _windows()
    disabled = [_grid(window) for window in windows]
    assert len(remote.opens) == 2 * len(remote.bucket.files) and _overlaps(remote.bucket.ranges)  # today's reads
    with AlphaEarthReader(tmp_path / "cogs", fs=remote.bucket) as cold:
        cold_grids = [_grid(window) for window in windows]
    with AlphaEarthReader(tmp_path / "cogs", fs=remote.bucket) as warm:
        warm_grids = [_grid(window) for window in windows]
    assert cold.header_opens == 3 and cold.fetches > 0
    assert warm.header_opens == 0 and warm.fetches == 0  # a later run reads the index and the bytes from the folder
    for today, new, kept in zip(disabled, cold_grids, warm_grids, strict=True):
        assert today.dtype == new.dtype == kept.dtype and today.shape == new.shape == kept.shape
        assert today.tobytes() == new.tobytes() == kept.tobytes()
        assert np.isnan(today).any() and np.isfinite(today).mean() > 0.9  # NoData and data both met


def test_the_kept_bytes_stay_under_the_bound_and_a_changed_cog_is_opened_again(remote, tmp_path) -> None:
    windows = _windows()
    disabled = [_grid(window) for window in windows]
    folder = tmp_path / "cogs"
    with AlphaEarthReader(folder, fs=remote.bucket, max_bytes=300_000) as bounded:
        grids = [_grid(window) for window in windows]
    kept = sum(path.stat().st_size for path in folder.rglob("*.bin"))
    assert 0 < kept <= 300_000 < bounded.fetched_bytes
    assert [grid.tobytes() for grid in grids] == [grid.tobytes() for grid in disabled]
    remote.bucket.generation[f"{ZONE_DIR}/b.tiff"] = "2"  # republished: its bounds and bytes are read again
    remote.opens.clear()
    with AlphaEarthReader(folder, fs=remote.bucket) as later:
        assert [_grid(window).tobytes() for window in windows] == [grid.tobytes() for grid in disabled]
    assert remote.opens == [f"{ZONE_DIR}/b.tiff"] and later.header_opens == 1


def test_without_a_folder_the_reader_keeps_its_files_until_it_exits(remote) -> None:
    with AlphaEarthReader(fs=remote.bucket) as reader:
        assert active_reader() is reader
        _grid(_windows()[0])
        folder = reader.folder
        assert list(folder.rglob("*.bin")) and list(folder.rglob("index.json"))
    assert active_reader() is None and not folder.exists()
