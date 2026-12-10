"""T12 and B3: a study area mapped tile by tile, resumed per tile, served by the embedding cache, preflighted."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.data.embeddings import embedding_columns

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from shapely.geometry import box  # noqa: E402

# 12 x 12 km in EPSG:3763 from (5, 45) to (17, 57) km: the tile lines x = 10 km and y = 50 km cross it
SQUARE = (5_000.0, 45_000.0, 17_000.0, 57_000.0)
Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def embeddings(data, monkeypatch):
    """Embeddings that depend only on where a cell is; ``gaps`` names a rule for cells without TESSERA."""
    features = embedding_columns(data)
    calls: list[dict] = []
    state: dict = {"gaps": None, "after": None}

    def embedding_table(rows, cols, *, left, top, n_rows, n_cols, year, crs, cell_m=40.0):
        calls.append({"rows": len(rows), "n_rows": n_rows, "n_cols": n_cols, "left": left, "top": top})
        x = left + (np.asarray(cols) + 0.5) * cell_m
        y = top - (np.asarray(rows) + 0.5) * cell_m
        table = pd.DataFrame({name: np.sin(x / (300.0 + 70 * i)) + np.cos(y / (410.0 + 50 * i)) + 0.01 * year
                              for i, name in enumerate(features)})
        if state["gaps"] is not None:
            table.loc[state["gaps"](x, y), [name for name in features if name.startswith("te_")]] = np.nan
        if state["after"] is not None:
            state["after"](len(calls))
        return table

    import structure_from_embeddings.data.embeddings as module

    monkeypatch.setattr(module, "embedding_table", embedding_table)
    from structure_from_embeddings.figures import structure

    monkeypatch.setattr(structure, "prediction_quicklook", lambda geotiff, path, **_: path)
    return calls, state


@pytest.fixture(scope="module")
def model_file(data_root, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("tiles_model")
    registry = folder / "landscapes.yaml"
    registry.write_text("landscapes:\n  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
                        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8")
    path = folder / "ridge.joblib"
    result = CliRunner().invoke(app, ["map", "train", "--output", str(path), "--model", "ridge",
                                      "--registry", str(registry), "--data-root", str(data_root)])
    assert result.exit_code == 0, result.output
    return path


def _aoi(tmp_path: Path, geometry, name: str = "square") -> Path:
    path = tmp_path / f"{name}.gpkg"
    gpd.GeoDataFrame({"name": [name]}, geometry=[geometry], crs="EPSG:3763").to_file(
        path, layer=name, driver="GPKG", engine="pyogrio")
    return path


def _predict(aoi: Path, output: Path, model: Path, *extra: str, run: Path | None = None) -> object:
    root = ["--run-dir", str(run)] if run is not None else []
    return CliRunner().invoke(app, [*root, "map", "predict", "--aoi", str(aoi), "--crs", "EPSG:3763", "--year", "2023",
                                    "--output", str(output), "--model-file", str(model), *extra])


def _bands(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(path) as bands, rasterio.open(path.with_name(f"{path.stem}_types.tif")) as types:
        return bands.read(), types.read()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _workspace(tmp_path: Path, monkeypatch) -> Path:
    """Settings whose workspace is a folder of the test: the cache goes to <workspace>/cache/embeddings."""
    config = tmp_path / "config"
    config.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (config / "settings.toml").write_text(f"[paths]\nworkspace = '{workspace}'\n", encoding="utf-8")
    monkeypatch.setenv("SFE_CONFIG_DIR", str(config))
    return workspace


def test_four_tiles_give_the_map_of_one_pass(tmp_path, embeddings, model_file) -> None:
    """T12: the same area mapped in four tiles and in one gives the same files, byte for byte."""
    from structure_from_embeddings.geo.area import area_grid, cell_mask, read_area
    from structure_from_embeddings.maps.area_map import predict_area
    from structure_from_embeddings.maps.model_folder import load_trained

    calls, _state = embeddings
    area = read_area(_aoi(tmp_path, box(*SQUARE).buffer(-300.0)))  # a rounded square: corners outside
    grid = area_grid(area, "EPSG:3763")
    mask = cell_mask(grid)
    model = load_trained(model_file)
    record = {"layer": "square", "cells_inside": int(mask.sum())}
    tiled = predict_area(model, grid, mask, 2023, tmp_path / "tiled" / "map.tif", area=record, log=lambda _: None)
    assert tiled.tiles == 4 and len(calls) == 4 and tiled.read == 4
    single = predict_area(model, grid, mask, 2023, tmp_path / "single" / "map.tif", area=record, log=lambda _: None,
                          tile_cells=1_000)
    assert single.tiles == 1 and len(calls) == 5 and calls[-1]["rows"] == int(mask.sum())
    for name in ("map.tif", "map_types.tif", "map.json"):
        assert _sha(tmp_path / "tiled" / name) == _sha(tmp_path / "single" / name), name
    bands, types = _bands(tmp_path / "tiled" / "map.tif")
    assert (bands[0] != -9999.0).sum() == mask.sum() and (types[0] != 255).sum() == mask.sum()


def test_the_tiles_of_a_map_share_one_alphaearth_reader(tmp_path, embeddings, model_file) -> None:
    """CL-10: every tile reads AlphaEarth through the same reader, kept beside the embedding cache; none after."""
    from structure_from_embeddings.catalog.alphaearth_reader import active_reader
    from structure_from_embeddings.data.embedding_cache import EmbeddingCache
    from structure_from_embeddings.geo.area import area_grid, cell_mask, read_area
    from structure_from_embeddings.maps.area_map import predict_area
    from structure_from_embeddings.maps.model_folder import load_trained

    _calls, state = embeddings
    readers: list = []
    state["after"] = lambda _count: readers.append(active_reader())
    grid = area_grid(read_area(_aoi(tmp_path, box(*SQUARE))), "EPSG:3763")
    mask = cell_mask(grid)
    cache = EmbeddingCache(tmp_path / "cache" / "embeddings")
    made = predict_area(load_trained(model_file), grid, mask, 2023, tmp_path / "map.tif",
                        area={"layer": "square", "cells_inside": int(mask.sum())}, log=lambda _: None, cache=cache)
    assert made.read == 4 and len(readers) == 4 and readers[0] is not None
    assert all(reader is readers[0] for reader in readers) and active_reader() is None
    assert readers[0].folder == tmp_path / "cache" / "embeddings" / "alphaearth" / "v1" / "cogs"


def test_a_cancelled_map_resumes_at_the_tiles_it_had_not_done(tmp_path, embeddings, model_file) -> None:
    """A cancel after the second tile: exit 5 with two tiles done; the rerun reads the other two only."""
    calls, state = embeddings
    aoi = _aoi(tmp_path, box(*SQUARE))
    whole = tmp_path / "whole" / "map.tif"
    assert _predict(aoi, whole, model_file).exit_code == 0
    assert len(calls) == 4
    run = tmp_path / "map_run"
    output = tmp_path / "map.tif"
    state["after"] = lambda count: (run / "cancel.request").write_text("{}", encoding="utf-8") if count == 6 else None
    stopped = _predict(aoi, output, model_file, run=run)
    assert stopped.exit_code == 5, stopped.output
    done = sorted(path.name for path in (run / "state").glob("map-predict.tile-*.json"))
    assert len(done) == 2 and len(list((run / "tiles").glob("*.parquet"))) == 2 and not output.exists()
    assert not list(tmp_path.rglob("*.part"))
    state["after"] = None
    resumed = _predict(aoi, output, model_file, "--json-out", str(run / "predict.json"), run=run)
    assert resumed.exit_code == 0, resumed.output
    assert len(calls) == 8  # 4 for the whole map, 2 before the cancel, 2 after it
    assert "4 tile(s) of 10 km: 2 read, 0 from the embedding cache, 2 kept from an earlier run" in resumed.output
    first, second = _bands(whole), _bands(output)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    assert _sha(whole) == _sha(output)
    # a tile whose kept predictions changed since is made again, not taken as done
    kept = sorted((run / "tiles").glob("*.parquet"))[0]
    frame = pd.read_parquet(kept)
    frame.loc[0, "cover"] = 0.123
    frame.to_parquet(kept, index=False)
    output.unlink()
    again = _predict(aoi, output, model_file, run=run)
    assert again.exit_code == 0 and len(calls) == 9 and _sha(whole) == _sha(output)


def test_the_embedding_cache_serves_a_later_map_of_the_same_cells(tmp_path, embeddings, model_file,
                                                                   monkeypatch) -> None:
    calls, _state = embeddings
    workspace = _workspace(tmp_path, monkeypatch)
    aoi = _aoi(tmp_path, box(*SQUARE))
    first = tmp_path / "first.tif"
    made = _predict(aoi, first, model_file)
    assert made.exit_code == 0, made.output
    assert len(calls) == 4 and "4 read, 0 from the embedding cache" in made.output
    cached = sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*.parquet"))
    assert cached == [f"cache/embeddings/{source}/v1/EPSG_3763/2023/{tile}.parquet"
                      for source in ("alphaearth", "tessera") for tile in ("x0_y40", "x0_y50", "x10_y40", "x10_y50")]
    second = tmp_path / "second.tif"
    offline = _predict(aoi, second, model_file)
    assert offline.exit_code == 0 and len(calls) == 4  # nothing read again
    assert "0 read, 4 from the embedding cache" in offline.output
    assert _sha(first) == _sha(second) and _sha(first.with_name("first_types.tif")) == _sha(
        second.with_name("second_types.tif"))
    # a larger area: the two tiles whose cells are all cached are served, the two with new cells are read
    wider = _aoi(tmp_path, box(5_000.0, 45_000.0, 19_000.0, 57_000.0), name="wider")
    assert _predict(wider, tmp_path / "wider.tif", model_file).exit_code == 0
    assert len(calls) == 6
    assert _predict(wider, tmp_path / "wider again.tif", model_file).exit_code == 0 and len(calls) == 6


def test_the_preflight_refuses_a_map_that_does_not_fit_before_anything_is_read(tmp_path, embeddings, model_file,
                                                                               monkeypatch) -> None:
    from structure_from_embeddings.maps import area_map

    calls, _state = embeddings
    aoi = _aoi(tmp_path, box(*SQUARE))
    monkeypatch.setattr(area_map, "available_memory_gb", lambda: 0.75)
    memory = _predict(aoi, tmp_path / "m.tif", model_file)
    assert memory.exit_code == 4, memory.output
    assert "A tile needs " in memory.output and "GB; 0.8 GB free" in memory.output
    monkeypatch.setattr(area_map, "available_memory_gb", lambda: 64.0)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 10**12, int(20.5e9)))  # 0.5 GB above 20
    room = _predict(aoi, tmp_path / "d.tif", model_file)
    assert room.exit_code == 0, room.output  # a 12 km map fits in half a GB
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 10**12, int(20.001e9)))
    disk = _predict(aoi, tmp_path / "e.tif", model_file)
    assert disk.exit_code == 4 and "GB free above the reserve of 20 GB" in disk.output, disk.output
    assert len(calls) == 4  # only the map that fitted read anything
    assert not (tmp_path / "m.manifest.json").exists() and not (tmp_path / "e.manifest.json").exists()


def test_a_wider_map_in_tiles_the_cache_holds_in_part_is_refused_before_any_read(tmp_path, embeddings, model_file,
                                                                                  monkeypatch) -> None:
    """The four tiles of a wider area have cache files, but two lack cells: their memory is checked first."""
    from structure_from_embeddings.maps import area_map

    calls, _state = embeddings
    _workspace(tmp_path, monkeypatch)
    assert _predict(_aoi(tmp_path, box(*SQUARE)), tmp_path / "first.tif", model_file).exit_code == 0
    assert len(calls) == 4
    monkeypatch.setattr(area_map, "available_memory_gb", lambda: 0.5)
    wider = _aoi(tmp_path, box(5_000.0, 45_000.0, 19_000.0, 57_000.0), name="wider")  # in the same four tiles
    refused = _predict(wider, tmp_path / "wider.tif", model_file)
    assert refused.exit_code == 4, refused.output
    assert "A tile needs 1.5 GB; 0.5 GB free" in refused.output  # the 9 x 7 km tile: 0.25 + 0.02 x 63 GB, and bands
    assert len(calls) == 4 and not (tmp_path / "wider.manifest.json").exists() and not (tmp_path / "wider.tif").exists()
    # the same cells again: every tile is served whole by the cache, nothing is read, so no tile's memory is needed
    again = _predict(_aoi(tmp_path, box(*SQUARE), name="again"), tmp_path / "again.tif", model_file)
    assert again.exit_code == 0, again.output
    assert len(calls) == 4 and "0 read, 4 from the embedding cache" in again.output


def test_the_preflight_counts_the_cells_a_tile_cached_in_part_lacks(tmp_path) -> None:
    """One 10 km tile whose cache files hold its north half: it is read, so its memory and its new cells count."""
    from structure_from_embeddings.base.errors import ResourceError
    from structure_from_embeddings.data.embedding_cache import EmbeddingCache
    from structure_from_embeddings.geo.area import Grid
    from structure_from_embeddings.maps.area_map import preflight
    from structure_from_embeddings.maps.predict import memory_gb
    from structure_from_embeddings.maps.tiles import area_tiles

    grid = Grid(0.0, 10_000.0, 250, 250, "EPSG:3763")
    mask = np.ones((250, 250), dtype=bool)
    tiles = area_tiles(grid, mask)
    assert [tile.name for tile in tiles] == ["x0_y0"]
    rows, cols = tiles[0].inside(mask)
    lattice_rows = rows - 250  # the grid's top is 250 cells above the lattice's origin
    cache = EmbeddingCache(tmp_path / "cache")
    north = rows < 125
    table = pd.DataFrame({"ae_00": np.zeros(int(north.sum()), np.float32), "te_000": np.ones(int(north.sum()))})
    cache.write("EPSG:3763", 2023, "x0_y0", lattice_rows[north], cols[north], table)
    need = memory_gb(grid) + 250 * 250 * 34 / 1e9
    with pytest.raises(ResourceError, match=rf"A tile needs {need:.1f} GB; 0.1 GB free"):
        preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=cache, reserve_gb=20.0,
                  free_memory=lambda: 0.10)

    def usage(free_above_reserve: float):
        return lambda path: Usage(10**13, 0, int(20e9 + free_above_reserve))

    # the map is 2.75 MB; the 31,250 cells the cache lacks add 24.5 MB (a whole tile would be 49 MB)
    with pytest.raises(ResourceError, match=r"Disk: 0\.0 GB needed on .*, 0\.0 GB free above the reserve of 20 GB"):
        preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=cache, reserve_gb=20.0,
                  free_memory=lambda: None, usage=usage(20e6))
    preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=cache, reserve_gb=20.0,
              free_memory=lambda: None, usage=usage(40e6))
    # once the cache holds every cell, the tile is served whole: no memory for a read, no cache bytes
    cache.write("EPSG:3763", 2023, "x0_y0", lattice_rows[~north], cols[~north],
                pd.DataFrame({"ae_00": np.zeros(int((~north).sum()), np.float32),
                              "te_000": np.ones(int((~north).sum()))}))
    preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=cache, reserve_gb=20.0,
              free_memory=lambda: 0.10, usage=usage(5e6))


def test_the_preflight_counts_one_tile_of_a_district_and_its_disk(tmp_path) -> None:
    """A 2,500 km2 area needs the memory of one 10 km tile plus its 40 m bands, and the disk of its files."""
    from structure_from_embeddings.base.errors import ResourceError
    from structure_from_embeddings.data.embedding_cache import EmbeddingCache
    from structure_from_embeddings.geo.area import Grid
    from structure_from_embeddings.maps.area_map import preflight
    from structure_from_embeddings.maps.predict import memory_gb
    from structure_from_embeddings.maps.tiles import area_tiles

    grid = Grid(0.0, 50_000.0, 1250, 1250, "EPSG:3763")
    mask = np.ones((1250, 1250), dtype=bool)
    tiles = area_tiles(grid, mask)
    assert len(tiles) == 25
    need = memory_gb(Grid(0.0, 0.0, 250, 250, "EPSG:3763")) + 1250 * 1250 * 30 / 1e9
    with pytest.raises(ResourceError, match=rf"A tile needs {need:.1f} GB; 2.0 GB free"):
        preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=None, reserve_gb=20.0,
                  free_memory=lambda: 2.0)
    seen: list[str] = []

    def usage(path: str) -> Usage:
        seen.append(path)
        return Usage(10**13, 0, int(21e9))

    cache = EmbeddingCache(tmp_path / "cache")
    with pytest.raises(ResourceError, match=r"Disk: 1\.[0-9] GB needed on .*, 1\.0 GB free above the reserve of 20 GB"):
        preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=cache, reserve_gb=20.0,
                  free_memory=lambda: None, usage=usage)
    # the map (0.07 GB) and the 1.56 million cells the cache adds (1.2 GB) are on one drive
    preflight(grid, mask, tiles, year=2023, output=tmp_path / "map.tif", cache=None, reserve_gb=20.0,
              free_memory=lambda: 3.0, usage=usage)
    assert seen


def test_a_source_missing_on_part_of_the_area_is_named(tmp_path, embeddings, model_file) -> None:
    calls, state = embeddings
    state["gaps"] = lambda x, y: x < 8_000.0  # a quarter of the square has no TESSERA
    output = tmp_path / "gaps.tif"
    result = _predict(_aoi(tmp_path, box(*SQUARE)), output, model_file, "--json-out", str(tmp_path / "result.json"))
    assert result.exit_code == 0, result.output
    text = "TESSERA has no 2023 data here: 25% of cells have no input and are NoData"
    assert f"warning: {text}" in result.output
    assert text in json.loads(output.with_name("gaps.manifest.json").read_text(encoding="utf-8"))["warnings"]
    assert text in json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["warnings"]
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["cells_without_embeddings"] == 75 * 300 and sidecar["cells_predicted"] == 225 * 300
    assert not any("AlphaEarth" in line for line in result.output.splitlines())
