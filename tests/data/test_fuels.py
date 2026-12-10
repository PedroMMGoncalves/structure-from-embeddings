"""Review G08: the fuel strata of a landscape are counted only over a terrain its ground returns lie on."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.fuels import MAX_GROUND_OFFSET_M, build_fuel_strata
from structure_from_embeddings.data.landscapes import Landscape

rasterio = pytest.importorskip("rasterio")
laspy = pytest.importorskip("laspy")


def _write_landscape(tmp_path: Path, dtm_offset_m: float, ground: int = 600) -> tuple[Landscape, Path, Path]:
    """One 40 m cell of grass (vegetation 0.05-0.25 m, ``ground`` ground returns on z = 100 m) and a terrain
    model ``dtm_offset_m`` below that ground."""
    from rasterio.transform import from_origin

    rng = np.random.default_rng(0)
    directory = tmp_path / "data" / "flat"
    directory.mkdir(parents=True)
    transform = from_origin(0.0, 40.0, 2.0, 2.0)
    for name, value in (("mdt_2m.tif", 100.0 - dtm_offset_m), ("mds_2m.tif", 100.3)):
        with rasterio.open(directory / name, "w", driver="GTiff", height=20, width=20, count=1,
                           dtype="float32", crs="EPSG:3763", transform=transform) as dst:
            dst.write(np.full((1, 20, 20), value, np.float32))
    n_veg, n_ground = 400, ground
    header = laspy.LasHeader(point_format=1, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x = rng.uniform(0.1, 39.9, n_veg + n_ground)
    las.y = rng.uniform(0.1, 39.9, n_veg + n_ground)
    las.z = np.r_[100.0 + rng.uniform(0.05, 0.25, n_veg), 100.0 + rng.normal(0, 0.03, n_ground)]
    las.classification = np.r_[np.full(n_veg, 3), np.full(n_ground, 2)].astype(np.uint8)
    las.return_number = np.ones(n_veg + n_ground, np.uint8)
    las.number_of_returns = np.ones(n_veg + n_ground, np.uint8)
    laz_dir = tmp_path / "laz"
    laz_dir.mkdir()
    las.write(laz_dir / "tile.las")
    landscape = Landscape(name="flat", label="Flat", year=2020, bbox=(0.0, 0.0, 1.0, 1.0))
    return landscape, tmp_path / "data", laz_dir


def test_grass_over_a_matching_terrain_is_grass(tmp_path: Path) -> None:
    landscape, root, laz = _write_landscape(tmp_path, 0.0)
    path = build_fuel_strata(landscape, root, laz, log=lambda _: None)
    assert pd.read_csv(path)["fuel_type"].tolist() == [1]


def test_fuel_strata_refuse_a_terrain_below_the_ground_returns(tmp_path: Path) -> None:
    """Ground returns 0.35 m above the terrain model (as over the lowest-ground DGT models of Arga,
    Geres, Alvao, Montesinho and Barroso) turned grass into low shrubs ([2] for [1]); the build now
    refuses the terrain, naming the landscape and the median, and writes no table."""
    landscape, root, laz = _write_landscape(tmp_path, 0.35)
    assert MAX_GROUND_OFFSET_M == 0.1
    with pytest.raises(DataError, match=r"flat: the median ground return lies 0\.35 m above the terrain"):
        build_fuel_strata(landscape, root, laz, log=lambda _: None)
    assert not (root / "flat" / "fuel_strata_40m.csv").exists()
    landscape, root, laz = _write_landscape(tmp_path / "small", 0.08)  # a small offset is accepted
    assert pd.read_csv(build_fuel_strata(landscape, root, laz, log=lambda _: None))["fuel_type"].tolist() == [1]


def test_fuel_strata_refuse_a_terrain_above_the_ground_returns_and_a_cloud_without_ground(tmp_path: Path) -> None:
    """Review R9: a terrain 0.35 m above the ground returns is as wrong as one below (vegetation sinks into
    the lowest stratum), and a landscape without a ground return gives no median to check: both are refused,
    naming the landscape."""
    landscape, root, laz = _write_landscape(tmp_path / "above", -0.35)
    with pytest.raises(DataError, match=r"flat: the median ground return lies 0\.35 m below the terrain"):
        build_fuel_strata(landscape, root, laz, log=lambda _: None)
    landscape, root, laz = _write_landscape(tmp_path / "bare", 0.0, ground=0)
    with pytest.raises(DataError, match=r"flat: no ground return \(class 2\) in the point clouds"):
        build_fuel_strata(landscape, root, laz, log=lambda _: None)
    assert not (root / "flat" / "fuel_strata_40m.csv").exists()
