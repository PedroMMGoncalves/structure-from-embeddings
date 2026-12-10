"""The resume unit of SPEC_v1 5.4, one block, and an entry's vegetation classes, on the synthetic scene."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("laspy")

from structure_from_embeddings.base.errors import Cancelled  # noqa: E402
from structure_from_embeddings.data.landscapes import Landscape  # noqa: E402
from structure_from_embeddings.data.point_targets import (  # noqa: E402
    BUILD_FILE,
    Cloud,
    build_from_points,
    grid_landscape,
    landscape_grid,
)
from structure_from_embeddings.lidar.blocks import BUFFER_M, ClassRule, PointFile, landscape_blocks  # noqa: E402

from ..lidar.scene import LEFT, SIDE, TOP, write_scene  # noqa: E402

RULE = ClassRule(ground=(2,), exclude=(7, 18))
PROVIDER = {"id": "xx-test", "survey": "s1", "attribution": "Nobody", "licence": "test data"}
SOUTH, EAST = TOP - SIDE, LEFT + SIDE
SHAPE = f"POLYGON (({LEFT} {SOUTH}, {EAST} {SOUTH}, {EAST} {TOP}, {LEFT} {TOP}, {LEFT} {SOUTH}))"
LANDSCAPE = Landscape("p", "p", 2023, (-8.2, 39.6, -8.1, 39.7), crs="EPSG:3763", source="provider",
                      provider="xx-test", survey="s1", shape=SHAPE, year_from="survey")


@pytest.fixture(scope="module")
def clouds(tmp_path_factory: pytest.TempPathFactory) -> list[Cloud]:
    return [Cloud(path.name, path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)
            for path in write_scene(tmp_path_factory.mktemp("scene"))]


@pytest.fixture
def embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    def embedding_table(rows, cols, **kwargs):
        return pd.DataFrame({"ae_00": np.asarray(rows) * 1.0, "te_000": np.asarray(cols) * 1.0})

    import structure_from_embeddings.data.embeddings

    monkeypatch.setattr(structure_from_embeddings.data.embeddings, "embedding_table", embedding_table)


class CancelInSecondBlock:
    """A cancel check that stops the gridding at the first chunk it reads after the first block was saved."""

    def __init__(self, store: Path) -> None:
        self.store, self.started = store, False

    def __call__(self) -> None:
        if not any(self.store.glob("*.npz")):
            return
        if self.started:
            raise Cancelled("cancelled")
        self.started = True  # the check at the start of the second block: its first chunk is cancelled


def _blocks(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.joinpath("targets", "blocks").glob("*.npz"))


def test_a_cancelled_gridding_resumes_from_the_blocks_it_saved(tmp_path: Path, clouds: list[Cloud]) -> None:
    grid = landscape_grid(LANDSCAPE)
    whole = grid_landscape(LANDSCAPE, grid, clouds, RULE, tmp_path / "whole")
    assert (whole.blocks, whole.reused) == (4, 0)
    cut = tmp_path / "cut"
    with pytest.raises(Cancelled):
        grid_landscape(LANDSCAPE, grid, clouds, RULE, cut, check=CancelInSecondBlock(cut / "targets" / "blocks"))
    assert _blocks(cut) == ["r0000-c0000.npz"]  # the block cancelled part way left nothing
    again = grid_landscape(LANDSCAPE, grid, clouds, RULE, cut)
    assert (again.blocks, again.reused) == (4, 1)
    pd.testing.assert_frame_equal(again.cells, whole.cells)
    assert again.months == whole.months and again.points == whole.points and again.classes == whole.classes
    assert grid_landscape(LANDSCAPE, grid, clouds, RULE, cut).reused == 4


def test_a_cancelled_build_writes_the_same_table_when_it_is_run_again(tmp_path: Path, clouds: list[Cloud],
                                                                      embeddings: None) -> None:
    def build(root: Path, **options) -> None:
        build_from_points(LANDSCAPE, clouds, root, rule=RULE, provider=PROVIDER, survey_years=(2023, 2023),
                          log=lambda text: None, **options)

    build(tmp_path / "whole")
    cut = tmp_path / "cut"
    with pytest.raises(Cancelled):
        build(cut, check=CancelInSecondBlock(LANDSCAPE.directory(cut) / "targets" / "blocks"))
    assert not LANDSCAPE.table_path(cut).exists() and not (LANDSCAPE.directory(cut) / BUILD_FILE).exists()
    build(cut)
    assert LANDSCAPE.table_path(cut).read_bytes() == LANDSCAPE.table_path(tmp_path / "whole").read_bytes()


def test_a_changed_file_or_rule_grids_its_blocks_again(tmp_path: Path, clouds: list[Cloud]) -> None:
    grid = landscape_grid(LANDSCAPE)
    folder = tmp_path / "p"
    grid_landscape(LANDSCAPE, grid, clouds, RULE, folder)
    assert grid_landscape(LANDSCAPE, grid, clouds, RULE, folder).reused == 4
    # the south-west tile, whose points meet the two southern blocks with their buffer
    changed = next(cloud for cloud in clouds if cloud.name == "t_760_5640.laz")
    blocks = landscape_blocks(grid.left, grid.top, grid.rows, grid.cols, mask=grid.mask)
    touched = sum(PointFile(changed.path).meets(block.bounds(BUFFER_M)) for block in blocks)
    assert touched == 2
    other = [dataclasses.replace(c, sha256="0" * 64) if c is changed else c for c in clouds]
    assert grid_landscape(LANDSCAPE, grid, other, RULE, folder).reused == len(blocks) - touched
    for rule in (ClassRule(ground=(2,), exclude=(7,)), ClassRule(ground=(2,), exclude=(7, 18), withheld="keep"),
                 ClassRule(ground=(2,), exclude=(7, 18), vegetation=(3, 4, 5, 1))):
        assert grid_landscape(LANDSCAPE, grid, clouds, rule, folder).reused == 0


# ---------------------------------------------------------------------- the vegetation classes of an entry


def test_a_build_that_kept_no_vegetation_return_says_so(tmp_path: Path, embeddings: None) -> None:
    """A survey whose canopy is in class 1: the default rule grids no canopy, and the build warns and records it."""
    files = write_scene(tmp_path / "class1", canopy_class=1)
    unclassified = [Cloud(path.name, path, None, path.stat().st_size) for path in files]

    def build(root: Path, rule: ClassRule):
        return build_from_points(LANDSCAPE, unclassified, root, rule=rule, provider=PROVIDER,
                                 survey_years=(2023, 2023), log=lambda text: None)

    bare = build(tmp_path / "default", RULE)
    assert bare.status == "built" and len(bare.warnings) == 1
    (warning,) = bare.warnings
    assert warning.startswith("p kept no return of the vegetation classes [3, 4, 5]") and "1 (" in warning
    assert "classification.vegetation" in warning and "7 (" not in warning  # the excluded classes are not named
    record = json.loads((LANDSCAPE.directory(tmp_path / "default") / BUILD_FILE).read_text(encoding="utf-8"))
    assert record["warnings"] == [warning] and record["returns_by_class"]["1"] > 0
    table = pd.read_csv(LANDSCAPE.table_path(tmp_path / "default"))
    assert table["cover_chm_2m"].max() == 0.0
    named = build(tmp_path / "named", ClassRule(ground=(2,), exclude=(7, 18), vegetation=(1,)))
    assert named.warnings == [] and named.record["warnings"] == []
    assert pd.read_csv(LANDSCAPE.table_path(tmp_path / "named"))["height_p95"].max() == pytest.approx(12.0, abs=1e-3)
    ground_only = write_scene(tmp_path / "ground", canopy_class=7)  # canopy only in an excluded class: no warning
    assert build_from_points(LANDSCAPE, [Cloud(p.name, p, None, p.stat().st_size) for p in ground_only],
                             tmp_path / "bare", rule=RULE, provider=PROVIDER, survey_years=(2023, 2023),
                             log=lambda text: None).warnings == []


def test_a_block_of_an_earlier_grid_rule_is_gridded_again(tmp_path: Path, clouds: list[Cloud]) -> None:
    """Each block is stamped with the grid rule (GRID_RULE, numbered by the counting rule): a block saved
    under an earlier rule is gridded again, not reused, and the cells come out as on a first gridding."""
    from structure_from_embeddings.lidar.blocks import GRID_RULE

    grid = landscape_grid(LANDSCAPE)
    folder = tmp_path / "p"
    first = grid_landscape(LANDSCAPE, grid, clouds, RULE, folder)
    assert grid_landscape(LANDSCAPE, grid, clouds, RULE, folder).reused == first.blocks
    earlier = GRID_RULE.rsplit("/", 1)[0] + "/1"
    for path in folder.joinpath("targets", "blocks").glob("*.npz"):
        with np.load(path) as stored:
            arrays = {key: stored[key] for key in stored.files}
        stamp = json.loads(str(arrays["stamp"]))
        assert stamp["rule"] == GRID_RULE
        arrays["stamp"] = np.array(json.dumps({**stamp, "rule": earlier}, sort_keys=True))
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
    again = grid_landscape(LANDSCAPE, grid, clouds, RULE, folder)
    assert again.reused == 0
    pd.testing.assert_frame_equal(again.cells, first.cells)
    assert grid_landscape(LANDSCAPE, grid, clouds, RULE, folder).reused == first.blocks


def test_a_build_records_and_warns_of_kept_returns_whose_first_return_was_dropped(tmp_path: Path,
                                                                                  embeddings: None) -> None:
    """Issue #85: build.json records the bound of the kept returns whose first return was dropped, by class,
    and a landscape above 2% gets a warning naming the class."""
    from ..lidar.test_blocks import _noise_first_tile

    files = write_scene(tmp_path / "scene")
    clean = build_from_points(LANDSCAPE, [Cloud(p.name, p, None, p.stat().st_size) for p in files],
                              tmp_path / "clean", rule=RULE, provider=PROVIDER, survey_years=(2023, 2023),
                              log=lambda text: None)
    assert clean.record["lost_first"]["upper"] == 0.0 and clean.warnings == []
    noise = _noise_first_tile(tmp_path / "noise.laz", LEFT, TOP, pulses=2_000, singles=0)
    clouds = [Cloud(p.name, p, None, p.stat().st_size) for p in (*files, noise)]
    built = build_from_points(LANDSCAPE, clouds, tmp_path / "noisy", rule=RULE, provider=PROVIDER,
                              survey_years=(2023, 2023), log=lambda text: None)
    lost = built.record["lost_first"]
    assert lost["by_class"] == {"18": 4_000} and lost["return_numbers"] is True
    assert lost["upper"] == pytest.approx(4_000 / lost["kept_returns"]) and lost["lower"] > 0.02
    assert lost["later_returns"] - lost["later_owned_by_kept"] >= 4_000
    assert any(w.startswith("p: at least ") and "the dropped first returns are of class 18" in w
               for w in built.warnings)


def test_a_build_records_and_warns_of_cells_with_few_pixels_of_first_return(tmp_path: Path, clouds: list[Cloud],
                                                                             embeddings: None,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Review R2-9 on the block path: build.json records the cells whose first_return_fraction is below the
    bound and carries the warning above 5% of the cells."""
    from structure_from_embeddings.lidar import layers

    def build(root: Path):
        return build_from_points(LANDSCAPE, clouds, root, rule=RULE, provider=PROVIDER, survey_years=(2023, 2023),
                                 log=lambda text: None)

    dense = build(tmp_path / "dense")
    cells = dense.record["cells"]["with_targets"]
    assert dense.record["sparse_first"] == {"below": 0.5, "cells": 0, "of": cells, "share": 0.0}
    assert dense.warnings == []
    monkeypatch.setattr(layers, "SPARSE_FIRST", 1.01)
    sparse = build(tmp_path / "sparse")
    assert sparse.record["sparse_first"] == {"below": 1.01, "cells": cells, "of": cells, "share": 1.0}
    assert any(w.startswith(f"p: {cells} of the {cells} cells kept (100.0%)") for w in sparse.record["warnings"])


def test_a_build_keeps_its_rasters_and_10_m_counts_and_its_table_is_that_of_its_blocks(tmp_path: Path,
                                                                                       clouds: list[Cloud],
                                                                                       embeddings: None) -> None:
    """Issue #93 on the block path: with its point clouds released, a build keeps the 2 m terrain and surface
    and the counts of the 10 m sub-cells (it kept no raster before), and its table, made from them, is that of
    the cells its blocks grid, byte for byte; the counts of a cell are the sums of its sub-cells."""
    from structure_from_embeddings.data.products import read_products
    from structure_from_embeddings.data.tables import write_table

    built = build_from_points(LANDSCAPE, clouds, tmp_path / "data", rule=RULE, provider=PROVIDER,
                              survey_years=(2023, 2023), log=lambda text: None)
    folder = LANDSCAPE.directory(tmp_path / "data")
    assert built.status == "built" and (folder / "mdt_2m.tif").is_file() and (folder / "mds_2m.tif").is_file()
    grid = landscape_grid(LANDSCAPE)
    blocks = grid_landscape(LANDSCAPE, grid, clouds, RULE, tmp_path / "blocks").cells
    blocks["ae_00"], blocks["te_000"] = blocks["row"] * 1.0, blocks["col"] * 1.0
    expected = write_table(blocks, tmp_path / "blocks.csv")
    assert LANDSCAPE.table_path(tmp_path / "data").read_bytes() == expected.read_bytes()
    kept = read_products(folder)
    assert kept is not None and (kept.extraction.rows, kept.extraction.cols) == (grid.rows * 4, grid.cols * 4)
    sums = kept.extraction.layers("all").reshape(grid.rows, 4, grid.cols, 4, 6).sum(axis=(1, 3))
    np.testing.assert_array_equal(sums[blocks["row"], blocks["col"], 0], blocks["n_all_0_0p5"])
    assert (kept.left, kept.top) == (grid.left, grid.top)
