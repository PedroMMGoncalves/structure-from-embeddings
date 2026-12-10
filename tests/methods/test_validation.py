import numpy as np
import pytest
from scipy.spatial import cKDTree

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.methods.validation import (
    FOLD_SEED,
    HeldOut,
    block_labels,
    draw_landscapes,
    drop_near,
    far_from,
    held_out,
    landscape_folds,
    landscape_order,
    spatial_block_folds,
)


def _grid(side_m: float = 4000.0, step: float = 40.0) -> np.ndarray:
    axis = np.arange(step / 2, side_m, step)
    return np.array([(x, y) for x in axis for y in axis])


def test_every_cell_is_tested_once_and_buffer_is_respected() -> None:
    xy = _grid()
    folds = spatial_block_folds(xy, block_size_m=1000.0, n_folds=4, buffer_m=300.0, seed=1)
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested.tolist()) == list(range(len(xy)))
    for train, test in folds:
        assert not set(train) & set(test)
        distance, _ = cKDTree(xy[test]).query(xy[train])
        assert distance.min() >= 300.0


def test_buffer_removes_training_cells() -> None:
    xy = _grid()
    plain = spatial_block_folds(xy, n_folds=4, buffer_m=0.0, seed=1)
    buffered = spatial_block_folds(xy, n_folds=4, buffer_m=300.0, seed=1)
    for (train_a, test_a), (train_b, test_b) in zip(plain, buffered, strict=True):
        assert np.array_equal(test_a, test_b)
        assert len(train_b) < len(train_a)


def test_folds_are_reproducible_and_seed_dependent() -> None:
    xy = _grid()
    a = spatial_block_folds(xy, n_folds=4, buffer_m=0.0, seed=7)
    b = spatial_block_folds(xy, n_folds=4, buffer_m=0.0, seed=7)
    c = spatial_block_folds(xy, n_folds=4, buffer_m=0.0, seed=8)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x[1], y[1]) for x, y in zip(a, c, strict=True))


def test_fold_errors() -> None:
    xy = _grid(side_m=1000.0)
    with pytest.raises(DataError, match="spatial block"):
        spatial_block_folds(xy, n_folds=5)
    with pytest.raises(DataError, match="removed all training cells"):
        spatial_block_folds(_grid(side_m=2000.0), n_folds=2, buffer_m=5000.0)
    with pytest.raises(ConfigError):
        spatial_block_folds(xy, n_folds=1)
    with pytest.raises(ConfigError):
        spatial_block_folds(xy, buffer_m=-1.0)
    with pytest.raises(ConfigError):
        spatial_block_folds(np.zeros((3, 3)))
    with pytest.raises(DataError):
        spatial_block_folds(np.array([[0.0, np.nan], [1.0, 1.0]]))


def test_block_labels_group_cells_by_square() -> None:
    xy = np.array([[10.0, 10.0], [990.0, 990.0], [1010.0, 10.0], [-10.0, 10.0]])
    labels = block_labels(xy, 1000.0)
    assert labels[0] == labels[1]
    assert len({labels[0], labels[2], labels[3]}) == 3
    with pytest.raises(ConfigError):
        block_labels(xy, 0.0)


def test_landscape_order_and_folds_follow_the_inline_rule() -> None:
    import pandas as pd

    data = pd.DataFrame({"landscape": ["c", "a", "c", "e", "b", "d", "a"]})
    names = landscape_order(data)
    assert names == ["c", "a", "e", "b", "d"]
    rng = np.random.default_rng(FOLD_SEED)
    inline = dict(zip(rng.permutation(names), np.arange(len(names)) % 3, strict=True))
    assert landscape_folds(names, 3, FOLD_SEED) == inline
    assert sorted(landscape_folds(names, 3, FOLD_SEED).values()) == [0, 0, 1, 1, 2]


def test_held_out_gives_each_landscape_its_training_landscapes_role_and_k() -> None:
    held = list(held_out(["a", "b", "c", "d"], ["c"]))
    assert [h.name for h in held] == ["a", "b", "c", "d"]
    assert held[0] == HeldOut("a", ["b", "d"], "unseen", 2)
    assert held[2] == HeldOut("c", ["a", "b", "d"], "test-only", 3)


def test_draw_landscapes_draws_with_replacement_from_the_callers_generator() -> None:
    names = ["a", "b", "c"]
    drawn = draw_landscapes(names, np.random.default_rng(1977))
    assert drawn == list(np.random.default_rng(1977).choice(names, size=3, replace=True))
    assert len(drawn) == 3 and set(drawn) <= set(names)


def test_far_from_keeps_training_cells_a_buffer_away_in_the_same_crs() -> None:
    import pandas as pd

    test = pd.DataFrame({"landscape": "t", "x_center": [0.0, 40.0], "y_center": [0.0, 0.0]})
    train = pd.DataFrame({"landscape": ["a", "a", "a", "b", "b"], "x_center": [540.0, 539.0, 40.0, 40.0, 1.0e6],
                          "y_center": [0.0, 0.0, 300.0, 0.0, 0.0]})
    # 500 m from the nearest test cell is kept, as in spatial_block_folds; 499 m and 300 m are not
    assert far_from(train, test).tolist() == [True, False, False, False, True]
    crs_of = {"t": "EPSG:3763", "a": "EPSG:3763", "b": "EPSG:4083"}
    assert far_from(train, test, crs_of=crs_of).tolist() == [True, False, False, True, True]  # b: other ground
    assert far_from(train, test, buffer_m=0.0).all()
    assert drop_near(train, test, buffer_m=0.0) is train
    assert drop_near(train, test).index.tolist() == [0, 4]
    with pytest.raises(DataError, match=r"no CRS given for landscape\(s\) \['b'\]"):
        far_from(train, test, crs_of={"t": "EPSG:3763", "a": "EPSG:3763"})
    with pytest.raises(ConfigError):
        far_from(train, test, buffer_m=-1.0)


def test_far_from_reads_spellings_of_one_crs_as_one_crs() -> None:
    import pandas as pd

    pytest.importorskip("pyproj")
    test = pd.DataFrame({"landscape": "t", "x_center": [0.0], "y_center": [0.0]})
    train = pd.DataFrame({"landscape": ["a", "b"], "x_center": [300.0, 300.0], "y_center": [0.0, 900.0]})
    # "epsg:3763", "EPSG:3763" and the same CRS by its WKT are one CRS: a cell 300 m away never trains
    from pyproj import CRS

    for spelling in ("epsg:3763", CRS.from_epsg(3763).to_wkt()):
        crs_of = {"t": "EPSG:3763", "a": spelling, "b": spelling}
        assert far_from(train, test, crs_of=crs_of).tolist() == [False, True]


def test_far_from_measures_neighbours_in_another_crs_on_the_ground() -> None:
    # two landscapes on either side of a grid boundary: the held-out cells are carried into the training
    # landscape's CRS, so a cell 300 m away is left out whatever the CRS, and one 2 km away is kept
    import pandas as pd

    pytest.importorskip("pyproj")
    from pyproj import Transformer

    lon, lat = -6.95, 41.0
    x_pt, y_pt = Transformer.from_crs("EPSG:4326", "EPSG:3763", always_xy=True).transform(lon, lat)
    x_utm, y_utm = Transformer.from_crs("EPSG:4326", "EPSG:25829", always_xy=True).transform(lon, lat)
    test = pd.DataFrame({"landscape": "pt", "x_center": [x_pt], "y_center": [y_pt]})
    train = pd.DataFrame({"landscape": "es", "x_center": [x_utm + 300.0, x_utm + 2000.0],
                          "y_center": [y_utm, y_utm]})
    crs_of = {"pt": "EPSG:3763", "es": "EPSG:25829"}
    assert far_from(train, test, crs_of=crs_of).tolist() == [False, True]
    # and the other way round: the Spanish landscape held out, the Portuguese one training
    back = pd.DataFrame({"landscape": "pt", "x_center": [x_pt - 300.0, x_pt - 2000.0], "y_center": [y_pt, y_pt]})
    held = pd.DataFrame({"landscape": "es", "x_center": [x_utm], "y_center": [y_utm]})
    assert far_from(back, held, crs_of=crs_of).tolist() == [False, True]


def test_landscape_clusters_link_boxes_closer_than_5_km() -> None:
    # issue #89: single linkage of the box separation; the closest two Navarra pairs are 1.11 km apart
    from structure_from_embeddings.data.landscapes import Landscape
    from structure_from_embeddings.methods.validation import cluster_record, landscape_clusters

    def box(west_km: float) -> tuple[float, float, float, float]:
        west = -1.6 + west_km / (111.32 * np.cos(np.radians(42.025)))
        return (west, 42.0, west + 0.05, 42.05)

    width = 0.05 * 111.32 * np.cos(np.radians(42.025))  # km
    a = Landscape("a", "", 2024, box(0.0))
    b = Landscape("b", "", 2024, box(width + 1.11))  # 1.11 km east of a
    c = Landscape("c", "", 2024, box(2 * width + 1.11 + 4.0))  # 4 km east of b, farther than 5 km from a
    d = Landscape("d", "", 2024, box(3 * width + 1.11 + 4.0 + 6.0))  # 6 km east of c
    assert landscape_clusters([a, b, c, d]) == {"a": 0, "b": 0, "c": 0, "d": 1}
    assert landscape_clusters([d, a, b]) == {"d": 0, "a": 1, "b": 1}  # numbered in the order given
    assert landscape_clusters([a, b, c, d], gap_km=0.0) == {"a": 0, "b": 1, "c": 2, "d": 3}
    assert cluster_record(landscape_clusters([a, b, c, d]), 5.0) == {"cluster_km": 5.0,
                                                                    "clusters": [["a", "b", "c"], ["d"]]}
    with pytest.raises(ConfigError):
        landscape_clusters([a, b], gap_km=-1.0)


def test_cluster_folds_deal_whole_clusters_and_alone_are_the_landscape_folds() -> None:
    from structure_from_embeddings.methods.validation import cluster_folds

    names = [f"l{i}" for i in range(9)]
    assert cluster_folds(names, 3, FOLD_SEED) == landscape_folds(names, 3, FOLD_SEED)
    assert cluster_folds(names, 3, FOLD_SEED, {n: i for i, n in enumerate(names)}) == landscape_folds(
        names, 3, FOLD_SEED)
    clusters = {n: i // 3 for i, n in enumerate(names)}  # three clusters of three
    fold_of = cluster_folds(names, 3, FOLD_SEED, clusters)
    assert all(len({fold_of[n] for n in names if clusters[n] == c}) == 1 for c in range(3))
    assert sorted(fold_of.values()) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    with pytest.raises(ConfigError, match="9 landscapes form 3 cluster"):
        cluster_folds(names, 5, FOLD_SEED, clusters)


def test_cluster_folds_are_as_even_as_the_clusters_allow() -> None:
    # review R2-5: the Navarra pairs at 5 km form clusters of 12, 10, 8, 4, 2, 2, 2 and six single pairs; dealt
    # round in a seeded order the five folds tested 7, 10, 12, 4 and 13 landscapes
    from structure_from_embeddings.methods.validation import cluster_folds

    sizes = [12, 10, 8, 4, 2, 2, 2, 1, 1, 1, 1, 1, 1]
    clusters = {f"n{c:02d}_{i}": c for c, size in enumerate(sizes) for i in range(size)}
    names = sorted(clusters, key=lambda name: (name[-1], name))  # the clusters' landscapes interleaved
    for seed in (FOLD_SEED, 1, 2):
        fold_of = cluster_folds(names, 5, seed, clusters)
        load = [sum(fold_of[n] == f for n in names) for f in range(5)]
        assert sorted(load) == [8, 8, 8, 10, 12], seed  # the clusters of 12 and 10 alone, the rest even
        assert all(len({fold_of[n] for n in names if clusters[n] == c}) == 1 for c in range(len(sizes)))


def test_cluster_folds_of_single_landscapes_are_the_landscape_folds_for_any_size_and_seed() -> None:
    from structure_from_embeddings.methods.validation import cluster_folds

    for n in (2, 5, 9, 46):
        names = [f"x{i}" for i in range(n)]
        for folds in (2, 3, 5):
            for seed in (0, FOLD_SEED, 2027):
                if folds <= n:
                    alone = {name: i for i, name in enumerate(names)}
                    assert cluster_folds(names, folds, seed, alone) == landscape_folds(names, folds, seed)
