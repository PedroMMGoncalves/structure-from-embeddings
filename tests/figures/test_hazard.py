import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.hazard import score_space, score_time
from structure_from_embeddings.figures import hazard
from structure_from_embeddings.methods.hazard import COVER_CUT, HEIGHT_CUT

from .conftest import N_CELLS

FORESTS = np.array(["5.1.1.6", "5.1.2.1", "5.1.1.1", "5.1.1.4"])  # eucalypt, maritime pine, cork oak, chestnut


def space_cells(names=("north", "centre", "south")) -> pd.DataFrame:
    """Forest cells of a space test: a 10 x 10 grid per landscape, a few cells outside forest left out."""
    from structure_from_embeddings.methods.hazard import forest_type

    rng = np.random.default_rng(3)
    rows, cols = (a.ravel() for a in np.mgrid[0:N_CELLS, 0:N_CELLS])
    parts = []
    for name in names:
        n = rows.size
        cover, height = rng.uniform(0.1, 0.95, n), rng.uniform(2.0, 20.0, n)
        codes = FORESTS[rng.integers(0, len(FORESTS), n)]
        part = pd.DataFrame({"landscape": name, "cell_id": [f"{name}:r{r}:c{c}" for r, c in zip(rows, cols, strict=True)],
                             "cos_n4": codes, "forest_type": forest_type(codes), "cover": cover, "height": height,
                             "pred_cover": np.clip(cover + rng.normal(0, 0.08, n), 0, 1),
                             "pred_height": height + rng.normal(0, 1.5, n)})
        parts.append(part[rng.uniform(size=n) > 0.1])
    return pd.concat(parts, ignore_index=True)


def update_cells(names=("u1", "u2", "u3")) -> pd.DataFrame:
    """Saved cells of the update test: old and new LiDAR and three strategies, one missing new cover."""
    rng = np.random.default_rng(4)
    rows, cols = (a.ravel() for a in np.mgrid[0:N_CELLS, 0:N_CELLS])
    parts = []
    for name in names:
        n = rows.size
        old_cover, old_height = rng.uniform(0.0, 0.9, n), rng.uniform(1.0, 15.0, n)
        new_cover, new_height = np.clip(old_cover + rng.normal(0.05, 0.1, n), 0, 1), old_height + rng.normal(1, 1.5, n)
        part = pd.DataFrame({"landscape": name, "new_cell_id": [f"{name}:r{r}:c{c}" for r, c in zip(rows, cols, strict=True)],
                             "old_cover": old_cover, "new_cover": new_cover, "old_height": old_height,
                             "new_height": new_height})
        for strategy, noise in (("persistence", None), ("embeddings", 0.15), ("update", 0.05)):
            part[f"{strategy} cover"] = old_cover if noise is None else np.clip(new_cover + rng.normal(0, noise, n), 0, 1)
            part[f"{strategy} height"] = old_height if noise is None else new_height + rng.normal(0, 20 * noise, n)
        part.loc[0, "new_cover"] = np.nan
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_map_agreements_are_those_of_the_space_test() -> None:
    cells = space_cells()
    per = score_space(cells, reps=20)["landscapes"].set_index(["strategy", "landscape"])["agreement"]
    for name in ("north", "centre", "south"):
        groups = hazard.space_groups(cells, name, COVER_CUT, HEIGHT_CUT)
        assert groups.agreement(groups.embeddings) == pytest.approx(per[("embeddings", name)])
        assert groups.agreement(groups.land_cover) == pytest.approx(per[("land cover", name)])
        assert len(groups.rows) == int((cells["landscape"] == name).sum())


def test_map_agreements_are_those_of_the_time_test() -> None:
    cells = update_cells()
    per = score_time(cells, reps=20)["landscapes"].set_index(["strategy", "landscape"])["agreement"]
    for name in ("u1", "u2", "u3"):
        k = hazard.update_classes(cells, name, COVER_CUT, HEIGHT_CUT, "diverse")
        assert np.mean(k.before[k.valid] == k.truth[k.valid]) == pytest.approx(per[("persistence", name)])
        assert np.mean(k.updated[k.scored] == k.truth[k.scored]) == pytest.approx(per[("update", name)])
        assert not k.valid[0]  # the cell without a new cover
    by_row = cells.drop(columns="new_cell_id").assign(row=np.tile(np.repeat(np.arange(N_CELLS), N_CELLS), 3),
                                                      col=np.tile(np.arange(N_CELLS), N_CELLS * 3))
    k = hazard.update_classes(by_row, "u2", COVER_CUT, HEIGHT_CUT, "diverse")
    assert k.rows.max() == k.cols.max() == N_CELLS - 1


def test_hazard_and_update_maps_with_and_without_a_terrain_model(tmp_path, terrain_folder) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("rasterio")
    space, update = space_cells(), update_cells()
    for directory, suffix in ((terrain_folder, "relief"), (tmp_path / "none", "flat")):
        drawn = hazard.hazard_maps_figure(space, "north", directory, tmp_path / f"hazard_{suffix}.png", year=2024,
                                          cover_cut=COVER_CUT, height_cut=HEIGHT_CUT, command="sfe figures hazard-maps")
        assert drawn.stat().st_size > 20_000
        drawn = hazard.update_maps_figure(update, "u1", directory, tmp_path / f"update_{suffix}.png",
                                          years=(2017, None), forest="maritime_pine", cover_cut=0.4, height_cut=6.0,
                                          command="sfe figures update-maps")
        assert drawn.stat().st_size > 20_000


def test_score_figures_from_the_test_tables(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    space = score_space(space_cells(), reps=20)
    drawn = hazard.hazard_landscapes_figure(space["landscapes"], space["results"], tmp_path / "landscapes.png",
                                            labels={"north": "North"}, notes={"north": "(Fig. 3)"},
                                            command="sfe figures hazard-landscapes")
    assert drawn.stat().st_size > 10_000
    time = score_time(update_cells(), reps=20)
    drawn = hazard.update_plane_figure(time["results"], time["landscapes"], tmp_path / "plane.png",
                                       notes={"u1": "(Fig. 5)"}, command="sfe figures update-plane")
    assert drawn.stat().st_size > 10_000


def test_hazard_figures_name_what_is_missing(tmp_path) -> None:
    cells = space_cells()
    with pytest.raises(DataError, match="no cells of landscape 'east'; the cells are of north, centre, south"):
        hazard.space_groups(cells, "east", COVER_CUT, HEIGHT_CUT)
    with pytest.raises(DataError, match="no columns pred_height; they are written by sfe evaluate hazard --test space"):
        hazard.space_groups(cells.drop(columns="pred_height"), "north", COVER_CUT, HEIGHT_CUT)
    with pytest.raises(DataError, match="no columns update cover"):
        hazard.update_classes(update_cells().drop(columns="update cover"), "u1", COVER_CUT, HEIGHT_CUT, "diverse")
    time = score_time(update_cells(), reps=20)
    with pytest.raises(DataError, match="landscapes.csv has no land cover rows; they are written by sfe evaluate hazard --test space"):
        hazard.hazard_landscapes_figure(time["landscapes"], time["results"], tmp_path / "x.png", labels={},
                                        notes={}, command="sfe figures hazard-landscapes")
    assert not (tmp_path / "x.png").exists()
