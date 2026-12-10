import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.experiments.hazard import score_space, score_time


def _space_cells() -> pd.DataFrame:
    # Landscape a: 10 closed, tall pine (group 2), predicted right. Landscape b: 6 closed, low (group 4)
    # predicted tall (group 2, wrong) and 4 open, low (group 3) predicted right.
    a = pd.DataFrame({"landscape": "a", "cover": 0.8, "height": 12.0, "pred_cover": 0.8, "pred_height": 12.0},
                     index=range(10))
    b = pd.DataFrame({"landscape": "b", "cover": [0.8] * 6 + [0.3] * 4, "height": 5.0,
                      "pred_cover": [0.8] * 6 + [0.3] * 4, "pred_height": [12.0] * 6 + [5.0] * 4})
    cells = pd.concat([a, b], ignore_index=True)
    cells["cell_id"] = [f"{name}:r{i}:c0" for i, name in enumerate(cells["landscape"])]
    cells["forest_type"] = "maritime_pine"
    return cells


def test_space_scores_from_saved_cells() -> None:
    results = score_space(_space_cells(), reps=200)["results"]
    main = results[(results["cover_cut"] == 0.5) & (results["height_cut"] == 8.0) & (results["metric"] == "agreement")]
    agreement = main.set_index("strategy")["value"]
    assert agreement["embeddings"] == pytest.approx(0.7)
    # the modal hazard group of the other landscape is wrong everywhere here
    assert agreement["land cover"] == pytest.approx(0.0)


def test_space_test_needs_its_columns() -> None:
    with pytest.raises(DataError, match="forest_type"):
        score_space(_space_cells().drop(columns="forest_type"))


def _time_cells() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    parts = []
    for name in ("a", "b", "c"):
        n = 50
        old_height = rng.uniform(2.0, 15.0, n)
        new_height = old_height + np.where(rng.random(n) < 0.3, 4.0, 0.0)  # some stands grow
        cover = rng.uniform(0.2, 0.9, n)
        parts.append(pd.DataFrame({"landscape": name, "old_cover": cover, "new_cover": cover,
                                   "old_height": old_height, "new_height": new_height,
                                   "persistence cover": cover, "persistence height": old_height,
                                   "lidar only cover": cover, "lidar only height": old_height,
                                   "update cover": cover, "update height": new_height}))
    return pd.concat(parts, ignore_index=True)


def test_time_scores_from_saved_cells() -> None:
    results = score_time(_time_cells(), reps=200)["results"]
    main = results[(results["cover_cut"] == 0.5) & (results["height_cut"] == 8.0)]
    value = main.set_index(["strategy", "metric"])["value"]
    assert value["persistence", "changed_right"] == 0.0
    assert value["update", "changed_right"] == 1.0
    assert value["update", "false_change_rate"] == 0.0
    assert ("shifted", "agreement") in value.index
    assert value["update - lidar only", "changed_right_difference"] == 1.0


def test_time_test_needs_strategy_columns() -> None:
    cells = _time_cells().drop(columns=["persistence cover", "persistence height", "lidar only cover",
                                        "lidar only height", "update cover", "update height"])
    with pytest.raises(DataError, match="strategy columns"):
        score_time(cells)


def _built_panel(root, cos_n4: str = "5.1.2.1"):
    """Three built landscapes of ``tests.conftest.synthetic_table``, every cell one COS class; their registry."""
    from pathlib import Path

    from ..conftest import synthetic_table

    root = Path(root)
    lines = ["landscapes:"]
    for i, name in enumerate(("north", "centre", "south")):
        folder = root / "data" / name
        folder.mkdir(parents=True)
        table = synthetic_table(name, seed=i, offset_m=50_000.0 * i)
        table.to_csv(folder / "table_40m.csv", index=False)
        pd.DataFrame({"cell_id": table["cell_id"], "cos_n4": cos_n4}).to_parquet(
            folder / "reference_40m.parquet", index=False)
        lines.append(f"  {name}: {{year: 2024, bbox: [-8.1, {41 - 2 * i}.0, -8.0, {41 - 2 * i}.1]}}")
    registry = root / "landscapes.yaml"
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return registry, root / "data", len(table)


def test_hazard_space_with_zero_cap_uses_every_cell(tmp_path, monkeypatch) -> None:
    """--max-train-cells 0 trains each held-out landscape's model on every cell of the other two."""
    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app
    from structure_from_embeddings.methods import models

    registry, data_root, cells = _built_panel(tmp_path)
    trained: list[int] = []
    fit = models.fit_outputs

    def spy(train, *args, **kwargs):
        trained.append(len(train))
        return fit(train, *args, **kwargs)

    monkeypatch.setattr(models, "fit_outputs", spy)
    result = CliRunner().invoke(app, [
        "evaluate", "hazard", "--test", "space", "--registry", str(registry), "--data-root", str(data_root),
        "--model", "ridge", "--max-train-cells", "0", "--bootstrap", "20", "--output", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert trained == [2 * cells] * 3


def test_land_cover_control_takes_the_modal_group_of_each_forest_type() -> None:
    # issue #87: open tall and closed tall eucalypt share group 2 (6 cells of 10 in each landscape); open low
    # eucalypt, group 3, is the most common structure (4 of 10) but not the most common group
    from structure_from_embeddings.experiments.hazard import modal_hazard_groups
    from structure_from_embeddings.methods.hazard import hazard_group

    rows = []
    for land in ("a", "b"):
        for cover, height, n in ((0.3, 12.0, 3), (0.8, 12.0, 3), (0.3, 4.0, 4)):
            rows += [{"landscape": land, "forest_type": "eucalypt", "cover": cover, "height": height,
                      "pred_cover": cover, "pred_height": height}] * n
    cells = pd.DataFrame(rows)
    cells["cell_id"] = [f"c{i}" for i in range(len(cells))]
    guess = modal_hazard_groups(cells, 0.5, 8.0)
    assert set(guess.tolist()) == {2}
    truth = hazard_group(cells["forest_type"], cells["cover"], cells["height"])
    assert (guess == truth).mean() == pytest.approx(0.6)
    results = score_space(cells, reps=50)["results"]
    control = results[(results["strategy"] == "land cover") & (results["metric"] == "agreement")
                      & (results["cover_cut"] == 0.5) & (results["height_cut"] == 8.0)]
    assert control["value"].iloc[0] == pytest.approx(0.6)


def test_land_cover_control_breaks_a_tie_to_the_lower_group_and_leaves_an_absent_type_unguessed() -> None:
    from structure_from_embeddings.experiments.hazard import modal_hazard_groups

    # the other landscape holds pine of group 1 (open tall) and group 3 (open low) twice each, and no eucalypt
    cells = pd.DataFrame({"landscape": ["a"] * 4 + ["b", "b"],
                          "forest_type": ["maritime_pine"] * 4 + ["maritime_pine", "eucalypt"],
                          "cover": 0.3, "height": [12.0, 12.0, 4.0, 4.0, 12.0, 12.0]})
    guess = modal_hazard_groups(cells, 0.5, 8.0)
    assert guess[4] == 1  # the tie between groups 1 and 3 goes to the lower group
    assert guess[5] == 0  # no eucalypt in the other landscape: no guess


def test_the_time_test_resamples_the_clusters_its_cells_carry() -> None:
    # issue #89: the update test writes the cluster of each held-out cell; the time test resamples clusters
    cells = _time_cells()
    plain = score_time(cells, reps=200)
    alone = score_time(cells.assign(cluster=cells["landscape"].map({"a": 0, "b": 1, "c": 2})), reps=200)
    for name in plain:  # every landscape its own cluster: the scores of today
        pd.testing.assert_frame_equal(plain[name], alone[name])
    paired = score_time(cells.assign(cluster=cells["landscape"].map({"a": 0, "b": 0, "c": 1})), reps=200)
    merged = plain["results"].merge(paired["results"], on=["test", "strategy", "cover_cut", "height_cut", "metric"])
    tests = merged["metric"] == "wilcoxon_p"  # the paired test runs on the mean gain of each cluster
    shifted = merged["strategy"].str.startswith("shifted")  # leaves out the whole cluster (review R2-4)
    assert set(merged.loc[tests & (merged["value_x"] != merged["value_y"]), "metric"]) == {"wilcoxon_p"}
    kept = ~tests & ~shifted
    np.testing.assert_array_equal(merged.loc[kept, "value_x"].to_numpy(), merged.loc[kept, "value_y"].to_numpy())
    intervals = merged[merged["metric"].str.endswith("_interval")]
    same = [np.isclose(intervals[f"{side}_x"], intervals[f"{side}_y"], equal_nan=True) for side in ("low", "high")]
    assert not (same[0] & same[1]).all()  # two landscapes drawn together: other intervals
