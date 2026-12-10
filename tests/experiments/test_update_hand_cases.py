"""The update test on hand cases: the hybrid threshold, the cap, the old-year model input, the change rule."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from structure_from_embeddings.data.pairs import STRUCTURE_COLUMNS
from structure_from_embeddings.experiments import update

BANDS = ["ae_00", "ae_01", "te_000", "te_001"]


def test_the_hybrid_threshold_of_hand_cases_spans_every_cell_to_none() -> None:
    # issue #90: the threshold is searched over the whole range, from switching every cell to switching none
    shift = np.arange(10.0)
    old = np.full(10, 0.5)
    new = np.r_[np.full(7, 0.5), np.zeros(3)]  # the three cells that moved most changed
    train = pd.DataFrame({"new_cover": new, "old_cover": old})
    # embeddings far off everywhere: switching any cell costs, the old map is kept (quantile 1.0)
    threshold = update._hybrid_threshold(train, shift, np.ones(10), "cover")
    assert threshold == 9.0 and not (shift > threshold).any()
    # embeddings right everywhere and the old map wrong in three cells: every cell switches
    threshold = update._hybrid_threshold(train, shift, new, "cover")
    assert threshold == -np.inf and (shift > threshold).all()
    # embeddings right where the cells changed and wrong elsewhere: exactly those switch, at the first
    # quantile that leaves the other seven (0.67, threshold 6.03)
    threshold = update._hybrid_threshold(train, shift, np.where(new == 0.0, 0.0, 1.0), "cover")
    assert threshold == pytest.approx(6.03) and list(np.flatnonzero(shift > threshold)) == [7, 8, 9]


def _pairs(n_landscapes: int = 6, cells: int = 200) -> list[pd.DataFrame]:
    """Paired tables whose structure, in each flight, is the same linear function of that flight's embeddings."""
    tables = []
    for i in range(n_landscapes):
        rng = np.random.default_rng(i)
        table = pd.DataFrame({"landscape": f"l{i}", "row": np.arange(cells), "col": 0})
        for when in ("old", "new"):
            emb = rng.normal(size=(cells, len(BANDS)))
            for j, band in enumerate(BANDS):
                table[f"{when}_{band}"] = emb[:, j]
            for k, column in enumerate(STRUCTURE_COLUMNS):
                table[f"{when}_{column}"] = 0.5 + 0.1 * emb[:, 0] - 0.05 * emb[:, 1] + 0.01 * k * emb[:, 2]
        tables.append(table)
    return tables


def test_the_cap_binds_and_the_shift_of_the_training_cells_stays_aligned(monkeypatch) -> None:
    seen: list[tuple[int, dict[str, int], bool]] = []
    original = update._hybrid_threshold

    def spy(train, shift, emb_pred, target):
        aligned = np.array_equal(shift, update.embedding_shift(train))
        seen.append((len(train), train["landscape"].value_counts().to_dict(), aligned))
        return original(train, shift, emb_pred, target)

    monkeypatch.setattr(update, "_hybrid_threshold", spy)
    update.update_test(_pairs(), kind="ridge", folds=3, targets=("cover",), max_train_cells=50)
    assert len(seen) == 3  # one fold each, one target
    for size, counts, aligned in seen:
        assert size == 200 and set(counts.values()) == {50}  # four training landscapes of 200 cells, capped
        assert aligned


def test_the_old_year_model_is_applied_to_the_new_embeddings(monkeypatch) -> None:
    monkeypatch.setattr(update, "make_regressor", lambda kind: LinearRegression())
    results = update.update_test(_pairs(), kind="ridge", folds=3, targets=("cover",), max_train_cells=None)
    rmse = results[(results["target"] == "cover (all)") & (results["metric"] == "rmse")]
    by_strategy = rmse.groupby("predictors")["value"].max()
    # the old flight's relation, applied to the new year's embeddings, gives the new structure exactly
    assert by_strategy["old-year model"] < 1e-6
    assert by_strategy["embeddings"] < 1e-6
    assert by_strategy["persistence"] > 0.05  # the old structure is not the new one


def test_a_cell_changed_only_beyond_the_thresholds() -> None:
    cells = pd.DataFrame({"old_cover": [0.0, 0.0, 0.5, 0.5, 0.5, 0.5],
                          "new_cover": [0.2, 0.2001, 0.3, 0.5, 0.5, 0.5],
                          "old_height": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                          "new_height": [5.0, 5.0, 5.0, 8.0, 8.001, 1.5]})
    assert list(update.changed_cells(cells)) == [False, True, False, False, True, True]
    assert (update.COVER_CHANGE, update.HEIGHT_CHANGE) == (0.2, 3.0)
