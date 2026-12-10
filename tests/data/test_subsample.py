import pandas as pd

from structure_from_embeddings.data.subsample import (
    TRAINING_SAMPLE_SEED,
    cap_per_landscape,
    cap_rows,
)


def _table() -> pd.DataFrame:
    # landscapes out of sorted order, with index labels that are not positions
    frame = pd.DataFrame({"landscape": ["b"] * 6 + ["a"] * 4, "value": range(10)})
    frame.index = range(100, 110)
    return frame


def test_no_cap_returns_the_same_table() -> None:
    frame = _table()
    assert cap_rows(frame, None, seed=0) is frame
    assert cap_per_landscape(frame, None, seed=0) is frame


def test_a_cap_draws_rows_with_their_index_labels() -> None:
    frame = _table()
    capped = cap_rows(frame, 3, seed=TRAINING_SAMPLE_SEED)
    assert capped.equals(frame.sample(3, random_state=0))
    assert set(capped.index) <= set(frame.index)
    assert len(cap_rows(frame, 0, seed=0)) == 0


def test_under_the_cap_rows_are_shuffled_unless_asked_not_to() -> None:
    frame = _table()
    assert cap_rows(frame, 50, seed=1977).equals(frame.sample(10, random_state=1977))
    assert cap_rows(frame, 50, seed=1977, shuffle_under_cap=False) is frame
    assert cap_rows(frame, 10, seed=1977, shuffle_under_cap=False) is frame
    assert cap_rows(frame, 9, seed=1977, shuffle_under_cap=False).equals(frame.sample(9, random_state=1977))


def test_the_cap_per_landscape_takes_landscapes_in_sorted_order() -> None:
    frame = _table()
    capped = cap_per_landscape(frame, 3, seed=1977)
    expected = pd.concat([part.sample(3, random_state=1977) for _, part in frame.groupby("landscape", sort=True)])
    assert capped.equals(expected)
    assert list(dict.fromkeys(capped["landscape"])) == ["a", "b"]
    assert len(cap_per_landscape(frame, 5, seed=0)) == 4 + 5
