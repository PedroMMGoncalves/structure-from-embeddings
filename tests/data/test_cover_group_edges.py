"""The cover groups of a cell at their edges: 10% and 40% start the next group (review 7.1)."""

import numpy as np

from structure_from_embeddings.data.targets import COVER_GROUPS, cover_group


def test_cover_group_edges() -> None:
    assert COVER_GROUPS == (0.10, 0.40)
    assert list(cover_group(np.array([0.0, 0.0999, 0.1, 0.3999, 0.4, 1.0]))) == [0, 0, 1, 1, 2, 2]
