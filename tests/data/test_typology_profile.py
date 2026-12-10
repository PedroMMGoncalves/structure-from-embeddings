"""The typology profile clusters log(1 + height), not height (review 7.2)."""

import numpy as np
import pandas as pd

from structure_from_embeddings.data import typology as typ
from structure_from_embeddings.data.targets import VEGETATION_LAYERS, _profile


def test_the_profile_is_the_layer_shares_cover_and_log1p_height() -> None:
    shares = {f"share_{layer}": [0.1 * (i + 1), 0.0, 0.5] for i, layer in enumerate(VEGETATION_LAYERS)}
    cells = pd.DataFrame({**shares, "cover": [0.2, 0.0, 1.0], "height": [0.0, np.e - 1.0, 9.0]})
    expected = np.column_stack([cells[list(shares)].to_numpy(), cells["cover"], [0.0, 1.0, np.log(10.0)]])
    assert np.allclose(_profile(cells), expected, rtol=0, atol=1e-15)
    assert np.allclose(typ.profile(cells), expected, rtol=0, atol=1e-15)
    assert typ.VARIABLES[-1] == "log1p(height)"
