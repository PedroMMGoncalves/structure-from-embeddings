import numpy as np
import pandas as pd

from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.pairs import flight_intervals, paired_table
from structure_from_embeddings.data.targets import VEGETATION_LAYERS

EMB = [f"ae_{i:02d}" for i in range(4)] + [f"te_{i:02d}" for i in range(4)]


def _flight(rng, n, cover, emb):
    frame = pd.DataFrame({"row": np.arange(n) // 20, "col": np.arange(n) % 20})
    frame["cover"] = cover
    frame["height"] = 20.0 * cover
    frame["shrub"] = 0.5 * (1 - cover)
    for layer in VEGETATION_LAYERS:
        frame[f"dens_{layer}"] = cover * rng.uniform(0.5, 1.0, n)
    for i, column in enumerate(EMB):
        frame[column] = emb[:, i]
    return frame


def test_paired_table_matches_cells_by_coordinates_when_grids_differ() -> None:
    rng = np.random.default_rng(3)
    cover = rng.uniform(0.3, 0.9, 40)
    emb = np.column_stack([cover for _ in EMB])
    old = _flight(rng, 40, cover, emb)
    new = _flight(rng, 40, cover, emb)
    for frame in (old, new):
        frame["x_center"] = 20.0 + 40.0 * frame["col"]
        frame["y_center"] = 1000.0 - 40.0 * frame["row"]
    new["row"] += 7  # another grid origin, same ground
    table = paired_table(old, new)
    assert len(table) == 40
    np.testing.assert_allclose(table["old_cover"], table["new_cover"])


def test_flight_intervals_are_the_years_between_the_flights() -> None:
    box = (-8.1, 40.0, -8.0, 40.1)
    registry = {
        "a": Landscape("a", "A", 2024, box), "a_2017": Landscape("a_2017", "A", 2017, box),
        "b": Landscape("b", "B", 2023, box), "b_2017": Landscape("b_2017", "B", 2017, box),
    }
    tables = [pd.DataFrame({"landscape": ["b", "b"]}), pd.DataFrame({"landscape": ["a"]})]
    assert flight_intervals(registry, tables, "_2017") == [6, 7]
