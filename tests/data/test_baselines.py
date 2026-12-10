import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.baselines import BASELINE_TABLE, add_baselines


def test_add_baselines_joins_by_cell_and_reports_a_missing_table(data, tmp_path) -> None:
    dirs = {}
    for name, part in data.groupby("landscape"):
        folder = tmp_path / str(name)
        folder.mkdir()
        dirs[str(name)] = folder
        pd.DataFrame({"cell_id": part["cell_id"], "chm2020_max": part["height"] + 1.0}).to_csv(
            folder / BASELINE_TABLE, index=False
        )
    joined = add_baselines(data, dirs)
    assert len(joined) == len(data)
    assert (joined["chm2020_max"] - joined["height"]).round(6).eq(1.0).all()
    (tmp_path / "north" / BASELINE_TABLE).unlink()
    with pytest.raises(DataError, match="sfe data baselines"):
        add_baselines(data, dirs)
