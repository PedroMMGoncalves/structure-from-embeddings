"""The driver of `sfe evaluate spatial`, without torch: the test itself is stubbed."""

import pandas as pd

from structure_from_embeddings.base.runs import Run
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.experiments import spatial


def test_run_spatial_loads_the_landscapes_and_writes_the_results(tmp_path, monkeypatch) -> None:
    # review of #61: the driver had no test
    data = pd.DataFrame({"landscape": ["l0", "l0", "l1"], "cover": [0.1, 0.2, 0.3]})
    scores = pd.DataFrame({"experiment": ["spatial"], "test": ["l0"], "metric": ["r2"], "value": [0.5]})
    seen: dict[str, object] = {}
    monkeypatch.setattr(spatial, "load_landscapes", lambda landscapes, data_root: data)

    def fake_test(table: pd.DataFrame, *, steps: int, log) -> pd.DataFrame:  # noqa: ANN001
        seen.update(table=table, steps=steps)
        return scores

    monkeypatch.setattr(spatial, "spatial_test", fake_test)
    landscapes = [Landscape(name, "", 2020, (-8.0, 40.0, -7.9, 40.1)) for name in ("l0", "l1")]
    lines: list[str] = []
    results = spatial.run_spatial(landscapes, tmp_path, Run(tmp_path), steps=7, log=lines.append)
    assert results is scores and seen == {"table": data, "steps": 7}
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "results.csv"), scores)
    assert lines == ["2 landscape(s), 3 cells"]
