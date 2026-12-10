import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.experiments.structure.calibration import calibration

FEATURES = [f"ae_{i:02d}" for i in range(4)]


def _landscapes(n: int = 5, cells: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n):
        x = rng.normal(0, 1, (cells, len(FEATURES)))
        frame = pd.DataFrame(x, columns=FEATURES)
        frame["landscape"] = f"l{i}"
        frame["x_center"], frame["y_center"] = 50_000.0 * i + 40.0 * np.arange(cells), 0.0  # 50 km apart
        frame["cover"] = np.clip(0.5 + 0.2 * x[:, 0] + rng.normal(0, 0.05, cells), 0, 1)
        frame["height"] = 10 * frame["cover"] + rng.normal(0, 1, cells)
        frame["shrub"] = 0.3
        frame["stype"] = (frame["cover"] > 0.5).astype(int)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def test_calibration_reports_bands_types_and_bins() -> None:
    data = _landscapes()
    results = calibration(data, FEATURES, test_only=["l4"], kind="trees", members=3)
    assert set(results["test"]) == {f"l{i}" for i in range(5)}
    coverage = results[results["metric"].str.startswith("coverage")]
    assert set(coverage["target"]) == {"cover", "height", "cover by class", "height by class"}
    assert coverage["value"].between(0, 1).all()
    overall = results[results["target"] == "height"]
    assert {"coverage", "coverage_binned", "coverage_constant", "coverage_combined", "width_combined"} <= set(overall["metric"])
    by_class = results[(results["target"] == "cover by class") & (results["metric"] == "cells")]
    assert by_class.groupby("test")["value"].sum().le(300).all()
    assert results[(results["metric"] == "ece")]["value"].between(0, 1).all()
    bins = results[results["target"] == "stype bins"]
    cells = bins[(bins["metric"] == "cells") & (bins["test"] == "l0")]["value"].sum()
    assert cells == 300
    assert set(results[results["test"] == "l4"]["k"]) == {4}


def test_calibration_refuses_the_linear_probe() -> None:
    with pytest.raises(ConfigError):
        calibration(_landscapes(), FEATURES, kind="ridge")
