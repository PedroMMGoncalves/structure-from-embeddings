"""A workspace of landscapes flown twice and one flown once, for the tests of the map update (synthetic).

``flown_twice_workspace(root)`` writes, as tool 1.4 lays a workspace out:

- ``landscapes.yaml``: pairs ``p1`` ... ``pN`` (LiDAR ``NEW``) and
  ``p1_2017`` ... (LiDAR ``OLD``, test-only), and ``solo`` (LiDAR ``OLD``,
  flown once, in EPSG:25830: nothing here is Portuguese);
- ``landscapes/<name>/table_40m.csv`` for each (``tests.conftest.synthetic_table``:
  60 x 60 cells, cover and height in the first two embedding columns). The new
  flight of a pair is its old flight with ``BURNED`` of the cells burned (no
  return above 2 m, height 0.5 m), the embeddings following the new cover;
- for ``solo``, no 2 m mosaics but the ``build.json`` that a build from a
  provider's points writes, with its grid, and ``yearly_40m.parquet`` with the
  embeddings of ``MAP_YEAR`` after a third of its cells burned (``solo_burned``).

Pair ``pN`` lies 300 m from ``pN-1`` (within the 500 m buffer of the test).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .conftest import synthetic_table

OLD, NEW, MAP_YEAR = 2017, 2024, 2024
BURNED = 0.25
SOLO_GRID = {"left": 600_000.0, "top": 4_720_000.0, "rows": 60, "cols": 60, "cell_m": 40.0}
EMBEDDINGS = ["ae_00", "ae_01", "ae_02", "te_000", "te_001", "te_002"]


def burned(table: pd.DataFrame, share: float, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """``table`` with ``share`` of its cells burned: no return above 2 m, 0.5 m tall, embeddings of bare ground."""
    rng = np.random.default_rng(seed)
    out = table.copy()
    hit = rng.random(len(out)) < share
    for layer in ("2_4", "4_8", "8_16", "16_plus"):
        out.loc[hit, f"n_all_{layer}"] = 0
        out.loc[hit, f"n_first_{layer}"] = 0
    out.loc[hit, "n_first_0_0p5"] = 4000
    out.loc[hit, "height_p95"] = 0.5
    out.loc[hit, "cover_chm_2m"] = 0.0
    out.loc[hit, "ae_00"] = rng.normal(0.0, 0.02, int(hit.sum()))
    out.loc[hit, "ae_01"] = 0.5 / 20.0 + rng.normal(0.0, 0.02, int(hit.sum()))
    return out, hit


def _box(i: int, gap_deg: float = 0.1) -> list[float]:
    west = -2.0 + gap_deg * i
    return [round(west, 6), 42.5, round(west + 0.03, 6), 42.53]


def flown_twice_workspace(root: Path, pairs: int = 4) -> dict[str, object]:
    """Write the workspace (see the module); returns its paths and the burned cells of ``solo``."""
    data = root / "landscapes"
    lines = ["landscapes:"]
    for i in range(1, pairs + 1):
        box = _box(i)
        if i == pairs:  # 300 m east of the one before
            previous = _box(i - 1)
            west = previous[2] + 300.0 / (111_320.0 * float(np.cos(np.radians(42.5))))
            box = [round(west, 6), 42.5, round(west + 0.03, 6), 42.53]
        old = synthetic_table(f"p{i}_2017", seed=i, offset_m=10_000.0 * i)
        new, _hit = burned(synthetic_table(f"p{i}", seed=i, offset_m=10_000.0 * i), BURNED, seed=100 + i)
        for name, table in ((f"p{i}_2017", old), (f"p{i}", new)):
            (data / name).mkdir(parents=True)
            table.to_csv(data / name / "table_40m.csv", index=False)
        lines.append(f"  p{i}: {{year: {NEW}, bbox: {box}, crs: 'EPSG:25830', label: Pair {i}}}")
        lines.append(f"  p{i}_2017: {{year: {OLD}, bbox: {box}, crs: 'EPSG:25830', test_only: true, "
                     f"label: Pair {i} {OLD}}}")
    solo = synthetic_table("solo", seed=40)
    folder = data / "solo"
    folder.mkdir(parents=True)
    solo.to_csv(folder / "table_40m.csv", index=False)
    (folder / "build.json").write_text(json.dumps({"schema": 1, "name": "solo", "status": "built",
                                                   "crs": "EPSG:25830", "grid": SOLO_GRID, "year": OLD}),
                                       encoding="utf-8")
    later, hit = burned(solo, 1 / 3, seed=41)
    yearly = pd.DataFrame({"cell_id": solo["cell_id"]})
    for band in EMBEDDINGS:
        yearly[f"y{MAP_YEAR}_{band}"] = later[band].to_numpy()
    yearly.to_parquet(folder / "yearly_40m.parquet", index=False)
    lines.append(f"  solo: {{year: {OLD}, bbox: [-1.0, 42.0, -0.97, 42.03], crs: 'EPSG:25830', label: Solo}}")
    registry = root / "landscapes.yaml"
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"registry": registry, "data_root": data, "solo_burned": hit, "solo": solo, "solo_later": later}


__all__ = ["BURNED", "EMBEDDINGS", "MAP_YEAR", "NEW", "OLD", "SOLO_GRID", "burned", "flown_twice_workspace"]
