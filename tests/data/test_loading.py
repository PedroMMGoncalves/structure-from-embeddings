import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.loading import load_landscapes


def test_load_landscapes_reports_an_unbuilt_landscape(tmp_path) -> None:
    with pytest.raises(DataError, match="sfe data build"):
        load_landscapes([Landscape("x", "X", 2024, (-8.0, 40.0, -7.0, 41.0))], tmp_path)


def test_empty_selection_is_a_data_error(tmp_path) -> None:
    with pytest.raises(DataError, match="no landscape"):
        load_landscapes([], tmp_path)

def test_float32_load_keeps_the_float64_types(tmp_path) -> None:
    # review G15: with 25 landscapes a single-precision k-means relabelled about 2.6% of the cells
    import numpy as np

    from structure_from_embeddings.data.targets import fit_typology

    from ..conftest import synthetic_table

    chosen = []
    for i in range(25):
        name = f"l{i:02d}"
        (tmp_path / name).mkdir()
        synthetic_table(name, seed=i, offset_m=50_000.0 * i).to_csv(tmp_path / name / "table_40m.csv", index=False)
        chosen.append(Landscape(name, name, 2024, (-8.1, 40.0 + 0.1 * i, -8.0, 40.05 + 0.1 * i)))
    double = load_landscapes(chosen, tmp_path)
    single = load_landscapes(chosen, tmp_path, float32=True)
    assert single["height"].dtype == np.float32
    np.testing.assert_array_equal(single["cell_id"].to_numpy(), double["cell_id"].to_numpy())
    np.testing.assert_array_equal(single["stype"].to_numpy(), double["stype"].to_numpy())
    typology = fit_typology(single[single["landscape"].isin(["l00", "l01", "l02"])], n_types=3)
    assert typology.clusters.cluster_centers_.dtype == np.float64
    assert typology.scaler.mean_.dtype == np.float64


def test_a_load_refuses_tables_of_mixed_cell_sizes_and_scales_the_minimum_of_returns(tmp_path) -> None:
    """Issue #93: an evaluation reads the tables of one cell size, that of its data root: a landscape whose
    table is of another size is a configuration error naming the landscapes. The minimum of returns of a
    cell keeps its density per square metre: 2,000 returns on 40 m cells are 125 on 10 m cells."""
    import json

    import numpy as np

    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.data.tables import mark_cell_root
    from structure_from_embeddings.data.targets import scaled_min_returns

    from ..conftest import synthetic_table

    assert scaled_min_returns(2000, 40.0) == 2000 and scaled_min_returns(2000, 10.0) == 125
    assert scaled_min_returns(2000, 20.0) == 500 and scaled_min_returns(400, 10.0) == 25
    root = tmp_path / "cells_10m"
    mark_cell_root(root, 10, products=tmp_path)
    chosen = []
    for i, size in enumerate((10.0, 10.0, 40.0, 20.0)):
        name = f"l{i}"
        table = synthetic_table(name, seed=i, offset_m=50_000.0 * i)
        total = table[[c for c in table.columns if c.startswith("n_all_")]].sum(axis=1)
        table = table.assign(n_all_0_0p5=table["n_all_0_0p5"] - total + np.where(np.arange(len(table)) % 2, 125, 124))
        (root / name / "targets").mkdir(parents=True)
        table.to_parquet(root / name / "table_10m.parquet", index=False)
        (root / name / "targets" / "rules.json").write_bytes(json.dumps({"cell_size_m": size}).encode())
        chosen.append(Landscape(name, name, 2024, (-8.1, 40.0 + 0.1 * i, -8.0, 40.05 + 0.1 * i)))
    with pytest.raises(ConfigError, match=r"tables of another cell size than the 10 m of .*cells_10m: l2 \(40 m\), "
                                          r"l3 \(20 m\)"):
        load_landscapes(chosen, root, n_types=2)
    loaded = load_landscapes(chosen[:2], root, n_types=2)
    assert len(loaded) == sum(len(synthetic_table(f"l{i}", seed=i)) // 2 for i in range(2))  # 125 kept, 124 not
