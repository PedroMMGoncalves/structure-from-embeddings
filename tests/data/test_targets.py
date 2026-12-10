import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import DataError
from structure_from_embeddings.data.loading import load_landscapes
from structure_from_embeddings.data.targets import (
    derive_targets,
    fit_typology,
    type_groups,
    type_summary,
)
from structure_from_embeddings.lidar.layers import LAYER_NAMES


def _row(all_counts, first_counts, height=10.0, **extra) -> dict:
    row = {"height_p95": height, **extra}
    row.update({f"n_all_{k}": v for k, v in zip(LAYER_NAMES, all_counts, strict=True)})
    row.update({f"n_first_{k}": v for k, v in zip(LAYER_NAMES, first_counts, strict=True)})
    return row


def test_derive_targets_cover_shares_and_density() -> None:
    table = pd.DataFrame([_row([3000, 1000, 0, 0, 1000, 0], [1000, 0, 0, 0, 3000, 0])])
    out = derive_targets(table)
    assert out.loc[0, "cover"] == pytest.approx(0.75)  # first returns above 2 m / all first
    assert out.loc[0, "share_0p5_2"] == pytest.approx(0.2)
    # 4000 pulses reach the shrub layer or below; 3000 pass through it
    assert out.loc[0, "shrub"] == pytest.approx(-np.log(3000 / 4000))
    assert out.loc[0, "dens_2_4"] == pytest.approx(0.0)
    assert out.loc[0, "dens_8_16"] == pytest.approx(-np.log(4000 / 5000))
    assert out.loc[0, "height"] == 10.0


def test_shrub_first_returns_do_not_count_as_canopy_cover() -> None:
    table = pd.DataFrame([_row([1000, 3000, 0, 0, 0, 0], [1000, 3000, 0, 0, 0, 0], height=1.5)])
    assert derive_targets(table).loc[0, "cover"] == 0.0


def test_derive_targets_drops_sparse_cells_and_missing_embeddings() -> None:
    table = pd.DataFrame(
        [
            _row([3000, 0, 0, 0, 0, 0], [3000, 0, 0, 0, 0, 0], ae_00=0.1),
            _row([100, 0, 0, 0, 0, 0], [100, 0, 0, 0, 0, 0], ae_00=0.2),
            _row([3000, 0, 0, 0, 0, 0], [3000, 0, 0, 0, 0, 0], ae_00=np.nan),
        ]
    )
    out = derive_targets(table)
    assert len(out) == 1 and out.loc[0, "ae_00"] == 0.1


def test_derive_targets_reports_missing_columns() -> None:
    with pytest.raises(DataError, match="missing columns"):
        derive_targets(pd.DataFrame({"height_p95": [1.0]}))


def test_structure_types_are_ordered_by_height(data) -> None:
    summary = type_summary(data)
    assert list(summary.index) == [0, 1, 2]
    assert summary["height"].is_monotonic_increasing
    assert summary["cells"].sum() == len(data)
    with pytest.raises(DataError, match="at least"):
        fit_typology(data.head(2), n_types=3).assign(data.head(2))


def test_type_groups_follow_mean_cover() -> None:
    data = pd.DataFrame({"stype": [0, 0, 1, 2, 3], "cover": [0.02, 0.04, 0.2, 0.39, 0.8]})
    assert list(type_groups(data)) == [0, 1, 1, 2]


def test_reference_landscapes_define_the_structure_types(landscapes, data_root) -> None:
    alone = load_landscapes(landscapes[:2], data_root, n_types=3)
    with_test = load_landscapes(landscapes, data_root, n_types=3, reference=["north", "centre"])
    kept = with_test[with_test["landscape"] != "south"].reset_index(drop=True)
    # adding a test-only landscape leaves the types of the others untouched
    assert (kept["stype"].to_numpy() == alone["stype"].to_numpy()).all()
    assert with_test.loc[with_test["landscape"] == "south", "stype"].isin([0, 1, 2]).all()
    typology = fit_typology(alone, n_types=3)
    assert (typology.assign(alone) == alone["stype"].to_numpy()).all()
    with pytest.raises(DataError, match="no reference"):
        load_landscapes(landscapes, data_root, reference=["nowhere"])
