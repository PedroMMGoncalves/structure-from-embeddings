import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.methods.hazard import (
    GROUPS,
    forest_type,
    hazard_group,
    mapped_class,
    structure,
)


def test_group_table_matches_fernandes_2009() -> None:
    # Fernandes (2009), section 3, p. 415p6, verbatim: "1. Open and tall forest types, and closed and tall
    # Q. suber and diverse forests"; "2. Closed, low woodlands of deciduous oaks, Q. suber and diverse forests
    # [...], closed and tall P. pinaster forest, and tall (either open or dense) E. globulus stands"; "3. Open
    # and low forest types"; "4. Closed and low stands of P. pinaster, E. globulus and Acacia spp." The 19 types
    # of its Table I are the keys below; open and tall eucalypt is in group 2 by the words "either open or dense".
    expected = {
        ("diverse", "open_tall"): 1, ("diverse", "closed_tall"): 1,
        ("diverse", "closed_low"): 2, ("diverse", "open_low"): 3,
        ("cork_oak", "open_tall"): 1, ("cork_oak", "closed_tall"): 1,
        ("cork_oak", "closed_low"): 2, ("cork_oak", "open_low"): 3,
        ("deciduous_oak", "closed_low"): 2,
        ("maritime_pine", "open_tall"): 1, ("maritime_pine", "closed_tall"): 2,
        ("maritime_pine", "closed_low"): 4, ("maritime_pine", "open_low"): 3,
        ("eucalypt", "open_tall"): 2, ("eucalypt", "closed_tall"): 2,
        ("eucalypt", "closed_low"): 4, ("eucalypt", "open_low"): 3,
        ("acacia", "closed_low"): 4, ("acacia", "open_low"): 3,
    }
    for (forest, shape), group in expected.items():
        assert GROUPS[forest][shape] == group, (forest, shape)


def test_threshold_values_count_as_closed_and_tall() -> None:
    assert list(structure([0.5, 0.4999], [8.0, 7.999])) == ["closed_tall", "open_low"]


def test_missing_values_are_not_classified() -> None:
    assert list(structure([np.nan, 0.7], [10.0, np.nan])) == ["", ""]
    assert list(hazard_group(["diverse", "diverse"], [np.nan, 0.7], [10.0, 10.0])) == [0, 1]


def test_classes_outside_the_forest_mapping_are_excluded() -> None:
    assert list(forest_type(["5.1.2.1", "6.1.1.1", "", "5.1.1.6"])) == ["maritime_pine", "", "", "eucalypt"]
    assert list(hazard_group(["", "eucalypt"], [0.8, 0.8], [5.0, 5.0])) == [0, 4]


def test_mapped_class_marks_land_outside_forest() -> None:
    out = mapped_class([0.05, 0.6, 0.6, np.nan], [10.0, 4.0, 9.0, 9.0])
    assert list(out) == [0, 0, 1, -1]


@pytest.mark.parametrize(("cover_cut", "height_cut"), [(0.0, 8.0), (1.0, 8.0), (0.5, 0.0), (0.5, -1.0)])
def test_invalid_thresholds_raise(cover_cut: float, height_cut: float) -> None:
    with pytest.raises(ConfigError, match="threshold"):
        structure([0.5], [8.0], cover_cut, height_cut)


def test_unknown_forest_type_is_a_configuration_error() -> None:
    with pytest.raises(ConfigError, match="unknown forest type 'palm'"):
        mapped_class([0.5], [8.0], forest="palm")
