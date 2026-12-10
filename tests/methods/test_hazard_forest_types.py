"""Every COS 2025 forest class of docs/HAZARD.md "Inputs" and its forest type; other codes are not forest."""

from structure_from_embeddings.methods.hazard import forest_type

HAZARD_INPUTS = {
    "5.1.1.1": "cork_oak",
    "5.1.1.2": "diverse", "5.1.1.4": "diverse", "5.1.1.5": "diverse", "5.1.1.8": "diverse",
    "5.1.1.3": "deciduous_oak",
    "5.1.1.6": "eucalypt",
    "5.1.1.7": "acacia",
    "5.1.2.1": "maritime_pine",
    "5.1.2.2": "diverse", "5.1.2.3": "diverse",
}


def test_every_cos_forest_class_has_the_forest_type_of_hazard_inputs() -> None:
    assert len(HAZARD_INPUTS) == 11
    assert list(forest_type(list(HAZARD_INPUTS))) == list(HAZARD_INPUTS.values())


def test_coarser_codes_and_other_classes_are_not_forest() -> None:
    assert list(forest_type(["5.1", "5.1.1", "6.1.1.1", "2.1.1.1", ""])) == ["", "", "", "", ""]
