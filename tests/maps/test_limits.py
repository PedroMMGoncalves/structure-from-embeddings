"""The limit lines L1-L5 of the map products (specification 5.7)."""

from structure_from_embeddings.maps.limits import (
    LIMIT_TEXTS,
    UNTESTED,
    evidence_line,
    hazard_limits,
    inherited,
    limit_tags,
    structure_limits,
    update_limits,
    update_line,
)


def test_structure_and_hazard_products_carry_their_lines_in_order() -> None:
    assert structure_limits(None) == [LIMIT_TEXTS["L1"], UNTESTED]
    lines = hazard_limits(None, layer="forest", field="type", table="types.csv")
    assert lines[:3] == [LIMIT_TEXTS["L1"], LIMIT_TEXTS["L2"], LIMIT_TEXTS["L3"]] and lines[3] == UNTESTED
    assert lines[4] == ("Forest types from forest (type) through types.csv; hazard rules derived from "
                        "Portuguese forest types.")
    assert limit_tags(lines) == {f"LIMITS_{i}": text for i, text in enumerate(lines, 1)}


def test_the_test_line_states_the_test_or_its_absence() -> None:
    assert evidence_line(None) == evidence_line({}) == UNTESTED
    test = {"landscapes": ["a", "b", "c", "d"], "rmse": {"height": {"min": 1.84, "max": 3.06},
                                                        "cover": {"min": 0.081, "max": 0.143}}}
    assert evidence_line(test) == "Unseen-landscape test: 4 landscapes; height RMSE 1.8-3.1 m; cover RMSE 0.08-0.14."
    assert evidence_line({"landscapes": 6}) == ("Unseen-landscape test: 6 landscapes; height RMSE unknown; "
                                                "cover RMSE unknown.")


def test_an_updated_map_states_its_test_beside_the_old_map_and_the_years_it_bridges() -> None:
    test = {"kind": "update", "landscapes": ["p1", "p2", "p3"],
            "rmse": {"height": {"min": 2.04, "max": 3.51}, "cover": {"min": 0.071, "max": 0.123}},
            "persistence": {"rmse": {"height": {"min": 4.2, "max": 6.06}, "cover": {"min": 0.16, "max": 0.31}}}}
    assert evidence_line(test) == ("Unseen-pair test: 3 landscapes flown twice; height RMSE 2.0-3.5 m (the old map "
                                   "unchanged: 4.2-6.1 m); cover RMSE 0.07-0.12 (unchanged: 0.16-0.31).")
    lines = update_limits(test, survey=2017, year=2024, pairs=50, intervals=(7,), extrapolation=False)
    assert lines == [LIMIT_TEXTS["L1"], evidence_line(test),
                     "Updated from the LiDAR map of 2017 to 2024 with the embeddings of both years, by a model "
                     "trained on 50 landscapes flown twice (7 years apart)."]
    assert update_limits(None, survey=2017, year=2024, pairs=4, intervals=(), extrapolation=False)[1] == UNTESTED
    assert update_line(survey=2019, year=2025, pairs=4, intervals=(2, 3, 2), extrapolation=True) == (
        "Updated from the LiDAR map of 2019 to 2025 with the embeddings of both years, by a model trained on 4 "
        "landscapes flown twice (2-3 years apart); 6 years is outside that range: an extrapolation.")
    assert update_line(survey=2019, year=2021, pairs=4, intervals=(), extrapolation=False).endswith(
        "flown twice (their intervals are not recorded).")


def test_a_hazard_map_keeps_the_limits_of_its_structure_map_that_it_lacks() -> None:
    own = hazard_limits(None, layer="forest", field="type", table="types.csv")
    update = update_line(survey=2017, year=2024, pairs=4, intervals=(7,), extrapolation=False)
    assert inherited(own, [LIMIT_TEXTS["L1"], UNTESTED, update]) == [*own, update]
    assert inherited(own, structure_limits(None)) == own  # a structure map of map predict adds nothing
    assert inherited(own, None) == inherited(own, "not a list") == own
