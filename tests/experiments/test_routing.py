from structure_from_embeddings.experiments.routing import (
    EXPERIMENTS,
    ROUTING,
    kinds_for,
    map_kind,
    routing_record,
    seeds_record,
)


def test_every_experiment_has_a_routing_rule() -> None:
    assert set(ROUTING) == set(EXPERIMENTS) and len(EXPERIMENTS) == 14
    assert set(ROUTING.values()) == {"every", "trees", "single"}


def test_kinds_follow_the_rule_of_each_experiment() -> None:
    assert kinds_for("unseen", ["ridge", "mlp"]) == ("ridge", "mlp")
    assert kinds_for("layers", ["ridge", "mlp"]) == ("trees",)
    assert kinds_for("classes", ["mlp"]) == ("mlp",)
    assert kinds_for("classes", ["ridge"]) == ("trees",)
    assert kinds_for("calibration", ["net", "mlp"]) == ("trees",)
    assert map_kind(["ridge", "trees"]) == "trees" and map_kind(["mlp", "net"]) == "mlp"


def test_records_list_each_requested_experiment_once() -> None:
    record = routing_record(["unseen", "classes", "unseen"], ["ridge", "trees"])
    assert record == {"unseen": ["ridge", "trees"], "classes": ["trees"], "maps": "trees"}
    assert seeds_record(["unseen", "layers", "scaling", "layers"]) == {
        "typology": 0,
        "unseen": {"training_sample": 0, "block_bootstrap": 1977},
        "layers": {"block_folds": [1977, 2024, 2025]},
        "scaling": {"landscape_draws": 1977},
    }
