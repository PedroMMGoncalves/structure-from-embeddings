"""The variants file shipped with the package, and the checks of a variants file."""

from __future__ import annotations

from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.experiments.hazard_heads.variants import (
    check_variant,
    hat_name,
    load_catalogue,
)

CONTEXT = ["emb", "type", "ctx", "fire", "terrain"]


def test_the_shipped_variants_are_those_of_the_scratch_battery() -> None:
    catalogue = load_catalogue()
    names = list(catalogue.variants)
    phase1 = ["mlp", "logheight", "closedonly", "q30", "clf_low", "trees1000", "leaves127", "terrain", "balanced",
              "boundary", "q40", "context", "clf4", "context_q30", "traj", "fine10", "fine10_top"]
    assert names[: len(phase1)] == phase1  # the order of the worker and of the report
    assert len(names) == len(phase1) + 29 + 11 + 15 + 1  # phase 2, the runs of 2026-12-04 and 12-05, the retained model
    assert not [n for n in names if n.startswith("cnn")]  # the pilot of a convolutional head is not part of it
    assert catalogue.spec("mlp") == {"kind": "mlp"}
    assert catalogue.spec("leaves127") == {"fits": ["height", "cover"],
                                           "model": {"max_iter": 600, "learning_rate": 0.05, "max_leaf_nodes": 127}}
    assert catalogue.spec("mlp_context") == {"kind": "mlp", "x": CONTEXT, "gb": 14}
    assert catalogue.spec("mlp_context_full") == {"kind": "mlp", "base": "c_", "x": CONTEXT, "gb": 30}
    traj = {"kind": "mlp", "base": "c_", "x": [*CONTEXT, "traj"], "half": True, "needs": ["c_traj.npy"], "gb": 26}
    assert catalogue.spec("mlp_context_traj_full") == traj
    for seed in (1, 2, 3, 4):
        assert catalogue.spec(f"mlp_context_traj_full_s{seed}") == {**traj, "seed": seed}
        assert catalogue.spec(f"mlp_context_full_s{seed}")["seed"] == seed
    assert catalogue.spec("mlp_context_traj_full_q40") == {**traj, "pinball": 0.4}
    assert catalogue.spec("mlp_context_low1_boundary") == {"kind": "mlp", "x": CONTEXT, "bce": 1.0,
                                                           "weight": "boundary", "gb": 9}
    assert catalogue.spec("mlp_s2") == {"kind": "mlp", "seed": 2, "gb": 6}  # the network of seed 2, not Sentinel-2
    assert catalogue.spec("mlp_sentinel2") == {"kind": "mlp", "x": ["s2"], "needs": ["b_baselines.npy"], "gb": 12}
    assert catalogue.spec("mlp_s2_context_full") == {"kind": "mlp", "base": "c_", "x": ["s2", "s2ctx", "chm", "type",
                                                     "fire", "terrain"], "needs": ["c_baselines.npy"], "gb": 16}
    assert catalogue.spec("mlp_ae") == {"kind": "mlp", "x": ["ae"]}
    assert catalogue.spec("mlp_context_nav_s2") == {"kind": "mlp", "base": "bn_", "x": CONTEXT, "seed": 2, "gb": 14}
    assert catalogue.transfer["x_context_traj"] == {"kind": "mlp", "base": "c_", "x": ["emb", "ctx", "traj"],
                                                    "half": True, "transfer": "t_", "gb": 26}
    trajpast = {"kind": "mlp", "base": "c_", "x": [*CONTEXT, "trajpast"], "half": True}
    assert catalogue.spec("mlp_context_trajpast_full") == {**trajpast, "gb": 26}
    assert catalogue.spec("c_context_trajpast_s1") == {**trajpast, "holdout": 100, "gb": 26, "seed": 1}
    assert catalogue.spec("x_context_trajpast") == {"kind": "mlp", "base": "c_", "x": ["emb", "ctx", "trajpast"],
                                                    "half": True, "transfer": "t_", "gb": 26}
    assert catalogue.spec("mlp_context_bt_s2") == {"kind": "mlp", "base": "bt_", "x": CONTEXT, "seed": 2, "gb": 18}
    assert catalogue.spec("mlp_context_r287") == {"kind": "mlp", "base": "c_", "x": CONTEXT, "reserve": 287, "gb": 26}
    assert catalogue.spec("temporal_context_s1")["kind"] == "temporal" and catalogue.spec("temporal_context_s1")["seed"] == 1
    assert catalogue.confirm_table["context + trajectory up to survey, mean of 2 seeds"] == [
        "c_context_trajpast", "c_context_trajpast_s1"]
    assert catalogue.compare.rows["#103 context + trajectory up to survey, 3 seeds (150)"] == [
        "mlp_context_trajpast", "mlp_context_trajpast_s1", "mlp_context_trajpast_s2"]
    assert len(catalogue.compare.pairs) == 8
    assert set(catalogue.transfer_regions.values()) == {"Spain (Castilla y Leon)", "Navarra", "Canary Islands"}
    assert catalogue.reference == {"reference": {"kind": "reference", "reserve": 150}}
    assert list(catalogue.confirm) == ["c_emb", "c_context", "c_context_traj", "c_context_traj_s1", "c_context_traj_q40",
                                     "c_context_trajpast", "c_context_trajpast_s1", "c_temporal", "c_temporal_s1",
                                     "ct_temporal", "ct_temporal_s1"]
    assert all(spec["holdout"] == 100 and spec["base"] in ("c_", "ct_") for spec in catalogue.confirm.values())
    assert catalogue.spec("c_context_traj_q40")["pinball"] == 0.4
    assert catalogue.panel_registry == Path("configs/landscapes.yaml")
    assert catalogue.intervals["panel"].against == "reference (trees, 150 reserve)"
    assert catalogue.intervals["confirm"].rows["context + trajectory (all years, superseded), mean of 2 seeds"] == ["c_context_traj",
                                                                                             "c_context_traj_s1"]


def test_the_retained_model_is_the_temporal_head_on_ct() -> None:
    catalogue = load_catalogue()
    temporal = {"kind": "temporal", "x": CONTEXT, "d": 128, "heads": 4, "layers": 2, "ff": 256, "buffer_rows": 300000,
                "gb": 12}
    assert catalogue.spec("temporal_final_full") == {**temporal, "base": "ct_", "needs": ["ct_seq.npy"], "seed": 0}
    assert catalogue.spec("ct_temporal_s1") == {**temporal, "base": "ct_", "needs": ["ct_seq.npy"], "holdout": 100,
                                                "seed": 1}
    assert catalogue.spec("c_temporal")["base"] == "c_" and catalogue.spec("c_temporal")["holdout"] == 100
    retained = "context + temporal head + targeted (retained), mean of 2 seeds"
    assert catalogue.confirm_table[retained] == ["ct_temporal", "ct_temporal_s1"]
    confirm = catalogue.intervals["confirm"]
    assert confirm.rows[retained] == ["ct_temporal", "ct_temporal_s1"]
    assert (retained, "context + temporal head, mean of 2 seeds") in confirm.pairs
    panel = catalogue.intervals["panel"]
    assert panel.pairs[0] == ("retained: context + temporal head (485 + 180 targeted), seed 0",
                              "S2 analogue: S2 + S2 nbhd + ETH + tabular (485)")
    assert all(name in panel.rows for pair in panel.pairs for name in pair)
    assert panel.rows[panel.pairs[0][0]] == ["temporal_final_full"]


def test_the_late_reserve_landscapes_are_the_15_built_after_the_order() -> None:
    late = load_catalogue().reserve_late
    assert len(late) == 15 and {"p113", "p164", "s125", "s176"} <= set(late)


def test_a_temporal_head_may_be_a_confirmation_but_not_a_transfer() -> None:
    spec = {"kind": "temporal", "base": "ct_", "holdout": 100}
    assert check_variant("v", spec) == spec
    with pytest.raises(ConfigError, match="transfer is a run of the network"):
        check_variant("v", {"kind": "temporal", "transfer": "t_"})


def test_interval_pairs_must_name_rows_of_their_table(tmp_path: Path) -> None:
    path = tmp_path / "v.yaml"
    head = ("registries: {panel: a.yaml, reserve: [b.yaml]}\nreference:\n  ref: {kind: reference, reserve: 2}\n"
            "variants:\n  mlp: {kind: mlp}\nintervals:\n  panel:\n    against: r\n    rows: {r: [ref], n: [mlp]}\n")
    path.write_text(head + "    pairs: [[n, r]]\n", encoding="utf-8")
    assert load_catalogue(path).intervals["panel"].pairs == [("n", "r")]
    path.write_text(head + "    pairs: [[n, absent]]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"intervals.panel.pairs must be"):
        load_catalogue(path)


def test_each_run_has_its_file() -> None:
    catalogue = load_catalogue()
    assert hat_name("reference", catalogue.spec("reference")) == "reserve_hat_150.parquet"
    assert hat_name("mlp", catalogue.spec("mlp")) == "hat_mlp.parquet"
    assert hat_name("c_emb", catalogue.spec("c_emb")) == "confirm_c_emb.parquet"
    assert hat_name("x_emb", catalogue.spec("x_emb")) == "transfer_x_emb.parquet"


def test_a_name_given_twice_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "v.yaml"
    lines = ["registries: {panel: a.yaml, reserve: [b.yaml]}", "reference:", "  ref: {kind: reference, reserve: 2}",
             "variants:", "  mlp_s2: {kind: mlp, seed: 2}", "  mlp_s2: {kind: mlp, x: [s2]}"]
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ConfigError, match="'mlp_s2' is given twice"):
        load_catalogue(path)


@pytest.mark.parametrize(("spec", "message"), [
    ({"fits": ["height"], "colour": "red"}, "unknown key 'colour'"),
    ({"fits": ["height"], "x": ["emb", "soil"]}, "x"),
    ({"fits": ["depth"]}, "fits"),
    ({"kind": "cnn"}, "kind 'cnn'"),
    ({"kind": "mlp", "seed": True}, "seed must be int"),
    ({"kind": "mlp", "base": "d_"}, "base"),
    ({}, "needs fits"),
    ({"kind": "reference"}, "needs reserve"),
    ({"fits": ["height"], "holdout": 10}, "holdout"),
    ({"kind": "mlp", "holdout": 10, "transfer": "t_"}, "not both"),
    ({"kind": "mlp", "transfer": "z_"}, "transfer 'z_'"),
    ({"kind": "mlp", "heads": 4}, "settings of the temporal head"),
])
def test_a_wrong_variant_is_refused(spec: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        check_variant("v", spec)


def test_a_wrong_variants_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        load_catalogue(tmp_path / "absent.yaml")
    path = tmp_path / "v.yaml"
    base = "registries: {panel: a.yaml, reserve: [b.yaml]}\nreference:\n  ref: {kind: reference, reserve: 2}\n"
    path.write_text(base + "variants:\n  ref: {fits: [height]}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="used twice"):
        load_catalogue(path)
    path.write_text(base + "confirm_table:\n  row: [absent]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown runs"):
        load_catalogue(path)
    path.write_text(base + "intervals:\n  panel: {against: other, rows: {a: [ref]}}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="against"):
        load_catalogue(path)
    path.write_text(base, encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown variant 'nothing'"):
        load_catalogue(path).spec("nothing")


def test_every_row_that_reads_years_after_the_survey_says_superseded() -> None:
    """A row holding a `traj` variant (every year 2017-2025) is labelled superseded in every table (#103)."""
    catalogue = load_catalogue()

    def all_years(names: list[str]) -> bool:
        return any("traj" in name and "trajpast" not in name for name in names)

    tables = [catalogue.confirm_table, catalogue.compare.rows,
              *(table.rows for table in catalogue.intervals.values())]
    for rows in tables:
        for label, names in rows.items():
            assert ("superseded" in label) == all_years(list(names)), label

