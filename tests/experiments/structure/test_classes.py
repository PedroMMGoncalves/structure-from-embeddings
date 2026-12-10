import numpy as np
import pytest

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import classes


def test_confident_scores_rank_cells_by_probability() -> None:
    truth = np.array([0, 1, 1, 0])
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.55, 0.45]])
    scores = classes._confident_scores(truth, proba, np.array([0, 1]), (0.5,), 0.9)
    # guesses 0, 1, 0, 0: three right; the two most confident cells are both right
    assert scores["exact"] == pytest.approx(0.75)
    assert scores["accuracy_top50"] == pytest.approx(1.0)
    assert scores["share_at_90"] == pytest.approx(0.5)


def test_coarse_classes_scores_six_types_and_three_groups(data) -> None:
    results = classes.coarse_classes(
        data, embedding_columns(data), test_only=["south"], max_train_cells=300
    )
    assert set(results["experiment"]) == {"classes"}
    assert set(results["test"]) == {"north", "centre", "south"}
    targets = set(results["target"])
    assert any(t.endswith("types") for t in targets) and any(t.endswith("cover groups") for t in targets)
    accuracy = results[results["metric"].isin(["exact", "accuracy_top60", "share_at_90"])]["value"]
    assert accuracy.between(0.0, 1.0).all()
    with pytest.raises(Exception, match="probabilities"):
        classes.coarse_classes(data, embedding_columns(data), kind="ridge")


def test_classes_records_the_type_to_group_map(data, landscapes, data_root, tmp_path) -> None:
    # a cell's cover group is the group of its structure type's mean cover, over every landscape that may train
    # (the held-out one included); the map is returned with the scores and recorded in the run's parameters
    from structure_from_embeddings.data.targets import COVER_GROUPS, GROUP_NAMES, type_groups
    from structure_from_embeddings.experiments.structure.run import plan_structure, run_structure

    groups = type_groups(data[data["landscape"].isin(["north", "centre"])])
    expected = {str(c): GROUP_NAMES[groups[c]] for c in sorted(int(c) for c in data["stype"].unique())}
    results = classes.coarse_classes(data, embedding_columns(data), test_only=["south"], max_train_cells=300)
    assert results.attrs["cover_group_of_type"] == expected
    assert set(expected.values()) <= set(GROUP_NAMES) and len(set(expected.values())) > 1

    plan = plan_structure(landscapes, experiments=("classes",), models=("trees",), test_only=("south",),
                          cos_path="unused.gpkg", data_root=data_root)
    run = run_structure(plan, data_root, max_train_cells=300, log=lambda _text: None)
    # the run's types are those of the landscapes that may train (north and centre): the map follows their means
    by_mean = np.digitize(run.types["cover"].to_numpy(), COVER_GROUPS)
    assert run.parameters["cover_group_of_type"] == {
        "classes": {str(int(t)): GROUP_NAMES[g] for t, g in zip(run.types.index, by_mean, strict=True)}
    }
    assert run.parameters["max_train_cells"] == 300  # the records of run_records are kept

    # the command writes the map into the manifest's parameters
    import json

    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app

    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n" + "".join(
        f"  {ls.name}: {{year: {ls.year}, bbox: [{', '.join(str(v) for v in ls.bbox)}]}}\n" for ls in landscapes
    ), encoding="utf-8")
    output = tmp_path / "out"
    ran = CliRunner().invoke(app, ["evaluate", "structure", "--experiments", "classes", "--models", "trees",
                                   "--test-only", "south", "--max-train-cells", "300", "--registry", str(registry),
                                   "--data-root", str(data_root), "--output", str(output)])
    assert ran.exit_code == 0, ran.output
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parameters"]["cover_group_of_type"] == run.parameters["cover_group_of_type"]
