"""The evaluate commands, run through the CLI on the synthetic landscapes."""

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.base.errors import MissingDependencyError
from structure_from_embeddings.cli import app
from structure_from_embeddings.figures import structure


def _registry(tmp_path: Path) -> Path:
    path = tmp_path / "landscapes.yaml"
    path.write_text(
        "landscapes:\n"
        "  north: {label: North, year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {label: Centre, year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        "  south: {label: South, year: 2024, bbox: [-8.1, 38.0, -8.0, 38.1]}\n"
        "  absent: {label: Absent, year: 2024, bbox: [-7.1, 38.0, -7.0, 38.1]}\n",
        encoding="utf-8",
    )
    return path


def test_cli_evaluate_runs_and_reports_data_errors(data_root, tmp_path) -> None:
    pytest.importorskip("matplotlib")
    registry = str(_registry(tmp_path))
    output = tmp_path / "out"
    ok = CliRunner().invoke(
        app,
        ["evaluate", "structure", "north", "centre", "south", "--experiments", "unseen,curve", "--models", "ridge",
         "--registry", registry, "--data-root", str(data_root), "--output", str(output), "--save-cells"],
    )
    assert ok.exit_code == 0, ok.output
    for name in ("results.csv", "summary.txt", "manifest.json", "curve.png", "maps_north.png",
                 "cells.parquet", "types.csv"):
        assert (output / name).is_file(), name
    scores = pd.read_csv(output / "results.csv")
    assert set(scores["experiment"]) == {"unseen", "unseen-strata", "curve"}
    assert "Unseen landscape, RMSE" in (output / "summary.txt").read_text(encoding="utf-8")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "evaluate structure"
    assert manifest["status"] == "success"
    assert set(manifest["inputs"]) == {"north", "centre", "south"}
    assert manifest["config"]["buffer_m"] == 500.0
    assert manifest["config"]["experiments"] == ["unseen", "curve"]
    assert any("no field validation" in w for w in manifest["warnings"])
    assert {"results", "summary", "curve", "maps_north", "cells", "types"} <= set(manifest["outputs"])
    assert manifest["seeds"]["unseen"] == {"training_sample": 0, "block_bootstrap": 1977}
    assert manifest["routing"] == {"unseen": ["ridge"], "curve": ["ridge"], "maps": "ridge"}
    assert manifest["parameters"]["n_boot"] == 500 and manifest["arguments"]["save_cells"] is True
    cells = pd.read_parquet(output / "cells.parquet")
    assert list(cells.columns) == [
        "experiment", "landscape", "model", "cell_id", "row", "col", "cover", "height", "shrub",
        "stype", "pred_cover", "pred_height", "pred_shrub", "pred_stype",
    ]
    assert list(dict.fromkeys(cells["landscape"])) == ["north", "centre", "south"]
    assert set(cells["experiment"]) == {"unseen"} and set(cells["model"]) == {"ridge"}
    types = pd.read_csv(output / "types.csv")
    assert list(types.columns) == ["stype", "cells", "height", "cover", "shrub"]
    missing = CliRunner().invoke(
        app,
        ["evaluate", "structure", "absent", "north", "--registry", registry, "--data-root", str(data_root),
         "--output", str(tmp_path / "bad")],
    )
    assert missing.exit_code == 3
    unknown = CliRunner().invoke(
        app, ["evaluate", "structure", "nowhere", "--registry", registry, "--data-root", str(data_root)]
    )
    assert unknown.exit_code == 2
    magic = CliRunner().invoke(
        app,
        ["evaluate", "structure", "--experiments", "magic", "--registry", registry, "--data-root", str(data_root),
         "--output", str(tmp_path / "magic")],
    )
    assert magic.exit_code == 2 and "unknown experiment" in magic.output
    assert not (tmp_path / "magic").exists()  # a rejected plan writes nothing
    cells_alone = CliRunner().invoke(
        app,
        ["evaluate", "structure", "--experiments", "within", "--save-cells", "--registry", registry,
         "--data-root", str(data_root), "--output", str(tmp_path / "within")],
    )
    assert cells_alone.exit_code == 2 and "--save-cells needs" in cells_alone.output
    assert not (tmp_path / "within").exists()
    no_test_only = CliRunner().invoke(
        app,
        ["evaluate", "structure", "north", "centre", "south", "--experiments", "transfer", "--registry", registry,
         "--data-root", str(data_root), "--output", str(tmp_path / "late")],
    )
    assert no_test_only.exit_code == 2 and "needs test-only" in no_test_only.output
    assert not (tmp_path / "late").exists()  # the plan refuses it before the run opens


def test_cli_evaluate_without_matplotlib_writes_scores_and_skips_figures(
    data_root, tmp_path, monkeypatch
) -> None:
    pytest.importorskip("matplotlib")
    def missing():
        raise MissingDependencyError("matplotlib", "figures", "the figures")

    monkeypatch.setattr(structure, "pyplot", missing)
    output = tmp_path / "plain"
    result = CliRunner().invoke(
        app,
        ["evaluate", "structure", "north", "centre", "south", "--experiments", "curve", "--models", "ridge",
         "--registry", str(_registry(tmp_path)), "--data-root", str(data_root), "--output", str(output)],
    )
    assert result.exit_code == 0, result.output
    assert "figures skipped" in result.output
    for name in ("results.csv", "summary.txt", "manifest.json"):
        assert (output / name).is_file(), name
    assert not (output / "curve.png").exists()


def test_cli_evaluate_keeps_registry_test_only_landscapes_out_of_training(
    data_root, tmp_path
) -> None:
    pytest.importorskip("matplotlib")
    registry = tmp_path / "flagged.yaml"
    registry.write_text(
        "landscapes:\n"
        "  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        "  south: {year: 2024, bbox: [-8.1, 38.0, -8.0, 38.1], test_only: true}\n",
        encoding="utf-8",
    )
    output = tmp_path / "flagged"
    result = CliRunner().invoke(
        app,
        ["evaluate", "structure", "--experiments", "unseen,transfer", "--models", "ridge",
         "--registry", str(registry), "--data-root", str(data_root), "--output", str(output)],
    )
    assert result.exit_code == 0, result.output
    scores = pd.read_csv(output / "results.csv")
    assert set(scores.loc[scores["experiment"] == "unseen", "test"]) == {"north", "centre"}
    assert set(scores.loc[scores["experiment"] == "transfer", "test"]) == {"south"}
    assert (output / "maps_south.png").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["test_only"] == ["south"]


def _space_cells() -> pd.DataFrame:
    # Landscape a: 10 closed, tall pine (group 2), predicted right. Landscape b: 6 closed, low (group 4)
    # predicted tall (group 2, wrong) and 4 open, low (group 3) predicted right.
    a = pd.DataFrame({"landscape": "a", "cover": 0.8, "height": 12.0, "pred_cover": 0.8, "pred_height": 12.0},
                     index=range(10))
    b = pd.DataFrame({"landscape": "b", "cover": [0.8] * 6 + [0.3] * 4, "height": 5.0,
                      "pred_cover": [0.8] * 6 + [0.3] * 4, "pred_height": [12.0] * 6 + [5.0] * 4})
    cells = pd.concat([a, b], ignore_index=True)
    cells["cell_id"] = [f"{name}:r{i}:c0" for i, name in enumerate(cells["landscape"])]
    cells["forest_type"] = "maritime_pine"
    return cells


def test_evaluate_hazard_scores_saved_cells(tmp_path: Path) -> None:
    cells = tmp_path / "cells.parquet"
    _space_cells().to_parquet(cells, index=False)
    # scoring saved cells reads no registry: an absent one is not an error
    result = CliRunner().invoke(app, ["evaluate", "hazard", "--cells", str(cells), "--output", str(tmp_path / "out"),
                                      "--bootstrap", "50", "--registry", str(tmp_path / "absent.yaml")])
    assert result.exit_code == 0, result.output
    for name in ("results.csv", "landscapes.csv", "confusion.csv", "summary.txt", "manifest.json"):
        assert (tmp_path / "out" / name).is_file()
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seeds"] == {"bootstrap": 2027, "training_sample": 0}
    assert manifest["command"] == "evaluate hazard" and manifest["warnings"] == []
    assert set(manifest["inputs"]) == {"cells"}
    assert {"results", "landscapes", "confusion", "summary"} <= set(manifest["outputs"])
    assert manifest["parameters"] == {"cover_cuts": [0.4, 0.5, 0.6], "height_cuts": [6.0, 8.0, 10.0]}


def test_evaluate_update_records_its_run_and_an_error_after_the_run_opens(tmp_path: Path) -> None:
    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  a: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", "update", "--pair-suffix", "_2017", "--registry", str(registry),
                                      "--data-root", str(tmp_path / "data"), "--output", str(tmp_path / "out")])
    assert result.exit_code == 3 and "no built pair" in result.output
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "evaluate update" and manifest["status"] == "error"
    assert manifest["extra"]["exception_type"] == "DataError"
    assert manifest["config"]["targets"] == ["cover", "height", "shrub"]
    assert any("no field validation" in w for w in manifest["warnings"])
    # an unreadable registry is refused before the run opens
    absent = CliRunner().invoke(app, ["evaluate", "update", "--pair-suffix", "_2017", "--registry",
                                      str(tmp_path / "absent.yaml"), "--output", str(tmp_path / "none")])
    assert absent.exit_code == 2 and not (tmp_path / "none").exists()


@pytest.mark.parametrize(("options", "message"), [
    (["--test", "later"], "space or time"),
    (["--test", "time"], "--cells"),
    (["--test", "time", "--cells", "{cells}", "--forest", "palm"], "palm"),
    (["--test", "space", "--registry", "{registry}", "--data-root", "{data_root}", "--predictors", "lidar"],
     "lidar"),
])
def test_hazard_argument_errors_exit_2(options: list[str], message: str, data_root, tmp_path: Path) -> None:
    """A bad --test, --test time without --cells, an unknown --forest and an unknown --predictors are
    configuration errors (exit 2), refused before the output folder is made."""
    cells = tmp_path / "cells.parquet"
    _space_cells().to_parquet(cells, index=False)
    fill = {"cells": str(cells), "registry": str(_registry(tmp_path)), "data_root": str(data_root)}
    result = CliRunner().invoke(app, ["evaluate", "hazard", *(o.format(**fill) for o in options),
                                      "--output", str(tmp_path / "out")])
    assert result.exit_code == 2, result.output
    assert message in result.output
    assert not (tmp_path / "out").exists()


def test_fuels_rejects_an_unknown_reading(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["evaluate", "fuels", "--reading", "canopy", "--registry",
                                      str(_registry(tmp_path)), "--data-root", str(tmp_path / "data"),
                                      "--output", str(tmp_path / "out")])
    assert result.exit_code == 2, result.output
    assert "--reading must be one of all, vegetation, first" in result.output
    assert not (tmp_path / "out").exists()


def test_manifest_lists_every_table_read(data_root, tmp_path: Path) -> None:
    """The manifest's inputs name the main table of each landscape and each side table a branch reads."""
    import shutil

    from structure_from_embeddings.data.landscapes import load_registry
    from structure_from_embeddings.experiments.structure.run import _inputs, plan_structure

    names = ("north", "centre", "south")
    root = tmp_path / "data"
    for name in names:
        (root / name).mkdir(parents=True)
        shutil.copy(data_root / name / "table_40m.csv", root / name / "table_40m.csv")
        cells = pd.read_csv(root / name / "table_40m.csv", usecols=["cell_id"])
        cells.assign(cos_n4="5.1.2.1").to_parquet(root / name / "reference_40m.parquet", index=False)
        for side in ("baselines_40m.csv", "extra_40m.csv"):
            (root / name / side).write_text("cell_id\n", encoding="utf-8")
    (root / "cos.gpkg").write_bytes(b"")
    registry = _registry(tmp_path)
    hazard_run = CliRunner().invoke(app, [
        "evaluate", "hazard", "--registry", str(registry), "--data-root", str(root), "--model", "ridge",
        "--bootstrap", "20", "--output", str(tmp_path / "hazard")])
    assert hazard_run.exit_code == 0, hazard_run.output
    manifest = json.loads((tmp_path / "hazard" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["inputs"]) == {*names, *(f"{n}/reference" for n in names)}
    chosen = [load_registry([registry])[name] for name in names]
    plan = plan_structure(chosen, experiments=("baselines", "features", "landcover"), models=("ridge",),
                          test_only=("south",), cos_path=root / "cos.gpkg", data_root=root)
    listed = _inputs(plan, root, chosen[:2], chosen)
    assert set(listed) == {*names, "north/baselines", "centre/baselines", *(f"{n}/features" for n in names), "cos"}
    assert listed["cos"] == root / "cos.gpkg" and listed["north/features"] == root / "north" / "extra_40m.csv"
