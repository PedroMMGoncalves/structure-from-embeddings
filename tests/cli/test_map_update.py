"""`sfe map train-update --test` and `sfe map update` with the run contract, on a synthetic workspace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app
from structure_from_embeddings.maps.limits import UNTESTED, evidence_line
from structure_from_embeddings.maps.update import UNTESTED_UPDATE, load_update

from ..update_data import MAP_YEAR, flown_twice_workspace
from .helpers import plain

rasterio = pytest.importorskip("rasterio")


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, object]:
    return flown_twice_workspace(tmp_path / "ws")


def _common(workspace: dict[str, object]) -> list[str]:
    return ["--registry", str(workspace["registry"]), "--data-root", str(workspace["data_root"])]


def _train(workspace: dict[str, object], output: Path, *extra: str) -> object:
    return CliRunner().invoke(app, ["map", "train-update", "--output", str(output), "--pair-suffix", "_2017",
                                    *_common(workspace), "--model", "ridge", *extra])


def _update(workspace: dict[str, object], model: Path, output: Path, *, year: int = MAP_YEAR,
            run: Path | None = None) -> object:
    root = ["--run-dir", str(run), "--progress", "events"] if run is not None else []
    json_out = ["--json-out", str(run / "update.json")] if run is not None else []
    return CliRunner().invoke(app, [*root, "map", "update", "solo", "--year", str(year), "--model-file", str(model),
                                    "--output", str(output), *_common(workspace), *json_out])


def test_train_update_keeps_its_unseen_pair_test_in_the_model_file(workspace, tmp_path: Path) -> None:
    import joblib

    tested = tmp_path / "tested.joblib"
    result = _train(workspace, tested, "--test", "unseen")
    assert result.exit_code == 0, result.output
    # p3 and p4 lie 300 m apart: at the default gap of 5 km they form one cluster, tested together
    assert "unseen-pair test on 4 landscapes flown twice (leave one cluster of pairs out)" in result.output
    _model, test = load_update(tested)
    assert test is not None and test["kind"] == "update" and test["landscapes"] == ["p1", "p2", "p3", "p4"]
    manifest = json.loads(tested.with_name("tested.manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["test"] == "unseen"
    plain = tmp_path / "plain.joblib"
    untested = _train(workspace, plain)
    assert untested.exit_code == 0
    assert set(joblib.load(plain)) == {"format", "model"}  # without --test: the file, manifest and messages as before
    assert "unseen-pair test" not in untested.output
    assert "test" not in json.loads(plain.with_name("plain.manifest.json").read_text(encoding="utf-8"))["config"]
    wrong = _train(workspace, tmp_path / "wrong.joblib", "--test", "space")
    assert wrong.exit_code == 2 and "--test must be unseen or none" in wrong.output


def test_two_pairs_give_an_untested_model_with_a_warning(tmp_path: Path) -> None:
    small = flown_twice_workspace(tmp_path / "small", pairs=2)
    output = tmp_path / "two.joblib"
    result = _train(small, output, "--test", "unseen")
    assert result.exit_code == 0, result.output
    assert "warning: 2 landscapes flown twice: the update model can be trained but not tested" in result.output
    assert load_update(output)[1] is None
    manifest = json.loads(output.with_name("two.manifest.json").read_text(encoding="utf-8"))
    assert manifest["warnings"][0].startswith("2 landscapes flown twice")


def test_map_update_follows_the_run_contract_and_records_test_and_limits(workspace, tmp_path: Path) -> None:
    model = tmp_path / "update.joblib"
    assert _train(workspace, model, "--test", "unseen").exit_code == 0
    output = tmp_path / "maps" / "solo 2024.tif"
    run = tmp_path / "maps" / "solo 2024_run"
    result = _update(workspace, model, output, run=run)
    assert result.exit_code == 0, result.output
    made = json.loads((run / "update.json").read_text(encoding="utf-8"))
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert {key: Path(path) for key, path in made["outputs"].items()} == {"map": output,
                                                                         "sidecar": output.with_suffix(".json")}
    assert made["limits"] == sidecar["limits"] and len(made["limits"]) == 3
    assert made["limits"][1] == evidence_line(load_update(model)[1]) and made["test"] == sidecar["test"]
    assert made["summary"][0] == "solo: the LiDAR map of 2017 updated to 2024 (7 years), grid EPSG:25830"
    assert made["summary"][3].startswith("unseen-pair test on 4 landscapes") and len(made["summary"]) <= 6
    assert made["warnings"] == []
    with rasterio.open(output) as raster:
        assert [raster.tags()[f"LIMITS_{i}"] for i in (1, 2, 3)] == made["limits"]
    events = [json.loads(line) for line in (run / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    phases = [(e["done"], e["total"]) for e in events if e["event"] == "progress" and e["phase"] == "update map"]
    assert phases == [(0, 3), (1, 3), (2, 3), (3, 3)]
    manifest = json.loads(output.with_name("solo 2024.manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["inputs"]) == {"model_file", "table"} and manifest["status"] == "success"
    # the same request again: kept, not made again
    written = output.stat().st_mtime_ns
    again = _update(workspace, model, output, run=run)
    assert again.exit_code == 0, again.output
    assert "finished in an earlier run with the same values" in again.output and output.stat().st_mtime_ns == written
    # other values in the same run folder: refused, naming them
    other = _update(workspace, model, output, year=2023, run=run)
    assert other.exit_code == 2 and "made with other values of year:" in plain(other.output)


def test_map_update_gives_the_errors_of_tool_3_6(workspace, tmp_path: Path) -> None:
    from dataclasses import replace

    from structure_from_embeddings.maps.update import save_update_model

    model = tmp_path / "update.joblib"
    assert _train(workspace, model).exit_code == 0
    before = _update(workspace, model, tmp_path / "solo_2016.tif", year=2016)
    assert before.exit_code == 2
    assert "Year 2016 is before the LiDAR year 2017 of solo" in before.output
    trained, _test = load_update(model)
    partial = save_update_model(replace(trained, models={k: v for k, v in trained.models.items() if k != "shrub"}),
                                tmp_path / "partial.joblib")
    lacking = _update(workspace, partial, tmp_path / "solo_2024.tif")
    assert lacking.exit_code == 3 and "The update model has no model for shrub" in lacking.output


def test_an_untested_model_is_used_and_says_so(workspace, tmp_path: Path) -> None:
    model = tmp_path / "update.joblib"
    assert _train(workspace, model).exit_code == 0
    output = tmp_path / "solo_2024.tif"
    run = tmp_path / "solo_2024_run"
    result = _update(workspace, model, output, run=run)
    assert result.exit_code == 0, result.output
    made = json.loads((run / "update.json").read_text(encoding="utf-8"))
    assert made["warnings"] == [UNTESTED_UPDATE] and made["limits"][1] == UNTESTED and made["test"] is None
    assert f"warning: {UNTESTED_UPDATE}" in result.output


def test_the_hazard_map_of_an_updated_map_carries_its_update_line(workspace, tmp_path: Path) -> None:
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    model = tmp_path / "update.joblib"
    assert _train(workspace, model, "--test", "unseen").exit_code == 0
    structure = tmp_path / "solo_2024.tif"
    assert _update(workspace, model, structure).exit_code == 0
    forest = tmp_path / "stands.gpkg"
    gpd.GeoDataFrame({"kind": ["P"]}, geometry=[box(600_000, 4_717_600, 602_400, 4_720_000)],
                     crs="EPSG:25830").to_file(forest, layer="stands", driver="GPKG", engine="pyogrio")
    table = tmp_path / "stands.csv"
    table.write_text("value,hazard_type\nP,maritime_pine\n", encoding="utf-8")
    hazard = tmp_path / "solo_hazard.tif"
    result = CliRunner().invoke(app, ["map", "hazard", "--structure", str(structure), "--forest", str(forest),
                                      "--forest-field", "kind", "--forest-table", str(table), "--output", str(hazard)])
    assert result.exit_code == 0, result.output
    updated = json.loads(structure.with_suffix(".json").read_text(encoding="utf-8"))
    sidecar = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(sidecar["limits"]) == 6 and sidecar["limits"][3] == updated["limits"][1]  # the update model's test
    assert sidecar["limits"][5] == updated["limits"][2] and sidecar["year"] == MAP_YEAR
    assert sidecar["test"]["kind"] == "update"


def test_an_update_model_that_could_not_be_tested_says_why_in_its_file_and_in_its_maps(workspace,
                                                                                        tmp_path: Path) -> None:
    # review R2-6: one cluster at the gap in use; the model is saved untested, with the reason, which its maps give
    from structure_from_embeddings.maps.update import load_update_record

    model = tmp_path / "one_cluster.joblib"
    result = _train(workspace, model, "--test", "unseen", "--cluster-km", "20")
    assert result.exit_code == 0, result.output
    assert "warning: the 4 landscapes flown twice form one cluster of pairs closer than 20 km" in plain(result.output)
    _trained, test, reason = load_update_record(model)
    assert test is None and reason is not None and reason.startswith("the 4 landscapes flown twice form one cluster")
    output = tmp_path / "maps" / "solo.tif"
    updated = _update(workspace, model, output)
    assert updated.exit_code == 0, updated.output
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["test"] is None and sidecar["untested_reason"] == reason
    assert UNTESTED_UPDATE not in plain(updated.output) and reason in plain(updated.output)


def test_the_manifest_of_a_tested_update_model_records_its_clusters(workspace, tmp_path: Path) -> None:
    # review R2-10c: the clusters of the unseen-pair test were in the model file only; its manifest records them too
    model = tmp_path / "tested.joblib"
    assert _train(workspace, model, "--test", "unseen").exit_code == 0
    test = load_update(model)[1]
    parameters = json.loads(model.with_name("tested.manifest.json").read_text(encoding="utf-8"))["parameters"]
    assert parameters == {"cluster_km": 5.0, "clusters": test["clusters"]}
    assert sorted(map(sorted, test["clusters"])) == [["p1"], ["p2"], ["p3", "p4"]]
    plain = tmp_path / "plain.joblib"
    assert _train(workspace, plain).exit_code == 0
    assert json.loads(plain.with_name("plain.manifest.json").read_text(encoding="utf-8"))["parameters"] == {}

