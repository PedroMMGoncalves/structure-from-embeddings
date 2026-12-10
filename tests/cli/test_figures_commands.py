"""The figures commands, run through the CLI on small result tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.cli import app

from .helpers import plain

pytest.importorskip("matplotlib")


NAMES = ("north", "centre", "south")


def _row(experiment: str, test: str, predictors: str, model: str, k: int, target: str, metric: str,
         value: float) -> dict:
    return {"experiment": experiment, "test": test, "predictors": predictors, "model": model, "k": k,
            "target": target, "metric": metric, "value": value, "low": np.nan, "high": np.nan}


def _spatial(tmp_path) -> pd.DataFrame:
    rows = []
    for test in ("a", "b"):
        for label, value in (("embeddings", 0.68), ("per-cell network", 0.72), ("cnn 15x15 cells", 0.71)):
            rows += [_row("spatial", test, label, "x", 1, "stype", "exact", value),
                     _row("spatial", test, label, "x", 1, "height", "rmse", 3.0)]
    (tmp_path / "spatial").mkdir()
    table = pd.DataFrame(rows)
    table.to_csv(tmp_path / "spatial" / "results.csv", index=False)
    return table


def _scaling(tmp_path, name: str = "scaling") -> str:
    rows = []
    for k in (6, 12, 25):
        for draw in (1, 2):
            for test in (*NAMES, "isle"):
                for target, metric, value in (("cover", "rmse", 0.2 - k / 1000), ("height", "rmse", 4 - k / 100),
                                              ("stype", "exact", 0.5 + k / 100)):
                    rows.append(_row("scaling", test, f"draw {draw}", "trees", k, target, metric, value))
    rows.append(_row("scaling-origin", "north", "draw 1", "trees", 6, "stype", "exact", 0.0))  # left out
    folder = tmp_path / name
    folder.mkdir()
    pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)
    return str(folder)


def _unseen(tmp_path) -> str:
    rows = [_row("unseen", test, "embeddings", model, 2, target, metric, value)
            for test in NAMES for model in ("ridge", "trees")
            for target, metric, value in (("cover", "rmse", 0.15), ("height", "rmse", 3.5), ("stype", "exact", 0.6))]
    folder = tmp_path / "unseen"
    folder.mkdir()
    pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)
    return str(folder)


def _registry(tmp_path) -> str:
    path = tmp_path / "panel.yaml"
    path.write_text(
        "landscapes:\n"
        "  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        "  south: {year: 2024, bbox: [-8.1, 38.0, -8.0, 38.1]}\n",
        encoding="utf-8",
    )
    return str(path)


def test_a_missing_input_names_the_command_that_writes_it(tmp_path) -> None:
    absent = tmp_path / "none"
    for command, writer in ((["figures", "curve", "--run", str(absent)], "sfe evaluate structure --experiments curve"),
                            (["figures", "attribution", "--run", str(absent)], "sfe evaluate attribution"),
                            (["figures", "model-heads", "--spatial", str(absent)], "sfe evaluate spatial"),
                            (["figures", "prediction", "--map", str(absent / "map.tif")], "sfe map predict")):
        result = CliRunner().invoke(app, [*command, "--output", str(tmp_path / "x.png")])
        assert result.exit_code == 3, result.output
        assert f"written by {writer}" in result.output
    _spatial(tmp_path)
    wrong = CliRunner().invoke(app, ["figures", "map-age", "--run", str(tmp_path / "spatial"),
                                     "--output", str(tmp_path / "x.png")])
    assert wrong.exit_code == 3 and "has no trajectory rows" in wrong.output
    assert not (tmp_path / "x.png").exists()


def test_model_heads_command_adds_the_mlp_rows(tmp_path) -> None:
    _spatial(tmp_path)
    output = tmp_path / "heads.png"
    result = CliRunner().invoke(app, ["figures", "model-heads", "--spatial", str(tmp_path / "spatial"),
                                      "--mlp", _unseen(tmp_path), "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert output.is_file()  # no mlp rows in the unseen run: the figure keeps the spatial heads


def test_scaling_figures_by_region_with_a_reference_run(tmp_path) -> None:
    registry = _registry(tmp_path)
    scaling = _scaling(tmp_path)
    output = tmp_path / "scaling.png"
    drawn = CliRunner().invoke(app, ["figures", "scaling", "--run", scaling, "--region", f"Panel={registry}",
                                     "--reference", f"Panel={_unseen(tmp_path)}", "--output", str(output)])
    assert drawn.exit_code == 0, drawn.output
    assert output.is_file()
    unknown = CliRunner().invoke(app, ["figures", "scaling", "--run", scaling, "--region", f"Panel={registry}",
                                       "--reference", f"Spain={tmp_path / 'unseen'}", "--output", str(output)])
    assert unknown.exit_code == 2 and "names no --region" in unknown.output
    malformed = CliRunner().invoke(app, ["figures", "scaling", "--run", scaling, "--region", registry,
                                         "--output", str(output)])
    assert malformed.exit_code == 2 and "LABEL=REGISTRY" in malformed.output
    regions = CliRunner().invoke(app, ["figures", "scaling-regions", "--pool", f"Portugal={scaling}",
                                       "--pool", f"Spain={_scaling(tmp_path, 'spain')}", "--region",
                                       f"Panel={registry}", "--output", str(tmp_path / "regions.png")])
    assert regions.exit_code == 0, regions.output
    assert (tmp_path / "regions.png").is_file()


def test_scaling_regions_takes_at_most_four_pools(tmp_path) -> None:
    scaling = _scaling(tmp_path)
    pools = [arg for label in "ABCDE" for arg in ("--pool", f"{label}={scaling}")]
    result = CliRunner().invoke(app, ["figures", "scaling-regions", *pools, "--region", f"Panel={_registry(tmp_path)}",
                                      "--output", str(tmp_path / "regions.png")])
    assert result.exit_code == 2
    assert "at most 4" in result.output
    assert not (tmp_path / "regions.png").exists()
    four = CliRunner().invoke(app, ["figures", "scaling-regions", *pools[:8], "--region",
                                    f"Panel={_registry(tmp_path)}", "--output", str(tmp_path / "regions.png")])
    assert four.exit_code == 0, four.output


def test_map_age_and_attribution_from_their_runs(tmp_path, monkeypatch) -> None:
    from structure_from_embeddings.experiments import attribution

    rows = [_row("trajectory", test, strategy, "trees", k, target, "rmse", value)
            for test in ("p1", "p2", "p3") for k in (0, 3, 7)
            for strategy, value in (("update", 0.1 + k / 100), ("embeddings", 0.2), ("persistence", 0.3))
            for target in ("cover (changed)", "height (changed)")]
    (tmp_path / "trajectory").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "trajectory" / "results.csv", index=False)
    age = CliRunner().invoke(app, ["figures", "map-age", "--run", str(tmp_path / "trajectory"),
                                   "--output", str(tmp_path / "age.png")])
    assert age.exit_code == 0, age.output
    assert (tmp_path / "age.png").is_file()

    seen: list[pd.DataFrame] = []
    refits: list[object] = []
    grouped: list[object] = []

    def partition(blocks, responses, crs_of=None, clusters=None):  # the fits are the attribution test's
        seen.append(blocks)
        refits.append(crs_of)
        grouped.append(clusters)
        groups = ("vegetation", "climate", "soil", "terrain", "novelty")
        names = ["all", *(f"{g} alone" for g in groups), *(f"all but {g}" for g in groups)]
        return pd.DataFrame([{"response": r, "predictors": n, "r2": 0.3} for r in responses for n in names])

    monkeypatch.setattr(attribution, "partition", partition)
    (tmp_path / "attribution").mkdir()
    pd.DataFrame({"landscape": ["a", "b", "c"], "err_height": [1.0, 2.0, 3.0], "veg_height": [1.0, 10.0, 20.0],
                  "type_right": [0.5, 0.6, 0.7]}).to_csv(tmp_path / "attribution" / "blocks.csv", index=False)
    drawn = CliRunner().invoke(app, ["figures", "attribution", "--run", str(tmp_path / "attribution"),
                                     "--output", str(tmp_path / "attribution.png")])
    assert drawn.exit_code == 0, drawn.output
    assert (tmp_path / "attribution.png").is_file()
    # blocks written before relative errors existed get them, with the height floor of 2 m
    assert seen[0]["rel_err_height"].tolist() == [0.5, 0.2, 0.15]
    assert refits == [None]  # blocks written before their CRS was recorded: one CRS
    # review R6: the refit measures its buffer in the CRS each block records
    blocks = pd.read_csv(tmp_path / "attribution" / "blocks.csv").assign(crs=["EPSG:3763", "EPSG:3763",
                                                                              "EPSG:25829"])
    blocks.to_csv(tmp_path / "attribution" / "blocks.csv", index=False)
    drawn = CliRunner().invoke(app, ["figures", "attribution", "--run", str(tmp_path / "attribution"),
                                     "--output", str(tmp_path / "attribution.png")])
    assert drawn.exit_code == 0, drawn.output
    assert refits[1] == {"a": "EPSG:3763", "b": "EPSG:3763", "c": "EPSG:25829"}
    # issue #89: and its folds deal the clusters each block records
    assert grouped == [None, None]
    blocks.assign(cluster=[0, 0, 1]).to_csv(tmp_path / "attribution" / "blocks.csv", index=False)
    drawn = CliRunner().invoke(app, ["figures", "attribution", "--run", str(tmp_path / "attribution"),
                                     "--output", str(tmp_path / "attribution.png")])
    assert drawn.exit_code == 0, drawn.output
    assert grouped[2] == {"a": 0, "b": 0, "c": 1}


def _saved_run(tmp_path) -> str:
    """The cells.parquet and types.csv of an `evaluate structure --save-cells` run on north and centre."""
    rng = np.random.default_rng(1)
    rows, cols = (a.ravel() for a in np.mgrid[0:5, 0:4])
    blocks = []
    for name in ("north", "centre"):
        for model in ("ridge", "trees"):
            n = rows.size
            blocks.append(pd.DataFrame({
                "experiment": "unseen", "landscape": name, "model": model,
                "cell_id": [f"{name}:r{r}:c{c}" for r, c in zip(rows, cols, strict=True)], "row": rows, "col": cols,
                **{t: rng.uniform(0, 1, n) for t in ("cover", "height", "shrub", "pred_cover", "pred_height",
                                                     "pred_shrub")},
                "stype": rng.integers(0, 2, n), "pred_stype": rng.integers(0, 2, n),
            }))
    folder = tmp_path / "saved"
    folder.mkdir()
    pd.concat(blocks, ignore_index=True).to_parquet(folder / "cells.parquet", index=False)
    pd.DataFrame({"cells": [10, 10], "height": [4.0, 15.0], "cover": [0.2, 0.7], "shrub": [0.1, 0.05]},
                 index=pd.Index([0, 1], name="stype")).to_csv(folder / "types.csv")
    return str(folder)


def test_landscape_maps_from_the_saved_cells(tmp_path) -> None:
    run = _saved_run(tmp_path)
    output = tmp_path / "maps.png"
    drawn = CliRunner().invoke(app, ["figures", "landscape-maps", "--run", run, "--landscape", "north",
                                     "--registry", _registry(tmp_path), "--output", str(output)])
    assert drawn.exit_code == 0, drawn.output
    assert output.is_file()
    unknown = CliRunner().invoke(app, ["figures", "landscape-maps", "--run", run, "--landscape", "south",
                                       "--output", str(tmp_path / "x.png")])
    assert unknown.exit_code == 3 and "the run saved north, centre" in unknown.output
    (tmp_path / "saved" / "types.csv").unlink()
    missing = CliRunner().invoke(app, ["figures", "landscape-maps", "--run", run, "--landscape", "north",
                                       "--output", str(tmp_path / "x.png")])
    assert missing.exit_code == 3 and "written by sfe evaluate structure --save-cells" in missing.output
    assert not (tmp_path / "x.png").exists()


def test_study_area_from_a_registry_and_a_run_folder(tmp_path) -> None:
    pytest.importorskip("rasterio")
    registry, run = _registry(tmp_path), _saved_run(tmp_path)
    output = tmp_path / "area.png"
    base = ["figures", "study-area", "--group", f"Panel: {{n}} landscapes={registry}", "--output", str(output)]
    drawn = CliRunner().invoke(app, [*base, "--group", f"Saved={run}", "--registry", registry,
                                     "--highlight", "north=North@20,-30,right", "--label", "PORTUGAL@-8.3,39.5",
                                     "--frame", "-10,36,3.6,44.2"])
    assert drawn.exit_code == 0, drawn.output
    assert output.is_file()
    for extra, message in ((["--group", f"Saved={run}"], "north, centre of"),
                           (["--highlight", "north=North@20"], "--highlight must be NAME=TEXT[@DX,DY[,ALIGN]]"),
                           (["--highlight", "north=North@20,10,top"], "ALIGN one of left, center, right"),
                           (["--label", "PORTUGAL"], "--label must be TEXT@LON,LAT"),
                           (["--frame", "3,36,-10,44"], "W < E and S < N"),
                           ([arg for k in range(4) for arg in ("--group", f"G{k}={registry}")], "at most 4 groups")):
        refused = CliRunner().invoke(app, [*base, *extra, "--output", str(tmp_path / "x.png")])
        assert refused.exit_code == 2, (extra, refused.output)
        assert message in plain(refused.output), (extra, refused.output)
    assert not (tmp_path / "x.png").exists()


def _hazard_runs(tmp_path) -> dict[str, str]:
    """The saved cells and the tables of a space test and of an update test with its time test, on 6 x 6 grids."""
    from structure_from_embeddings.experiments.hazard import score_space, score_time
    from structure_from_embeddings.methods.hazard import forest_type

    rng = np.random.default_rng(5)
    rows, cols = (a.ravel() for a in np.mgrid[0:6, 0:6])
    n = rows.size
    space, update = [], []
    for name in NAMES:
        ids = [f"{name}:r{r}:c{c}" for r, c in zip(rows, cols, strict=True)]
        cover, height = rng.uniform(0.1, 0.9, n), rng.uniform(2, 18, n)
        codes = np.array(["5.1.1.6", "5.1.2.1"])[rng.integers(0, 2, n)]
        space.append(pd.DataFrame({"landscape": name, "cell_id": ids, "cos_n4": codes, "forest_type": forest_type(codes),
                                   "cover": cover, "height": height, "pred_cover": np.clip(cover + 0.05, 0, 1),
                                   "pred_height": height + rng.normal(0, 1, n)}))
        new_cover, new_height = np.clip(cover + rng.normal(0, 0.1, n), 0, 1), height + rng.normal(1, 1, n)
        update.append(pd.DataFrame({"landscape": name, "new_cell_id": ids, "old_cover": cover, "new_cover": new_cover,
                                    "old_height": height, "new_height": new_height, "persistence cover": cover,
                                    "persistence height": height, "update cover": new_cover,
                                    "update height": new_height - 0.5}))
    folders = {}
    for test, cells, score in (("space", space, score_space), ("time", update, score_time)):
        folder = tmp_path / test
        folder.mkdir()
        table = pd.concat(cells, ignore_index=True)
        table.to_parquet(folder / "cells.parquet", index=False)
        for key, frame in score(table, reps=10).items():
            frame.to_csv(folder / f"{key}.csv", index=False)
        folders[test] = str(folder)
    return folders


def test_the_figures_group_lists_the_landscape_hazard_and_update_figures() -> None:
    import typer.main

    group = typer.main.get_command(app).commands["figures"]
    assert {"landscape-maps", "study-area", "hazard-maps", "hazard-landscapes", "update-plane",
            "update-maps"} <= set(group.commands)


def test_hazard_cut_defaults_are_the_rule_thresholds() -> None:
    import typer.main

    from structure_from_embeddings.methods.hazard import COVER_CUT, HEIGHT_CUT

    group = typer.main.get_command(app).commands["figures"]
    for name in ("hazard-maps", "update-maps", "map-sheet"):
        defaults = {p.opts[0]: p.default for p in group.commands[name].params}
        assert defaults["--cover-cut"] == COVER_CUT == 0.5, name
        assert defaults["--height-cut"] == HEIGHT_CUT == 8.0, name


def test_hazard_and_update_figures_from_their_runs(tmp_path) -> None:
    runs = _hazard_runs(tmp_path)
    registry = _registry(tmp_path)
    data = ["--data-root", str(tmp_path / "data")]  # no terrain models: flat relief
    for command in (
        ["hazard-maps", "--cells", f"{runs['space']}/cells.parquet", "--landscape", "north", "--registry", registry,
         *data],
        ["hazard-landscapes", "--run", runs["space"], "--registry", registry, "--note", "north=(map)"],
        ["update-plane", "--run", runs["time"], "--note", "south=(map)"],
        ["update-maps", "--cells", f"{runs['time']}/cells.parquet", "--landscape", "south", "--registry", registry,
         "--pair-suffix", "_2017", "--forest", "eucalypt", "--cover-cut", "0.4", *data],
    ):
        output = tmp_path / f"{command[0]}.png"
        result = CliRunner().invoke(app, ["figures", *command, "--output", str(output)])
        assert result.exit_code == 0, (command, result.output)
        assert output.is_file()


def test_hazard_figures_refuse_bad_thresholds_and_missing_runs(tmp_path) -> None:
    runs = _hazard_runs(tmp_path)
    cells = ["--cells", f"{runs['time']}/cells.parquet", "--landscape", "north"]
    for command, code, message in (
        (["update-maps", *cells, "--cover-cut", "1.2"], 2, "the cover threshold must lie between 0 and 1"),
        (["hazard-maps", *cells, "--height-cut", "0"], 2, "the height threshold must be positive"),
        (["update-maps", *cells, "--forest", "pine"], 2, "--forest must be one of diverse"),
        (["hazard-maps", "--cells", str(tmp_path / "none.parquet"), "--landscape", "north"], 3,
         "written by sfe evaluate hazard --test space"),
        (["update-plane", "--run", runs["space"]], 3, "landscapes.csv has no persistence, update rows"),
        (["hazard-maps", *cells], 3, "no columns cell_id"),
        (["hazard-landscapes", "--run", runs["space"], "--note", "north"], 2, "--note must be NAME=TEXT"),
    ):
        result = CliRunner().invoke(app, ["figures", *command, "--output", str(tmp_path / "x.png")])
        assert result.exit_code == code, (command, result.output)
        assert message in plain(result.output), (command, result.output)
    assert not (tmp_path / "x.png").exists()


def test_hazard_maps_draws_the_map_sheet_or_the_four_panels(tmp_path) -> None:
    runs = _hazard_runs(tmp_path)
    base = ["figures", "hazard-maps", "--cells", f"{runs['space']}/cells.parquet", "--landscape", "north",
            "--registry", _registry(tmp_path), "--data-root", str(tmp_path / "data")]
    sheet = tmp_path / "sheet.png"
    result = CliRunner().invoke(app, [*base, "--output", str(sheet), "--json-out", str(tmp_path / "sheet.json")])
    assert result.exit_code == 0, result.output
    assert "north: 36 forest cells" in result.output and "warning: no terrain model for north" in result.output
    manifest = json.loads((tmp_path / "sheet.manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "figures hazard-maps" and any("no terrain model" in w for w in manifest["warnings"])
    panels = tmp_path / "panels.png"
    result = CliRunner().invoke(app, [*base, "--layout", "panels", "--output", str(panels)])
    assert result.exit_code == 0, result.output
    assert panels.is_file() and not (tmp_path / "panels.manifest.json").exists()
    refused = CliRunner().invoke(app, [*base, "--layout", "grid", "--output", str(tmp_path / "x.png")])
    assert refused.exit_code == 2 and "--layout must be one of sheet, panels" in plain(refused.output)


def _sheet_inputs(tmp_path, data_root) -> tuple[str, Path, Path]:
    """A registry of the three synthetic landscapes, a reference of north and a file of predictions by cell."""
    from structure_from_embeddings.data.landscapes import load_registry
    from structure_from_embeddings.data.tables import read_main_table

    registry = _registry(tmp_path)
    known = load_registry(registry)
    reference, parts = tmp_path / "reference", []
    for name in NAMES:
        table = read_main_table(known[name], data_root)
        rng = np.random.default_rng(len(name))
        parts.append(pd.DataFrame({"cell_id": table["cell_id"], "cover_hat": rng.uniform(0, 1, len(table)),
                                   "height_hat": rng.uniform(2, 20, len(table))}))
        if name == "north":
            (reference / name).mkdir(parents=True)
            codes = np.array(["5.1.1.6", "5.1.2.1", "2.1.1.1"])[rng.integers(0, 3, len(table))]
            pd.DataFrame({"cell_id": table["cell_id"], "cos_n4": codes}).to_parquet(
                reference / name / "reference_40m.parquet")
    predictions = tmp_path / "hat_head.parquet"
    pd.concat(parts, ignore_index=True).iloc[5:].to_parquet(predictions)  # five cells of north without a prediction
    (tmp_path / "hat_head.json").write_text(json.dumps({"spec": {"kind": "trees", "x": ["emb"]}}), encoding="utf-8")
    return registry, reference, predictions


def test_map_sheet_of_a_landscape_from_a_predictions_file(tmp_path, data_root) -> None:
    registry, reference, predictions = _sheet_inputs(tmp_path, data_root)
    base = ["figures", "map-sheet", "--predictions", str(predictions), "--registry", registry,
            "--data-root", str(data_root), "--reference-root", str(reference)]
    output = tmp_path / "out" / "north.png"
    result = CliRunner().invoke(app, [*base, "--landscape", "north", "--output", str(output),
                                      "--json-out", str(tmp_path / "north.json")])
    assert result.exit_code == 0, result.output
    assert "north: hazard groups" in result.output and "forest cells without a prediction" in result.output
    manifest = json.loads((tmp_path / "out" / "north.manifest.json").read_text(encoding="utf-8"))
    assert {"predictions", "record"} <= set(manifest["inputs"])
    assert manifest["config"]["note"].startswith("Predicted by gradient-boosted trees on the satellite embeddings,")
    assert manifest["config"]["head"] == "head" and "head" not in manifest["config"]["note"].split()
    south = CliRunner().invoke(app, [*base, "--landscape", "south", "--output", str(tmp_path / "south.png")])
    assert south.exit_code == 0, south.output
    assert "structure classes (no forest type)" in south.output


def test_map_sheet_refuses_a_wrong_choice_of_inputs(tmp_path, data_root) -> None:
    registry, reference, predictions = _sheet_inputs(tmp_path, data_root)
    roots = ["--registry", registry, "--data-root", str(data_root), "--reference-root", str(reference)]
    for argv, code, message in (
        ([], 2, "give --map (the sheet of a map) or --predictions"),
        (["--predictions", str(predictions), "--map", str(tmp_path / "m.tif")], 2, "one of the two"),
        (["--predictions", str(predictions)], 2, "--predictions needs --landscape"),
        (["--predictions", str(predictions), "--landscape", "west", *roots], 2, "'west' is in no --registry"),
        (["--predictions", str(predictions), "--landscape", "north", "--output", str(tmp_path / "x.pdf")], 2,
         "ending in .png"),
        (["--predictions", str(predictions), "--landscape", "north", "--basemap", str(tmp_path / "no.gpkg"), *roots],
         3, "--basemap"),
    ):
        result = CliRunner().invoke(app, ["figures", "map-sheet", *argv])
        assert result.exit_code == code, (argv, result.output)
        assert message in plain(result.output), (argv, result.output)
