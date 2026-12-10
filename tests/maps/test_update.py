import json

import numpy as np
import pandas as pd
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.data.pairs import STRUCTURE_COLUMNS
from structure_from_embeddings.data.targets import VEGETATION_LAYERS
from structure_from_embeddings.maps.update import (
    FEW_PAIRS,
    built_grid,
    load_update,
    load_update_model,
    save_update_model,
    train_update_model,
    unseen_pair_test,
    update_landscape,
    updated_structure,
)

from ..update_data import MAP_YEAR, SOLO_GRID, flown_twice_workspace
from .test_model_file import pickled_under

BANDS = ["ae_00", "ae_01", "te_00"]


def _structure(frame: pd.DataFrame, prefix: str, cover: np.ndarray) -> None:
    frame[f"{prefix}cover"] = cover
    frame[f"{prefix}height"] = 20.0 * cover
    frame[f"{prefix}shrub"] = 0.5 * (1 - cover)
    for layer in VEGETATION_LAYERS:
        frame[f"{prefix}dens_{layer}"] = cover


def _pair(seed: int, n: int = 400) -> pd.DataFrame:
    """A paired table where a fifth of the cells burned between the flights."""
    rng = np.random.default_rng(seed)
    cover = rng.uniform(0.3, 0.9, n)
    new_cover = np.where(rng.random(n) < 0.2, 0.02, cover)
    table = pd.DataFrame({"landscape": [f"l{seed}"] * n})
    _structure(table, "old_", cover)
    _structure(table, "new_", new_cover)
    for b in BANDS:
        table[f"old_{b}"] = cover + rng.normal(0, 0.02, n)
        table[f"new_{b}"] = new_cover + rng.normal(0, 0.02, n)
    return table


def test_update_model_sees_the_fire_and_round_trips(tmp_path) -> None:
    model = train_update_model([_pair(s) for s in range(4)], kind="ridge", intervals=[7], log=lambda _: None)
    assert model.bands == tuple(BANDS) and model.intervals == (7,)
    test = _pair(9)
    old = test[[f"old_{c}" for c in [*STRUCTURE_COLUMNS, *BANDS]]].set_axis([*STRUCTURE_COLUMNS, *BANDS], axis=1)
    new = test[[f"new_{b}" for b in BANDS]].set_axis(BANDS, axis=1)
    predicted = updated_structure(model, old, new)
    error = np.sqrt(np.mean((predicted["cover"] - test["new_cover"]) ** 2))
    unchanged = np.sqrt(np.mean((test["old_cover"] - test["new_cover"]) ** 2))
    assert error < 0.5 * unchanged
    assert predicted["cover"].between(0, 1).all()
    new.iloc[0, 0] = np.nan
    assert np.isnan(updated_structure(model, old, new)["cover"].iloc[0])
    loaded = load_update_model(save_update_model(model, tmp_path / "update.joblib"))
    assert loaded.pairs == model.pairs
    with pytest.raises(DataError):
        updated_structure(model, old.drop(columns=["ae_00"]), new)


def test_update_refuses_a_year_before_the_survey(tmp_path) -> None:
    model = train_update_model([_pair(s) for s in range(2)], kind="ridge", log=lambda _: None)
    landscape = Landscape(name="x", label="x", year=2020, bbox=(-8.0, 41.0, -7.95, 41.045))
    with pytest.raises(ConfigError, match=r"^Year 2018 is before the LiDAR year 2020 of x: the update model only "
                                          r"moves a map forward$"):
        update_landscape(model, landscape, tmp_path, 2018, tmp_path / "x.tif", log=lambda _: None)
    with pytest.raises(ConfigError, match=r"^Year 2026 has no embeddings; available: 2017-2025$"):
        update_landscape(model, landscape, tmp_path, 2026, tmp_path / "x.tif", log=lambda _: None)
    with pytest.raises(DataError):
        update_landscape(model, landscape, tmp_path, 2024, tmp_path / "x.tif", log=lambda _: None)


def test_update_refuses_a_model_without_every_target(tmp_path) -> None:
    from dataclasses import replace

    model = train_update_model([_pair(s) for s in range(2)], kind="ridge", log=lambda _: None)
    partial = replace(model, models={t: m for t, m in model.models.items() if t != "shrub"})
    landscape = Landscape(name="x", label="x", year=2020, bbox=(-8.0, 41.0, -7.95, 41.045))
    # the model is checked before any table is read (the data root here holds none)
    with pytest.raises(DataError, match=r"^The update model has no model for shrub: an updated map needs cover, "
                                        r"height, shrub \(it has cover, height\); train it again"):
        update_landscape(partial, landscape, tmp_path, 2024, tmp_path / "x.tif", log=lambda _: None)
    assert not (tmp_path / "x.tif").exists()


def test_format_1_update_file_gets_the_retrain_message(tmp_path, monkeypatch) -> None:
    gone_module = pickled_under(tmp_path / "flat.joblib", "structure_from_embeddings.mapupdate", "UpdateModel",
                                monkeypatch)
    gone_class = pickled_under(tmp_path / "renamed.joblib", "structure_from_embeddings.maps.update",
                               "OldUpdateModel", monkeypatch)
    for path in (gone_module, gone_class):
        with pytest.raises(ConfigError) as raised:  # an input to replace: a rerun does not help (toolbox trial)
            load_update_model(path)
        assert str(raised.value) == (
            f"{path} was written by an earlier version of structure-from-embeddings (model-file format 1): "
            "train it again with sfe map train-update"
        )


def _quiet(_text: str) -> None:
    return None


def _pairs(tmp_path, pairs: int = 4):
    from structure_from_embeddings.data.landscapes import load_registry
    from structure_from_embeddings.data.pairs import flight_intervals, load_pairs

    workspace = flown_twice_workspace(tmp_path, pairs=pairs)
    registry = load_registry([workspace["registry"]])
    tables = load_pairs(registry, workspace["data_root"], "_2017")
    names = [str(table["landscape"].iloc[0]) for table in tables]
    return workspace, registry, tables, [registry[name] for name in names], flight_intervals(registry, tables, "_2017")


def _rmse(truth: np.ndarray, guess: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(guess, float) - np.asarray(truth, float)) ** 2)))


def test_the_unseen_pair_test_scores_each_pair_on_a_model_that_never_saw_it(tmp_path, monkeypatch) -> None:
    """Each pair is scored by a model trained on the others minus those within 500 m, beside the old map unchanged.

    With a cluster gap of 0 every pair is its own cluster: the test leaves one pair out at a time.
    """
    from structure_from_embeddings.maps import update

    _workspace, _registry, tables, pairs, intervals = _pairs(tmp_path)
    seen: list[list[str]] = []
    real = update.train_update_model

    def recording(train_tables, **kwargs):
        seen.append([str(t["landscape"].iloc[0]) for t in train_tables])
        return real(train_tables, **kwargs)

    monkeypatch.setattr(update, "train_update_model", recording)
    record = unseen_pair_test(tables, pairs, kind="ridge", intervals=intervals, n_boot=20, cluster_km=0.0)
    assert record["kind"] == "update" and record["folds"] == "leave one pair out"
    assert record["clusters"] == [["p1"], ["p2"], ["p3"], ["p4"]] and record["cluster_km"] == 0.0
    assert record["landscapes"] == ["p1", "p2", "p3", "p4"] and record["intervals_years"] == [7]
    assert record["warnings"][0] == FEW_PAIRS
    rows = {row["landscape"]: row for row in record["per_landscape"]}
    assert [rows[name]["trained_on"] for name in record["landscapes"]] == seen  # what each fit was given
    assert rows["p3"]["trained_on"] == ["p1", "p2"] and rows["p4"]["trained_on"] == ["p1", "p2"]  # 300 m apart
    assert rows["p3"]["left_out_within_buffer"] == ["p4"]
    for name, row in rows.items():
        assert name not in row["trained_on"]
        for target in ("cover", "height"):
            assert row["scores"][target]["rmse"]["value"] < 0.5 * row["persistence"][target]["rmse"]["value"]
    # the scores, computed again here: the old map against the new flight, and a model trained on p2, p3, p4
    table = tables[0]
    assert rows["p1"]["persistence"]["cover"]["rmse"]["value"] == pytest.approx(
        _rmse(table["new_cover"], table["old_cover"]), rel=1e-12)
    model = real([t for t in tables if str(t["landscape"].iloc[0]) != "p1"], kind="ridge", log=_quiet)
    old = table[[f"old_{c}" for c in [*STRUCTURE_COLUMNS, *model.bands]]].set_axis(
        [*STRUCTURE_COLUMNS, *model.bands], axis=1)
    new = table[[f"new_{b}" for b in model.bands]].set_axis(list(model.bands), axis=1)
    assert rows["p1"]["scores"]["height"]["rmse"]["value"] == pytest.approx(
        _rmse(table["new_height"], updated_structure(model, old, new)["height"]), rel=1e-9)
    assert record["rmse"]["cover"]["max"] == max(r["scores"]["cover"]["rmse"]["value"] for r in rows.values())
    assert record["persistence"]["rmse"]["height"]["min"] == min(
        r["persistence"]["height"]["rmse"]["value"] for r in rows.values())
    assert rows["p1"]["scores"]["cover"]["rmse"]["low"] is not None  # block-bootstrap intervals


def test_the_unseen_pair_test_needs_three_pairs(tmp_path) -> None:
    _workspace, _registry, tables, pairs, _intervals = _pairs(tmp_path, pairs=2)
    with pytest.raises(DataError, match="^2 landscapes flown twice: the update model can be trained but not tested"):
        unseen_pair_test(tables, pairs, kind="ridge", n_boot=0)


def test_an_update_model_file_keeps_its_test_and_one_without_reads_as_untested(tmp_path) -> None:
    import joblib

    model = train_update_model([_pair(s) for s in range(2)], kind="ridge", log=_quiet)
    test = {"kind": "update", "landscapes": ["a", "b", "c"], "rmse": {}}
    loaded, kept = load_update(save_update_model(model, tmp_path / "tested.joblib", test=test))
    assert kept == test and loaded.pairs == model.pairs
    plain = save_update_model(model, tmp_path / "plain.joblib")
    assert set(joblib.load(plain)) == {"format", "model"}  # the file of a model without a test is as before
    assert load_update(plain)[1] is None and load_update_model(plain).pairs == model.pairs


def test_any_built_landscape_is_updated_on_its_grid_with_its_limits_and_test(tmp_path) -> None:
    """``solo`` has no 2 m mosaics, only the grid of its build record, in EPSG:25830."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import Affine

    from structure_from_embeddings.maps.limits import evidence_line

    workspace, registry, tables, pairs, intervals = _pairs(tmp_path)
    model = train_update_model(tables, kind="ridge", intervals=intervals, log=_quiet)
    test = unseen_pair_test(tables, pairs, kind="ridge", intervals=intervals, n_boot=0)
    output = tmp_path / "maps" / "solo_2024.tif"
    update_landscape(model, registry["solo"], workspace["data_root"], MAP_YEAR, output, test=test,
                     model_file="u.joblib", log=_quiet)
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    with rasterio.open(output) as raster:
        assert raster.crs.to_string() == "EPSG:25830" and raster.shape == (SOLO_GRID["rows"], SOLO_GRID["cols"])
        assert raster.transform == Affine(40.0, 0.0, SOLO_GRID["left"], 0.0, -40.0, SOLO_GRID["top"])
        assert raster.descriptions == ("cover", "height", "shrub") and raster.profile["tiled"]
        assert raster.tags() == {**raster.tags(), **{f"LIMITS_{i}": t for i, t in enumerate(sidecar["limits"], 1)}}
        assert "STATISTICS_MEAN" in raster.tags(1)
        cover = raster.read(1)
    assert sidecar["year"] == MAP_YEAR and sidecar["landscape"] == "solo" and sidecar["model_file"] == "u.joblib"
    assert sidecar["extrapolation"] is False and sidecar["training_intervals_years"] == [7]
    assert sidecar["test"]["kind"] == "update" and "per_landscape" not in sidecar["test"]
    assert sidecar["limits"][1] == evidence_line(test)
    assert sidecar["limits"][2] == ("Updated from the LiDAR map of 2017 to 2024 with the embeddings of both years, "
                                    "by a model trained on 4 landscapes flown twice (7 years apart).")
    solo = workspace["solo"]
    burned = workspace["solo_burned"]
    values = cover[solo["row"].to_numpy(), solo["col"].to_numpy()]
    assert values[burned].mean() < 0.1 < 0.4 < values[~burned].mean()  # the fire after the LiDAR is seen
    assert sidecar["cells_predicted"] == len(solo) and sidecar["warnings"] == []


def test_a_landscape_without_a_grid_is_refused_by_name(tmp_path) -> None:
    landscape = Landscape(name="bare", label="bare", year=2020, bbox=(-8.0, 41.0, -7.95, 41.045))
    (tmp_path / "bare").mkdir()
    with pytest.raises(DataError, match=r"^bare: no grid in .*: neither its 2 m mosaics nor a build.json"):
        built_grid(landscape, tmp_path)
    (tmp_path / "bare" / "build.json").write_text(json.dumps({"grid": {**SOLO_GRID, "cell_m": 10.0}}),
                                                  encoding="utf-8")
    with pytest.raises(DataError, match="its grid has cells of 10.0 m"):
        built_grid(landscape, tmp_path)


def test_a_map_year_read_from_the_readers_takes_the_models_bands_and_an_interval_beyond_is_flagged(
        tmp_path, monkeypatch) -> None:
    """2022 is not in ``yearly_40m.parquet``: it is read (64 + 128 bands), and the model takes its own 6."""
    import structure_from_embeddings.data.embeddings as readers

    workspace, registry, tables, _pairs_, intervals = _pairs(tmp_path)
    model = train_update_model(tables, kind="ridge", intervals=intervals, log=_quiet)
    asked: list[int] = []

    def read_year(landscape, year, bounds, transform, height, width, retries, log):
        asked.append(year)
        return np.full((64, height, width), 0.5, np.float32), np.full((128, height, width), 0.1, np.float32)

    monkeypatch.setattr(readers, "read_year", read_year)
    output = tmp_path / "solo_2022.tif"
    update_landscape(model, registry["solo"], workspace["data_root"], 2022, output, log=_quiet)
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert asked == [2022] and sidecar["cells_predicted"] == len(workspace["solo"])
    assert sidecar["extrapolation"] is True and sidecar["test"] is None
    assert sidecar["limits"][2].endswith("(7 years apart); 5 years is outside that range: an extrapolation.")


def test_update_sidecar_warns_of_the_training_survey_offset(tmp_path) -> None:
    # every update map is on the scale of the training pairs' later survey, their offset in stable vegetation
    # included; the sidecar says so, and the module promises no vegetation flag it does not have
    import structure_from_embeddings.maps.update as update

    workspace, registry, tables, _pairs_, intervals = _pairs(tmp_path)
    model = train_update_model(tables, kind="ridge", intervals=intervals, log=_quiet)
    output = tmp_path / "maps" / "solo_2024.tif"
    update_landscape(model, registry["solo"], workspace["data_root"], MAP_YEAR, output, test=None,
                     model_file="u.joblib", log=_quiet)
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["warning"] == update.WARNING
    assert "offset" in update.WARNING and "stable" in update.WARNING and "training" in update.WARNING
    assert "Not validated at this location; no field data." in update.WARNING
    assert "vegetation unlike the training pairs" not in (update.__doc__ or "")


def test_update_reads_yearly_columns_by_name(tmp_path, monkeypatch) -> None:
    """The map year's columns of ``yearly_40m.parquet`` in another order give the same map; a band the
    model needs that the stored year lacks is named, and the readers are not asked instead."""
    rasterio = pytest.importorskip("rasterio")
    import structure_from_embeddings.data.embeddings as readers

    def read_year(*args, **kwargs):
        raise AssertionError("the map year is in yearly_40m.parquet; nothing is read")

    monkeypatch.setattr(readers, "read_year", read_year)

    workspace, registry, tables, _pairs_, intervals = _pairs(tmp_path)
    model = train_update_model(tables, kind="ridge", intervals=intervals, log=_quiet)
    solo, data_root = registry["solo"], workspace["data_root"]

    def mapped(name: str) -> np.ndarray:
        output = update_landscape(model, solo, data_root, MAP_YEAR, tmp_path / name, log=_quiet)
        with rasterio.open(output) as raster:
            return raster.read()

    in_order = mapped("in_order.tif")
    yearly = solo.directory(data_root) / "yearly_40m.parquet"
    stored = pd.read_parquet(yearly)
    stored = stored[["cell_id", *reversed([c for c in stored.columns if c != "cell_id"])]]
    stored.to_parquet(yearly, index=False)
    assert np.array_equal(mapped("permuted.tif"), in_order)
    stored.drop(columns=[f"y{MAP_YEAR}_{model.bands[0]}"]).to_parquet(yearly, index=False)
    with pytest.raises(DataError, match=rf"{MAP_YEAR}.*{model.bands[0]}"):
        mapped("missing.tif")


def test_the_unseen_pair_test_holds_out_each_cluster_of_nearby_pairs(tmp_path, monkeypatch) -> None:
    # issue #89: p3 and p4 lie 300 m apart and p1 and p2 5.7 km from everything: three clusters at 5 km
    from structure_from_embeddings.maps import update

    _workspace, _registry, tables, pairs, intervals = _pairs(tmp_path)
    seen: list[list[str]] = []
    real = update.train_update_model

    def recording(train_tables, **kwargs):
        seen.append([str(t["landscape"].iloc[0]) for t in train_tables])
        return real(train_tables, **kwargs)

    monkeypatch.setattr(update, "train_update_model", recording)
    record = unseen_pair_test(tables, pairs, kind="ridge", intervals=intervals, n_boot=0)
    assert record["clusters"] == [["p1"], ["p2"], ["p3", "p4"]] and record["cluster_km"] == 5.0
    assert record["folds"] == "leave one cluster of pairs out"
    assert seen == [["p2", "p3", "p4"], ["p1", "p3", "p4"], ["p1", "p2"]]  # p3 and p4 left out together
    rows = {row["landscape"]: row for row in record["per_landscape"]}
    assert rows["p3"]["trained_on"] == rows["p4"]["trained_on"] == ["p1", "p2"]
    assert "5 km" in record["design"]


def test_the_unseen_pair_test_of_one_cluster_says_why_and_what_to_do(tmp_path) -> None:
    # review R2-6: the four pairs lie within 17 km of each other; at a gap of 20 km they form one cluster
    _workspace, _registry, tables, pairs, _intervals = _pairs(tmp_path)
    with pytest.raises(DataError) as raised:
        unseen_pair_test(tables, pairs, kind="ridge", n_boot=0, cluster_km=20.0)
    message = str(raised.value)
    assert message.startswith("the 4 landscapes flown twice form one cluster of pairs closer than 20 km "
                              "(p1, p2, p3, p4)")
    assert "farther than 20 km" in message and "--cluster-km" in message


def test_the_unseen_pair_test_without_a_testable_pair_says_what_to_do(tmp_path, monkeypatch) -> None:
    # review R2-6: every fold left without a pair to train on (here: a buffer wider than the pairs' spread)
    import structure_from_embeddings.maps.update as update

    _workspace, _registry, tables, pairs, _intervals = _pairs(tmp_path)
    monkeypatch.setattr(update, "BUFFER_M", 1.0e5)
    with pytest.raises(DataError, match="no landscape flown twice could be tested: in every fold the other pairs are "
                                        "in the cluster left out or within 100000 m of it; add pairs farther"):
        update.unseen_pair_test(tables, pairs, kind="ridge", n_boot=0, cluster_km=0.0)


def test_an_update_model_file_keeps_why_it_has_no_test(tmp_path) -> None:
    # review R2-6: the reason travels with the model, and only when the file has no test
    from structure_from_embeddings.maps.update import (
        UNTESTED_UPDATE,
        load_update_record,
        save_update_model,
        train_update_model,
        update_test_lines,
    )

    _workspace, _registry, tables, _pairs_, _intervals = _pairs(tmp_path)
    model = train_update_model(tables, kind="ridge", log=lambda _text: None)
    untested = save_update_model(model, tmp_path / "untested.joblib", untested_reason="one cluster")
    assert load_update_record(untested)[1:] == (None, "one cluster")
    assert update_test_lines(None, "one cluster") == [
        "This update model has no unseen-pair test: its error here is unknown. The test could not be made: one cluster"]
    plain = save_update_model(model, tmp_path / "plain.joblib")
    assert load_update_record(plain)[1:] == (None, None) and update_test_lines(None) == [UNTESTED_UPDATE]
    tested = save_update_model(model, tmp_path / "tested.joblib", test={"kind": "update"}, untested_reason="ignored")
    assert load_update_record(tested)[1:] == ({"kind": "update"}, None)
