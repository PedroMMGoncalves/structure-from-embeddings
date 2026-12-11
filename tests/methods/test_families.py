"""The model registry (T15): every family whose needs are met validates, fits, predicts, saves and loads."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.data.targets import CONTINUOUS_TARGETS
from structure_from_embeddings.methods.families import base, registry
from structure_from_embeddings.methods.families.base import (
    FamilyError,
    MissingExtraError,
    parse_settings,
)
from structure_from_embeddings.methods.families.registry import FAMILIES, choose_default

from . import standins

FAMILIES_DIR = Path(registry.__file__).resolve().parent
# small settings, so that every family fits in about a second on one thread
SMALL = {"rf": {"n_estimators": 20}, "hgb": {"max_iter": 40}, "trees": {"max_iter": 40}, "mlp": {"epochs": 3},
         "net": {"steps": 20, "batch": 256}, "xgb": {"n_estimators": 20}, "lgbm": {"n_estimators": 20},
         "tabm": {"epochs": 3, "k": 4, "n_blocks": 2, "d_block": 32},
         "temporal": {"epochs": 2, "d": 16, "heads": 2, "ff": 32}}


def _with_years(x: np.ndarray, features: list[str], seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """The inputs with a yearly block of the first 4 embedding columns (data.context), some years unusable."""
    from structure_from_embeddings.data.context import POSITIONS, block_columns

    rng = np.random.default_rng(seed)
    columns = block_columns("years", features[:4])
    years = rng.normal(size=(len(x), POSITIONS * 4))
    ok = (rng.random((len(x), POSITIONS)) > 0.3).astype(float)
    return np.hstack([x, years, ok]), [*features, *columns]


def _arrays(data, rows: int | None = None):
    part = data if rows is None else data.groupby("landscape").head(rows)
    features = embedding_columns(part)
    return (part[features].to_numpy(float), part[list(CONTINUOUS_TARGETS)].to_numpy(float),
            part["stype"].to_numpy())


def _fits_predicts_and_loads(family_id: str, data, folder: Path) -> list[Path]:
    """T15 for one family: the defaults validate; a fit gives finite output of the right shape, the same once loaded."""
    family = FAMILIES[family_id]
    assert family.resolve() == family.defaults()  # the defaults validate
    assert all(setting.value(setting.default) == setting.default for setting in family.settings)
    x, y, classes = _arrays(data, rows=600)
    estimator = family.make(SMALL.get(family_id, {}), device="cpu", threads=1)
    if family.sequence:  # the temporal family reads a yearly block, found by the names of the columns
        x, columns = _with_years(x, embedding_columns(data))
        estimator.describe_inputs(columns, list(CONTINUOUS_TARGETS))
    seen: list[float] = []
    estimator.fit(x, y, classes, progress=seen.append, cancelled=lambda: False)
    continuous, codes = estimator.predict(x[:300])
    assert continuous.shape == (300, 3) and codes.shape == (300,)
    assert np.isfinite(continuous).all() and set(np.unique(codes)) <= set(np.unique(classes))
    assert seen and seen[-1] == 1.0
    folder.mkdir(parents=True, exist_ok=True)
    files = estimator.save(folder)
    assert files and all(path.parent == folder and path.is_file() for path in files)
    again, again_codes = family.load(folder).predict(x[:300])
    np.testing.assert_allclose(again, continuous, rtol=0, atol=1e-6)
    assert np.array_equal(again_codes, codes)
    return files


@pytest.mark.parametrize("family_id", registry.ORDER)
def test_a_family_fits_three_landscapes_and_predicts_the_same_after_loading(family_id, data, tmp_path) -> None:
    ok, why = FAMILIES[family_id].available()
    if not ok:
        pytest.skip(why)
    _fits_predicts_and_loads(family_id, data, tmp_path)


def test_xgb_on_a_stand_in_of_xgboost_asks_for_its_settings_and_saves_json(data, tmp_path, monkeypatch) -> None:
    """T15 and the calls of the family, on the stand-in of the XGBoost API (xgboost is not installed here)."""
    library = standins.install(monkeypatch, "xgboost")
    assert FAMILIES["xgb"].available() == (True, "")
    files = _fits_predicts_and_loads("xgb", data, tmp_path / "small")
    assert sorted(path.name for path in files) == ["estimator.json", "estimator.target0.json", "estimator.target1.json",
                                                   "estimator.target2.json", "estimator.types.json"]
    assert all(isinstance(json.loads(path.read_text(encoding="utf-8")), dict) for path in files)  # JSON, no pickle
    record = json.loads((tmp_path / "small" / "estimator.json").read_text(encoding="utf-8"))
    assert record["library"] == "xgboost" and record["library_version"] == "2.1.0+standin"
    library.made.clear()
    x, y, classes = _arrays(data, rows=200)
    estimator = FAMILIES["xgb"].make(device="cuda", threads=2)  # the defaults of SPEC_v1 5.6, on a GPU
    estimator.fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)
    defaults = {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 6, "tree_method": "hist", "device": "cuda",
                "n_jobs": 2, "random_state": 1977}
    assert library.made == [("XGBRegressor", defaults)] * 3 + [("XGBClassifier", defaults)]
    # the boosters predict on the CPU, on the family's threads, also once read back
    assert all(b.params == {"device": "cpu", "nthread": 2} for b in [*estimator.boosters, estimator.classifier])
    (tmp_path / "gpu").mkdir()
    estimator.save(tmp_path / "gpu")
    loaded = FAMILIES["xgb"].load(tmp_path / "gpu", device="cuda")
    assert all(b.params == {"device": "cpu", "nthread": 2} for b in [*loaded.boosters, loaded.classifier])


def test_tabm_on_a_stand_in_of_tabm_averages_its_members_and_saves_a_state_dict(data, tmp_path, monkeypatch) -> None:
    """T15 and the calls of the family, on the stand-in of the TabM API (tabm is not installed here)."""
    torch = pytest.importorskip("torch")
    library = standins.install(monkeypatch, "tabm")
    assert FAMILIES["tabm"].available() == (True, "")
    files = _fits_predicts_and_loads("tabm", data, tmp_path / "small")
    assert sorted(path.name for path in files) == ["estimator.json", "estimator.pt"]
    record = json.loads((tmp_path / "small" / "estimator.json").read_text(encoding="utf-8"))
    assert record["family"] == "tabm" and record["library_version"] == "0.0.3+standin"
    x, y, classes = _arrays(data, rows=100)
    n_classes = np.unique(classes).size
    library.made.clear()
    FAMILIES["tabm"].make({"epochs": 1}).fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)
    # the library's defaults (SPEC_v1 5.6, O9): k 32, 3 blocks of 512, dropout 0.1; the outputs are the targets and
    # one logit per class
    assert library.made == [{"n_num_features": x.shape[1], "d_out": 3 + n_classes, "k": 32, "n_blocks": 3,
                             "d_block": 512, "dropout": 0.1}]
    # a prediction is the mean of the k members, and the class of their mean probabilities
    estimator = FAMILIES["tabm"].make({**SMALL["tabm"], "dropout": 0.0})
    estimator.fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)
    continuous, codes = estimator.predict(x)
    net = library.TabM.make(**library.made[-1])
    net.load_state_dict(estimator.state)
    with torch.no_grad():
        out = net.eval()(torch.from_numpy(((x - estimator.stats["x_mean"]) / estimator.stats["x_std"]).astype(np.float32)))
    assert out.shape == (len(x), 4, 3 + n_classes)
    expected = out[:, :, :3].mean(dim=1).numpy().astype(np.float64) * estimator.stats["y_std"] + estimator.stats["y_mean"]
    np.testing.assert_allclose(continuous, expected, rtol=0, atol=1e-6)
    assert np.array_equal(codes, np.unique(classes)[out[:, :, 3:].softmax(dim=-1).mean(dim=1).argmax(dim=1).numpy()])
    assert not np.allclose(continuous, out[:, 0, :3].numpy() * estimator.stats["y_std"] + estimator.stats["y_mean"])


def test_a_tabm_fit_looks_for_a_cancel_before_every_batch_and_names_an_api_it_cannot_use(data, monkeypatch) -> None:
    pytest.importorskip("torch")
    library = standins.install(monkeypatch, "tabm")
    x, y, classes = _arrays(data, rows=100)  # 300 rows: 3 batches of 128 an epoch
    asked: list[int] = []
    shares: list[float] = []

    def cancelled() -> bool:  # the fifth look, in the second batch of the second epoch, finds a cancel
        asked.append(1)
        return len(asked) == 5

    estimator = FAMILIES["tabm"].make({**SMALL["tabm"], "batch_size": 128})
    with pytest.raises(base.FitCancelled):
        estimator.fit(x, y, classes, progress=shares.append, cancelled=cancelled)
    assert len(asked) == 5 and shares == [1 / 3]
    with pytest.raises(FamilyError, match="the tabm estimator is not fitted"):
        estimator.predict(x)

    def other_api(**kwargs):
        raise TypeError("make() got an unexpected keyword argument 'k'")

    monkeypatch.setattr(library.TabM, "make", other_api)
    with pytest.raises(FamilyError, match=r"^tabm 0\.0\.3\+standin does not build TabM as this family asks"):
        FAMILIES["tabm"].make(SMALL["tabm"]).fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)


def _boosting(family_id: str, monkeypatch: pytest.MonkeyPatch):
    """The family, on the stand-in of XGBoost when xgboost is not installed (lgbm is skipped without lightgbm)."""
    family = FAMILIES[family_id]
    ok, why = family.available()
    if not ok and family_id != "xgb":
        pytest.skip(why)
    if not ok:
        standins.install(monkeypatch, "xgboost")
    return family


@pytest.mark.parametrize("family_id", ["xgb", "lgbm"])
def test_a_booster_family_gives_back_the_codes_it_learned(family_id, data, tmp_path, monkeypatch) -> None:
    """The libraries need classes 0..K-1: codes 2, 5 and 9 are learned by position and given back as codes."""
    family = _boosting(family_id, monkeypatch)
    x, y, classes = _arrays(data, rows=200)
    small = SMALL[family_id]
    for codes, expected in (
            (np.array([2, 5, 9])[classes % 3], {2, 5, 9}),  # three classes, none of them 0
            (np.where(classes % 2 == 0, 7, 3), {3, 7}),  # two: the binary objective
            (np.r_[np.full(len(x) - 1, 4), 8], {4}),  # 8 is seen once and cannot be learned: every row is 4
    ):
        estimator = family.make(small)
        estimator.fit(x, y, codes, progress=lambda done: None, cancelled=lambda: False)
        _continuous, predicted = estimator.predict(x)
        assert set(np.unique(predicted)) <= expected and predicted.dtype == np.int64
        if len(expected) > 1:
            assert np.mean(predicted == codes) > 0.5  # it learned the classes, not their positions
        folder = tmp_path / f"{family_id}{len(expected)}"
        folder.mkdir()
        names = {path.name for path in estimator.save(folder)}
        assert (f"estimator.types{estimator.suffix}" in names) == (len(expected) > 1)
        assert np.array_equal(family.load(folder).predict(x)[1], predicted)
    with pytest.raises(FamilyError, match="is not fitted"):
        family.make(small).predict(x)
    with pytest.raises(base.FitCancelled):
        family.make(small).fit(x, y, classes, progress=lambda done: None, cancelled=lambda: True)


def test_lgbm_saves_lightgbm_text_and_refuses_another_record(data, tmp_path) -> None:
    family = FAMILIES["lgbm"]
    if not family.available()[0]:
        pytest.skip(family.available()[1])
    import lightgbm

    x, y, classes = _arrays(data, rows=200)
    estimator = family.make({"n_estimators": 15, "num_leaves": 7}, threads=1)
    estimator.fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)
    files = {path.name: path for path in estimator.save(tmp_path)}
    assert set(files) == {"estimator.json", "estimator.target0.txt", "estimator.target1.txt", "estimator.target2.txt",
                          "estimator.types.txt"}
    booster = lightgbm.Booster(model_file=str(files["estimator.target1.txt"]))  # the library reads its own text
    assert booster.num_trees() == 15
    np.testing.assert_allclose(booster.predict(x), estimator.predict(x)[0][:, 1], rtol=0, atol=1e-12)
    record = json.loads(files["estimator.json"].read_text(encoding="utf-8"))
    assert record["library"] == "lightgbm" and record["library_version"] == lightgbm.__version__
    assert record["settings"] == {"n_estimators": 15, "learning_rate": 0.05, "num_leaves": 7}
    assert record["seed"] == 1977 and record["threads"] == 1
    for wrong in ({**record, "family": "xgb"}, {**record, "format": 2},
                  {**record, "files": {**record["files"], "target0": "../estimator.target0.txt"}}):
        files["estimator.json"].write_text(json.dumps(wrong), encoding="utf-8")
        with pytest.raises(FamilyError):
            family.load(tmp_path)


def test_the_families_of_this_version() -> None:
    assert registry.ORDER == ("ridge", "rf", "hgb", "xgb", "lgbm", "knn", "mlp", "net", "tabm", "temporal", "trees",
                              "mlp-sk")
    assert set(registry.ORDER) == set(FAMILIES)
    assert {f.id for f in FAMILIES.values() if f.device == "gpu-optional"} == {"mlp", "net", "xgb", "tabm", "temporal"}
    assert all(f.device in base.FAMILY_DEVICES for f in FAMILIES.values())
    assert FAMILIES["mlp"].extras == FAMILIES["net"].extras == FAMILIES["temporal"].extras == ("nn",)
    assert FAMILIES["xgb"].requires == (("xgboost", "xgboost"),)
    assert FAMILIES["lgbm"].requires == (("lightgbm", "lightgbm"),)
    assert FAMILIES["tabm"].requires == (("tabm", "tabm"), ("torch", "tabm")) and FAMILIES["tabm"].extras == ("tabm",)
    assert all(not f.requires for f in FAMILIES.values() if f.id not in ("mlp", "net", "xgb", "lgbm", "tabm", "temporal"))
    assert FAMILIES["trees"].alias_of == "hgb" and FAMILIES["trees"].seed == 0
    assert all(f.seed == base.SEED == 1977 for f in FAMILIES.values() if f.id != "trees")
    defaults = {fid: FAMILIES[fid].defaults() for fid in ("rf", "hgb", "xgb", "lgbm", "knn", "mlp", "tabm")}
    assert defaults["rf"] == {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.33}
    assert defaults["hgb"] == {"max_iter": 300, "learning_rate": 0.06, "max_leaf_nodes": 31, "l2": 0.0}
    assert defaults["xgb"] == {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 6, "tree_method": "hist"}
    assert defaults["lgbm"] == {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31}
    assert defaults["knn"] == {"k": 15, "weights": "distance"}
    assert defaults["mlp"] == {"width": 256, "layers": 2, "dropout": 0.1, "learning_rate": 1e-3, "weight_decay": 1e-4,
                               "epochs": 60, "batch_size": 1024}
    assert defaults["tabm"] == {"k": 32, "n_blocks": 3, "d_block": 512, "dropout": 0.1, "learning_rate": 2e-3,
                                "weight_decay": 3e-4, "epochs": 30, "batch_size": 256}


@pytest.mark.parametrize(("family_id", "module", "extra"), [("xgb", "xgboost", "xgboost"),
                                                            ("lgbm", "lightgbm", "lightgbm"),
                                                            ("tabm", "tabm", "tabm"), ("tabm", "torch", "tabm")])
def test_a_family_whose_library_is_missing_names_its_extra(family_id, module, extra, monkeypatch) -> None:
    """SPEC_v1 4.4, tool 2.1: 'Family xgb needs the optional package xgboost: pip install ...[xgboost]'."""
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: None if name == module else object())
    message = f'Family {family_id} needs the optional package {module}: pip install "structure-from-embeddings[{extra}]"'
    assert FAMILIES[family_id].available() == (False, message)
    assert FAMILIES[family_id].describe()["reason"] == message
    for call in (FAMILIES[family_id].make, lambda: FAMILIES[family_id].load(".")):
        with pytest.raises(MissingExtraError) as caught:
            call()
        assert (caught.value.module, caught.value.extra, str(caught.value)) == (module, extra, message)
    assert choose_default(False) == "hgb" and choose_default(True) in ("mlp", "hgb")  # auto never picks it


def test_settings_are_checked_against_the_declaration() -> None:
    hgb = FAMILIES["hgb"]
    with pytest.raises(FamilyError, match=r"^Unknown setting 'depth' for hgb; allowed: max_iter, learning_rate, "
                                          r"max_leaf_nodes, l2$"):
        hgb.resolve({"depth": "3"})
    assert hgb.resolve(parse_settings("max_iter=50; learning_rate = 0.1"))["max_iter"] == 50
    assert parse_settings("") == {} and parse_settings(" ; ") == {}
    for wrong, text in (({"max_iter": "1.5"}, "must be int"), ({"max_iter": "0"}, "1 or more"),
                        ({"learning_rate": "fast"}, "must be float"), ({"learning_rate": "nan"}, "must be float")):
        with pytest.raises(FamilyError, match=text):
            hgb.resolve(wrong)
    with pytest.raises(FamilyError, match="must be one of distance, uniform"):
        FAMILIES["knn"].resolve({"weights": "gaussian"})
    for text in ("max_iter", "max_iter=1; max_iter=2", "=3"):
        with pytest.raises(FamilyError):
            parse_settings(text)
    with pytest.raises(FamilyError, match="Unknown model family 'boost'; choose auto or one of: ridge, rf, hgb, xgb"):
        registry.family("boost")


def test_auto_picks_hgb_without_a_gpu_and_never_an_unavailable_family(monkeypatch) -> None:
    assert choose_default(False) == "hgb"
    assert registry.resolve("auto", False) == (FAMILIES["hgb"], "auto, no GPU")
    if FAMILIES["mlp"].available()[0]:
        assert choose_default(True) == "mlp"
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: None if name == "torch" else object())
    assert choose_default(True) == "hgb"
    assert registry.resolve("auto", True)[1] == "auto, torch is not installed"
    ok, why = FAMILIES["mlp"].available()
    assert not ok and why == 'Family mlp needs the optional package torch: pip install "structure-from-embeddings[nn]"'
    with pytest.raises(MissingExtraError) as caught:
        FAMILIES["mlp"].make()
    assert caught.value.extra == "nn" and caught.value.module == "torch"


def test_a_fit_stops_when_cancelled(data) -> None:
    x, y, classes = _arrays(data, rows=100)
    with pytest.raises(base.FitCancelled):
        FAMILIES["ridge"].make().fit(x, y, classes, progress=lambda done: None, cancelled=lambda: True)


def test_a_net_fit_stops_at_a_cancel_and_reports_its_progress_during_the_steps(data) -> None:
    pytest.importorskip("torch")
    from structure_from_embeddings.methods.netmodel import CHECK_STEPS, PROGRESS_REPORTS

    x, y, classes = _arrays(data, rows=100)
    steps = 2 * PROGRESS_REPORTS  # progress every 2 steps
    asked: list[int] = []
    shares: list[float] = []

    def cancelled() -> bool:  # once before the fit, at steps 0 and CHECK_STEPS, then a cancel at 2 * CHECK_STEPS
        asked.append(1)
        return len(asked) > 3

    estimator = FAMILIES["net"].make({"steps": steps, "batch": 64})
    with pytest.raises(base.FitCancelled):
        estimator.fit(x, y, classes, progress=shares.append, cancelled=cancelled)
    assert len(asked) == 4 and shares == [k / steps for k in range(2, 2 * CHECK_STEPS, 2)]
    shares.clear()
    estimator.fit(x, y, classes, progress=shares.append, cancelled=lambda: False)  # not cancelled: the whole fit
    assert shares == [k / steps for k in range(2, steps, 2)] + [1.0]


def test_the_older_kinds_keep_their_estimators_and_settings(data) -> None:
    from threadpoolctl import threadpool_limits

    from structure_from_embeddings.methods.models import make_classifier, make_regressor

    x, y, classes = _arrays(data, rows=500)
    for kind, family_id in (("ridge", "ridge"), ("trees", "trees"), ("mlp", "mlp-sk")):
        estimator = FAMILIES[family_id].make()
        estimator.fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)
        continuous, codes = estimator.predict(x)
        with threadpool_limits(1):  # the family's threads, whatever an earlier test left
            for j in range(3):
                expected = make_regressor(kind).fit(x, y[:, j]).predict(x)
                assert np.array_equal(continuous[:, j], expected), (kind, j)
            assert np.array_equal(codes, make_classifier(kind).fit(x, classes).predict(x)), kind


def test_net_is_the_multi_task_network_with_its_settings(data) -> None:
    pytest.importorskip("torch")
    import inspect

    from structure_from_embeddings.methods.netmodel import MultiTaskNet

    signature = inspect.signature(MultiTaskNet.__init__).parameters
    assert FAMILIES["net"].defaults() == {name: signature[name].default for name in ("steps", "batch", "width",
                                                                                      "dropout")}
    x, y, classes = _arrays(data, rows=300)
    estimator = FAMILIES["net"].make({"steps": 15, "batch": 128})
    estimator.fit(x, y, classes, progress=lambda done: None, cancelled=lambda: False)
    import torch

    net = MultiTaskNet(steps=15, batch=128)
    net.fit_device = "cpu"  # the family's device; the kind of the experiments takes a GPU when it sees one
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # as the family fits (its threads), whatever an earlier test left
    try:
        net.fit(x, y, classes)
    finally:
        torch.set_num_threads(threads)
    continuous, codes = estimator.predict(x)
    assert np.array_equal(continuous, net.predict_targets(x)) and np.array_equal(codes, net.predict_types(x))


def test_the_registry_imports_only_numpy_scikit_learn_and_optional_libraries() -> None:
    allowed = {"numpy", "sklearn", "joblib", "threadpoolctl", "torch", "xgboost", "lightgbm", "tabm"}
    for path in sorted(FAMILIES_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [str(node.module).split(".")[0]]
            elif isinstance(node, ast.ImportFrom):
                # within the registry; the net family alone reaches the network it wraps
                assert node.level == 1 or (path.name == "net.py" and node.module == "netmodel"), (path.name, node.module)
                continue
            else:
                continue
            for name in names:
                assert name in sys.stdlib_module_names or name in allowed or name == "__future__", (path.name, name)
