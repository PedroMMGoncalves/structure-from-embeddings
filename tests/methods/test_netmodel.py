import pickle
from functools import partialmethod

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from structure_from_embeddings.methods.models import (  # noqa: E402
    fit_outputs,
    fit_predict,
    make_classifier,
    make_regressor,
)
from structure_from_embeddings.methods.netmodel import MultiTaskNet, fit_joint  # noqa: E402

FEATURES = [f"ae_{i:02d}" for i in range(4)]


def _table(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, len(FEATURES)))
    frame = pd.DataFrame(x, columns=FEATURES)
    frame["cover"] = 1 / (1 + np.exp(-x[:, 0]))
    frame["height"] = 10 * frame["cover"] + x[:, 1]
    frame["shrub"] = 0.5 * (1 - frame["cover"])
    frame["stype"] = np.digitize(frame["cover"], [0.33, 0.66]) + 2  # labels 2, 3, 4
    frame["landscape"] = "a"
    return frame


def _small(net: MultiTaskNet) -> MultiTaskNet:
    net.steps, net.batch = 300, 256
    return net


def test_joint_network_learns_targets_and_types() -> None:
    data, test = _table(), _table(500, seed=1)
    net = _small(MultiTaskNet()).fit(data[FEATURES].to_numpy(), data[["cover", "height"]].to_numpy(),
                                      data["stype"].to_numpy())
    predicted = net.predict_targets(test[FEATURES].to_numpy())
    assert predicted.shape == (500, 2)
    assert np.sqrt(np.mean((predicted[:, 0] - test["cover"]) ** 2)) < 0.5 * test["cover"].std()
    types = net.predict_types(test[FEATURES].to_numpy())
    assert set(types) <= {2, 3, 4} and (types == test["stype"]).mean() > 0.8
    proba = net.predict_proba(test[FEATURES].to_numpy())
    assert proba.shape == (500, 3) and np.allclose(proba.sum(axis=1), 1.0)


def test_fitted_network_pickles_without_the_torch_module() -> None:
    data = _table(400)
    net = _small(MultiTaskNet()).fit(data[FEATURES].to_numpy(), data[["cover"]].to_numpy(), None)
    before = net.predict_targets(data[FEATURES].to_numpy())
    restored = pickle.loads(pickle.dumps(net))
    assert restored._net is None
    assert np.allclose(restored.predict_targets(data[FEATURES].to_numpy()), before, atol=1e-5)


def test_single_target_wrappers_fit_and_predict() -> None:
    data = _table(400)
    x = data[FEATURES].to_numpy()
    regressor = make_regressor("net")
    _small(regressor.net)
    assert regressor.fit(x, data["cover"].to_numpy()).predict(x).shape == (400,)
    classifier = make_classifier("net")
    _small(classifier.net)
    assert set(classifier.fit(x, data["stype"].to_numpy()).predict(x)) <= {2, 3, 4}
    assert list(classifier.classes_) == [2, 3, 4]


def test_fit_predict_and_fit_outputs_use_one_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MultiTaskNet, "__init__", partialmethod(MultiTaskNet.__init__, steps=100, batch=128))
    data, test = _table(400), _table(100, seed=2)
    predictions = fit_predict("net", data, test, FEATURES)
    assert set(predictions) == {"cover", "height", "shrub", "stype"}
    assert all(len(v) == 100 for v in predictions.values())
    models = fit_outputs(data, FEATURES, "net")
    assert len({id(m.net) for m in models.values()}) == 1
    assert len(fit_joint(data[FEATURES].to_numpy(), data, ["cover"], None)) == 1

