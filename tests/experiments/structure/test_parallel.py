import pandas as pd

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import (
    classes,
    curve,
    heldout,
    layers,
    reliability,
    scaling,
)
from structure_from_embeddings.methods import models

FOLDS = {"block_size_m": 800.0, "buffer_m": 200.0}


def test_parallel_experiments_use_the_shared_runner(data, monkeypatch) -> None:
    # The runner itself runs in parallel in tests/methods/test_models.py; here it runs
    # in this process and records the jobs each experiment hands it.
    features = embedding_columns(data)
    jobs: list[int] = []
    original = models.run_calls

    def sequential(calls, n_jobs, function):
        jobs.append(n_jobs)
        return original(calls, 1, function)

    monkeypatch.setattr(models, "run_calls", sequential)
    runs = {
        "within": lambda n: heldout.within_landscape(
            data, features, ("ridge",), n_jobs=n, **FOLDS
        ),
        "unseen": lambda n: heldout.unseen_landscape(
            data, features, ("ridge",), n_boot=0, max_train_cells=500, n_jobs=n
        )[0],
        "layers": lambda n: layers.layer_skill(
            data, features, kind="ridge", seeds=(1977,), n_jobs=n, **FOLDS
        ),
        "curve": lambda n: curve.learning_curve(
            data, features, ("ridge",), subsets=2, max_train_cells=500, n_jobs=n
        ),
        "reliability": lambda n: reliability.reliability(
            data, features, kind="ridge", members=2, n_jobs=n
        ),
        "classes": lambda n: classes.coarse_classes(
            data, features, max_train_cells=100, n_jobs=n
        ),
        "scaling": lambda n: scaling.scaling(
            data, features, pool=["north", "centre"], panel=["south"], steps=(1,), repeats=2,
            kind="ridge", n_jobs=n,
        ),
    }
    for name, run in runs.items():
        jobs.clear()
        one = run(1)
        assert jobs == [1], name
        jobs.clear()
        three = run(3)
        assert jobs == [3], name
        pd.testing.assert_frame_equal(one, three)
