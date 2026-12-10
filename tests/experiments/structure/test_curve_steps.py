"""The learning curve at every step, not only the last (review 7.2)."""

import numpy as np

from structure_from_embeddings.data.embeddings import embedding_columns
from structure_from_embeddings.experiments.structure import curve as curve_module
from structure_from_embeddings.methods import models
from structure_from_embeddings.methods.stats import regression_scores


def test_the_first_step_is_the_mean_score_of_each_single_training_landscape(data) -> None:
    features = embedding_columns(data)
    curve = curve_module.learning_curve(data, features, ("ridge",), subsets=2)
    first = curve[curve["k"] == 1].set_index(["test", "target", "metric"])["value"]
    names = ["north", "centre", "south"]
    for name in names:
        test = data[data["landscape"] == name].reset_index(drop=True)
        # with two other landscapes and two draws, the first step trains on each of them alone
        scores = [regression_scores(test["cover"].to_numpy(),
                                    models.fit_predict("ridge", data[data["landscape"] == other], test, features,
                                                       ("cover",), with_types=False)["cover"])
                  for other in names if other != name]
        for metric in ("rmse", "r2", "bias"):
            expected = float(np.mean([score[metric] for score in scores]))
            assert abs(first[(name, "cover", metric)] - expected) < 1e-6, (name, metric)
