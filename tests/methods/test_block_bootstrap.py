"""The block bootstrap gives an exact interval for a seed (review 7.2)."""

import numpy as np

from structure_from_embeddings.methods.stats import block_bootstrap


def test_the_interval_of_a_seed_is_the_percentile_of_the_block_draws() -> None:
    # four blocks of five cells, each block one value: a draw's mean is the mean of the four blocks it picks
    values = np.repeat([0.0, 1.0, 2.0, 3.0], 5)
    blocks = np.repeat([7, 3, 5, 1], 5)  # labels in any order: blocks are taken in sorted label order

    def mean(index: np.ndarray) -> float:
        return float(values[index].mean())

    rng = np.random.default_rng(11)
    block_values = np.array([3.0, 1.0, 2.0, 0.0])  # the values of blocks 1, 3, 5 and 7
    draws = [block_values[rng.integers(0, 4, 4)].mean() for _ in range(40)]
    expected = (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)))
    assert block_bootstrap(mean, blocks, n_boot=40, seed=11) == expected
    assert block_bootstrap(mean, blocks, n_boot=40, seed=11, level=0.5) == (
        float(np.quantile(draws, 0.25)), float(np.quantile(draws, 0.75)))
