"""Training caps: at most so many cells, drawn with a fixed seed.

Every training cap of the package goes through these two functions, each
call with its own seed, so that the rows a model trains on, their order and
their index labels are the same wherever a cap is taken:

- ``cap_rows``: at most ``cap`` rows of one table;
- ``cap_per_landscape``: at most ``cap`` rows of each landscape, landscapes
  in sorted order.

``cap`` None means no cap: the table is returned as it is. An integer cap is
used literally (0 gives no rows). Neither function has a seed default; the
callers pass ``TRAINING_SAMPLE_SEED`` where the seed is 0, or their own.
"""

from __future__ import annotations

import pandas as pd

TRAINING_SAMPLE_SEED = 0


def cap_rows(frame: pd.DataFrame, cap: int | None, *, seed: int, shuffle_under_cap: bool = True) -> pd.DataFrame:
    """At most ``cap`` rows of ``frame`` in random order; index labels are kept.

    With ``shuffle_under_cap`` False a table of ``cap`` rows or fewer is
    returned as it is, in its order.
    """
    if cap is None:
        return frame
    if not shuffle_under_cap and len(frame) <= cap:
        return frame
    return frame.sample(min(len(frame), cap), random_state=seed)


def cap_per_landscape(frame: pd.DataFrame, cap: int | None, *, seed: int) -> pd.DataFrame:
    """At most ``cap`` rows of each landscape, landscapes in sorted order; index labels are kept."""
    if cap is None:
        return frame
    return pd.concat([cap_rows(part, cap, seed=seed) for _, part in frame.groupby("landscape", sort=True)])


__all__ = ["TRAINING_SAMPLE_SEED", "cap_per_landscape", "cap_rows"]
