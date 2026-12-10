"""The measures of a hazard head: how well the groups of the predicted structure find groups 3 and 4.

On the scored cells (forest, LiDAR group known, a score present):

- ``g4 found``: share of the LiDAR group-4 cells predicted in group 4 (recall);
  ``g4 precision``: share of the cells predicted in group 4 that are group 4
  in LiDAR; likewise ``g3 found``, ``g3 precision``, and ``high found`` and
  ``high precision`` for groups 3 and 4 together;
- ``agreement``: share of cells whose predicted group equals the LiDAR group;
  ``under`` and ``over``: shares predicted in a lower or a higher group;
- ``height RMSE`` over the scored cells and ``height bias in g4`` over the
  group-4 cells (predicted minus LiDAR);
- ``g4 average precision`` of the score among the maritime pine, eucalypt and
  *Acacia* cells (the forest types that can be group 4), and the precision
  at the score cut that finds 30% and 50% of their group-4 cells.

The score is the closed-and-low margin of the predicted structure
(``margin``) unless a head gives a probability. A missing predicted cover
counts as 0 and a missing height as 99 m when the groups are formed.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ...methods.hazard import group_of, structure
from .base import RISKY


@contextmanager
def quiet() -> Iterator[None]:
    """Means of empty selections are NaN, without the warnings numpy gives for them."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def margin(cover: np.ndarray, height: np.ndarray) -> np.ndarray:
    """How far a predicted structure lies inside closed and low: cover above 0.5 in steps of 0.05 (~1 m) and
    height below 8 m, the smaller of the two."""
    return np.minimum((cover - 0.5) * 20.0, 8.0 - height)


def head_measures(
    types: np.ndarray,
    cover: np.ndarray,
    height: np.ndarray,
    forest: np.ndarray,
    cover_hat: np.ndarray,
    height_hat: np.ndarray,
    score: np.ndarray,
    shapes: np.ndarray | None = None,
) -> dict[str, float]:
    """The measures of one head on the panel cells.

    ``types`` holds the forest type of each cell (None or NaN outside the
    forest types: taken as diverse forest), ``cover`` and ``height`` the
    LiDAR values, ``forest`` the cells scored; ``shapes``, when given,
    replaces the structure of the predicted cover and height.
    """
    from sklearn.metrics import average_precision_score

    kinds = pd.Series(types, dtype=object)
    filled = kinds.fillna("diverse").to_numpy(dtype=object)
    risky = kinds.isin(RISKY).to_numpy()
    lidar = group_of(filled, structure(cover, height))
    if shapes is None:
        shapes = structure(np.nan_to_num(cover_hat), np.nan_to_num(height_hat, nan=99.0))
    guess = group_of(filled, shapes)
    ok = forest & (lidar > 0) & np.isfinite(score)
    four = ok & (lidar == 4)
    with quiet():
        row = {
            "g4 found": (guess[four] == 4).mean(),
            "g4 precision": (lidar[ok & (guess == 4)] == 4).mean() if (ok & (guess == 4)).any() else np.nan,
            "g3 found": (guess[ok & (lidar == 3)] == 3).mean(), "g3 precision": (lidar[ok & (guess == 3)] == 3).mean(),
            "agreement": (guess[ok] == lidar[ok]).mean(), "under": (guess[ok] < lidar[ok]).mean(),
            "over": (guess[ok] > lidar[ok]).mean(),
            "high found": (guess[ok & (lidar >= 3)] >= 3).mean(), "high precision": (lidar[ok & (guess >= 3)] >= 3).mean(),
            "height RMSE": np.sqrt(np.nanmean((height_hat[ok] - height[ok]) ** 2)),
            "height bias in g4": np.nanmean((height_hat - height)[four]),
        }
        pool = ok & risky
        truth = lidar[pool] == 4
        row["g4 average precision"] = average_precision_score(truth, score[pool])
        for want in (0.3, 0.5):
            cut = np.quantile(score[pool][truth], 1 - want)
            row[f"precision at {want:.0%} of g4 found"] = truth[score[pool] >= cut].mean()
    return {k: float(v) for k, v in row.items()}


def confirm_measures(types: np.ndarray, cover: np.ndarray, height: np.ndarray, cover_hat: np.ndarray,
                     height_hat: np.ndarray) -> dict[str, float]:
    """The measures of a confirmation run on its forest cells (``types`` as in `head_measures`; no cell
    without a prediction, the score is the margin)."""
    from sklearn.metrics import average_precision_score

    kinds = pd.Series(types, dtype=object)
    filled = kinds.fillna("diverse").to_numpy(dtype=object)
    lidar = group_of(filled, structure(cover, height))
    guess = group_of(filled, structure(cover_hat, height_hat))
    ok = lidar > 0
    four = ok & (lidar == 4)
    risky = kinds.isin(RISKY).to_numpy() & ok
    score = margin(cover_hat, height_hat)
    with quiet():
        row = {"cells": int(ok.sum()), "g4 cells": int(four.sum()), "g4 found": (guess[four] == 4).mean(),
               "g4 precision": (lidar[ok & (guess == 4)] == 4).mean(),
               "g4 AP": average_precision_score(lidar[risky] == 4, score[risky]),
               "g3 found": (guess[ok & (lidar == 3)] == 3).mean(), "g3 precision": (lidar[ok & (guess == 3)] == 3).mean(),
               "agreement": (guess[ok] == lidar[ok]).mean(), "under": (guess[ok] < lidar[ok]).mean(),
               "over": (guess[ok] > lidar[ok]).mean(),
               "height RMSE": float(np.sqrt(np.mean((height_hat[ok] - height[ok]) ** 2)))}
    return {k: (v if isinstance(v, int) else float(v)) for k, v in row.items()}


def group_table(lidar: np.ndarray, guess: np.ndarray, classes: tuple[int, ...] = (1, 2, 3, 4), *,
                ordinal: bool = True) -> pd.DataFrame:
    """How each LiDAR class is predicted, on the cells with a class from both (``lidar`` and ``guess`` above 0).

    One row per class of ``classes`` and a row ``all``; columns ``cells``,
    ``share`` (of the scored cells), ``right``, ``under`` and ``over``
    (predicted in a lower or a higher class: NaN where no such class exists or
    the classes have no order) and ``other`` (in another class). On the cells
    that `head_measures` scores, the row ``all`` gives its ``agreement``,
    ``under`` and ``over``, and the rows 3 and 4 its ``g3 found`` and ``g4 found``.
    """
    lidar, guess = np.asarray(lidar), np.asarray(guess)
    ok = (lidar > 0) & (guess > 0)
    truth, found = lidar[ok], guess[ok]
    total = int(ok.sum())
    rows: dict[object, dict[str, float]] = {}
    with quiet():
        for k in classes:
            mine = truth == k
            n = int(mine.sum())
            rows[k] = {"cells": float(n), "share": n / total if total else np.nan,
                       "right": (found[mine] == k).mean() if n else np.nan,
                       "under": (found[mine] < k).mean() if ordinal and n and k > min(classes) else np.nan,
                       "over": (found[mine] > k).mean() if ordinal and n and k < max(classes) else np.nan,
                       "other": (found[mine] != k).mean() if n else np.nan}
        rows["all"] = {"cells": float(total), "share": 1.0 if total else np.nan,
                       "right": (found == truth).mean() if total else np.nan,
                       "under": (found < truth).mean() if ordinal and total else np.nan,
                       "over": (found > truth).mean() if ordinal and total else np.nan,
                       "other": (found != truth).mean() if total else np.nan}
    return pd.DataFrame(rows).T.astype(float)


def smooth(meta: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Mean of a cell and its neighbours (3 x 3) over the cells that have a value; ``meta``: landscape, row, col
    of the same cells, with a default index."""
    out = np.full(len(meta), np.nan)
    for _name, part in meta.groupby("landscape"):
        i = part.index.to_numpy()
        r, c = part["row"].to_numpy(), part["col"].to_numpy()
        grid = np.full((r.max() + 3, c.max() + 3), np.nan)
        grid[r + 1, c + 1] = values[i]
        stack = np.stack([np.roll(grid, (dr, dc), axis=(0, 1)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
        with quiet():
            mean = np.nanmean(stack, axis=0)
        out[i] = np.where(np.isfinite(values[i]), mean[r + 1, c + 1], np.nan)
    return out


def crossfit_cut(types: np.ndarray, lidar: np.ndarray, forest: np.ndarray, fold: np.ndarray, cover_hat: np.ndarray,
                 height_hat: np.ndarray, folds: int) -> np.ndarray:
    """A shift of the predicted height per fold, chosen on the other folds: the step of 0.5 m from 0 to 4 m whose
    F2 of group 4 (finding counts double) is highest; ``types`` filled (no missing type)."""
    shift = np.zeros(len(lidar))
    for k in range(folds):
        others = forest & (fold != k) & (lidar > 0) & np.isfinite(height_hat)
        best, best_f = 0.0, -1.0
        for s in np.arange(0.0, 4.01, 0.5):
            g = group_of(types[others], structure(np.nan_to_num(cover_hat[others]), height_hat[others] - s))
            tp = ((g == 4) & (lidar[others] == 4)).sum()
            found, prec = tp / max((lidar[others] == 4).sum(), 1), tp / max((g == 4).sum(), 1)
            f = 5 * prec * found / max(4 * prec + found, 1e-9)
            if f > best_f:
                best, best_f = s, f
        shift[fold == k] = best
    return shift


__all__ = ["confirm_measures", "crossfit_cut", "group_table", "head_measures", "margin", "quiet", "smooth"]
