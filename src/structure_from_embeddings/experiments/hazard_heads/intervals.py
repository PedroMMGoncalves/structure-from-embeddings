"""Landscape-block bootstrap intervals for the main rows of the panel test and of the confirmation test.

Landscapes are drawn with replacement (2000 draws, seed 2027); the counts of
the drawn landscapes are summed, so a landscape drawn twice counts twice,
and every measure is a ratio of those sums. Paired differences use the same
draws for both rows. 95% intervals: the 2.5 and 97.5 percentiles. Only the
landscapes every row scores enter the draws.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...methods.hazard import group_of, structure
from .base import SEED
from .measures import quiet
from .roots import base_file
from .variants import Catalogue, IntervalRows, hat_name

DRAWS = 2000
KEYS = ("four", "four_hit", "guess4", "three", "three_hit", "guess3", "ok", "agree", "sq")
NAMES = ("g4 found", "g4 precision", "g3 found", "g3 precision", "agreement", "height RMSE")


def landscape_counts(landscape: np.ndarray, types: np.ndarray, cover: np.ndarray, height: np.ndarray,
                     cover_hat: np.ndarray, height_hat: np.ndarray) -> pd.DataFrame:
    """Per-landscape counts from which every measure is a ratio (``types`` filled: no missing type)."""
    lidar = group_of(types, structure(cover, height))
    guess = group_of(types, structure(np.nan_to_num(cover_hat), np.nan_to_num(height_hat, nan=99.0)))
    ok = (lidar > 0) & np.isfinite(height_hat)
    d = pd.DataFrame({"landscape": landscape[ok], "four": lidar[ok] == 4, "four_hit": (lidar[ok] == 4) & (guess[ok] == 4),
                      "guess4": guess[ok] == 4, "three": lidar[ok] == 3, "three_hit": (lidar[ok] == 3) & (guess[ok] == 3),
                      "guess3": guess[ok] == 3, "ok": True, "agree": lidar[ok] == guess[ok],
                      "sq": (height_hat[ok] - height[ok]) ** 2})
    return d.groupby("landscape")[list(KEYS)].sum().astype(float)


def ratios(s: np.ndarray) -> np.ndarray:
    """``s``: (..., len(KEYS)) summed counts -> the measures of ``NAMES``."""
    k = {name: s[..., i] for i, name in enumerate(KEYS)}
    with quiet():
        return np.stack([k["four_hit"] / k["four"], k["four_hit"] / k["guess4"], k["three_hit"] / k["three"],
                         k["three_hit"] / k["guess3"], k["agree"] / k["ok"], np.sqrt(k["sq"] / k["ok"])], axis=-1)


def bootstrap_table(rows: Mapping[str, pd.DataFrame], against: str, draws: int = DRAWS, seed: int = SEED) -> pd.DataFrame:
    """Point value and 95% interval of each measure of each row, and of its difference from the row ``against``."""
    names = sorted(set.intersection(*(set(r.index) for r in rows.values())))
    if not names:
        raise DataError("the rows of the interval table share no landscape")
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(names), size=(draws, len(names)))
    ref = rows[against].loc[names].to_numpy()
    ref_b = ratios(ref[draw].sum(axis=1))
    out = {}
    for label, r in rows.items():
        x = r.loc[names].to_numpy()
        point, boot = ratios(x.sum(axis=0)), ratios(x[draw].sum(axis=1))
        with quiet():
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            dlo, dhi = np.nanpercentile(boot - ref_b, [2.5, 97.5], axis=0)
        line = {}
        for j, m in enumerate(NAMES):
            line[m] = f"{point[j]:.3f} [{lo[j]:.3f}, {hi[j]:.3f}]"
            if label != against:
                line[f"{m} - {against}"] = f"{point[j] - ratios(ref.sum(axis=0))[j]:+.3f} [{dlo[j]:+.3f}, {dhi[j]:+.3f}]"
        out[label] = line
    t = pd.DataFrame(out).T
    t.insert(0, "landscapes", len(names))
    return t


def pair_table(rows: Mapping[str, pd.DataFrame], pairs: Sequence[tuple[str, str]], draws: int = DRAWS,
               seed: int = SEED) -> pd.DataFrame:
    """Paired intervals of each pair of rows (first minus second), one line ``first  vs  second`` per pair; a pair
    with a row that is not in ``rows`` is left out."""
    out = {}
    for first, second in pairs:
        if first not in rows or second not in rows:
            continue
        table = bootstrap_table({second: rows[second], first: rows[first]}, second, draws, seed)
        line = table.loc[first, [f"{m} - {second}" for m in NAMES]].set_axis(list(NAMES))
        out[f"{first}  vs  {second}"] = pd.concat([pd.Series({"landscapes": table.loc[first, "landscapes"]}), line])
    return pd.DataFrame(out).T


def _mean_of(paths: list[Path]) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    hs = [pd.read_parquet(p) for p in paths]
    c = np.mean([x["cover_hat"].to_numpy() for x in hs], axis=0)
    h = np.mean([x["height_hat"].to_numpy() for x in hs], axis=0)
    return hs[0].index, c, h


def _present(work: Path, catalogue: Catalogue, spec: IntervalRows,
             log: Callable[[str], None]) -> dict[str, list[Path]]:
    """The rows whose runs exist, as lists of files; DataError when the row ``against`` is missing."""
    present = {}
    for label, names in spec.rows.items():
        paths = [work / hat_name(name, catalogue.spec(name)) for name in names]
        missing = [p.name for p in paths if not p.is_file()]
        if not missing:
            present[label] = paths
        elif label == spec.against:
            raise DataError(f"the row {label!r} that the others are paired with is missing: {', '.join(missing)}")
        else:
            log(f"{label}: skipped, {', '.join(missing)} missing")
    return present


def panel_intervals(work: Path, catalogue: Catalogue, draws: int = DRAWS,
                    log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """Intervals of the panel rows of ``intervals.panel`` on the forest cells of the 25 panel landscapes, and the
    paired intervals of its ``pairs``."""
    spec = catalogue.intervals["panel"]
    meta = pd.read_parquet(base_file(work, "b_meta.parquet"), columns=["landscape", "cover", "height", "type", "panel"])
    m = meta.iloc[: int(meta["panel"].sum())]
    forest = m["type"].notna().to_numpy()
    land = m["landscape"].to_numpy()[forest]
    types = m["type"].to_numpy(dtype=object)[forest]
    cover, height = m["cover"].to_numpy(float)[forest], m["height"].to_numpy(float)[forest]
    present = _present(work, catalogue, spec, log)
    rows = {}
    for label, paths in present.items():
        _index, c, h = _mean_of(paths)
        rows[label] = landscape_counts(land, types, cover, height, c[forest], h[forest])
    read = [base_file(work, "b_meta.parquet"), *sorted({p for v in present.values() for p in v})]
    return bootstrap_table(rows, spec.against, draws), pair_table(rows, spec.pairs, draws), read


def run_base(catalogue: Catalogue, names: Sequence[str]) -> str:
    """The prefix of the base the runs ``names`` were fitted on (``b_`` when they do not say, as the fits); DataError when
    their predictions, which are averaged, come from different bases."""
    prefixes = {catalogue.spec(n).get("base", "b_") for n in names}
    if len(prefixes) != 1:
        raise DataError(f"the runs {', '.join(names)} average predictions of different bases ({', '.join(sorted(prefixes))})")
    return str(prefixes.pop())


class MetaCache:
    """The meta columns of the confirmation measures, read once per base. A base with the targeted landscapes
    (``ct_``) starts with the rows of ``c_``, so its held-out rows keep their index; each run is still read with
    the meta of its own base."""

    def __init__(self, work: Path) -> None:
        self.work, self.metas, self.paths = work, dict[str, pd.DataFrame](), list[Path]()

    def __call__(self, prefix: str) -> pd.DataFrame:
        if prefix not in self.metas:
            path = base_file(self.work, f"{prefix}meta.parquet")
            if not path.is_file():
                raise DataError(f"{path} is missing: prepare the base {prefix} first")
            self.metas[prefix] = pd.read_parquet(path, columns=["landscape", "cover", "height", "type"])
            self.paths.append(path)
        return self.metas[prefix]


def confirm_intervals(work: Path, catalogue: Catalogue, draws: int = DRAWS,
                      log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """Intervals of the confirmation rows of ``intervals.confirm`` on their held-out reserve landscapes, and the
    paired intervals of its ``pairs``."""
    spec = catalogue.intervals["confirm"]
    present = _present(work, catalogue, spec, log)
    meta_of, rows = MetaCache(work), {}
    for label, paths in present.items():
        index, c, h = _mean_of(paths)
        m = meta_of(run_base(catalogue, spec.rows[label])).iloc[index.to_numpy()]
        rows[label] = landscape_counts(m["landscape"].to_numpy(), m["type"].fillna("diverse").to_numpy(dtype=object),
                                       m["cover"].to_numpy(float), m["height"].to_numpy(float), c, h)
    read = [*meta_of.paths, *sorted({p for v in present.values() for p in v})]
    return bootstrap_table(rows, spec.against, draws), pair_table(rows, spec.pairs, draws), read


__all__ = ["DRAWS", "KEYS", "NAMES", "MetaCache", "bootstrap_table", "confirm_intervals", "landscape_counts",
           "pair_table", "panel_intervals", "ratios", "run_base"]
