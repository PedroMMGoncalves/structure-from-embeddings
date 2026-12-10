"""The tables of the battery: ``battery.csv`` (every variant on the panel test) and ``confirm.csv``.

``battery.csv``, one row per head, in the order of the variants file: the
reference; each variant with a cover or height prediction; a probability of
closed and low turned into a structure at 0.5, 0.3 and 0.2; the most probable
of the four structures; for the reference, ``trees1000``, ``context``,
``logheight`` and every network variant also the 3 x 3 smoothed prediction
and the height cut chosen in the training folds; and the mean of the
network ``mlp`` with the reference, ``trees1000`` and ``context``.

``compare.csv`` and ``compare_pairs.csv``: the measures of the mean
prediction of the runs of each row of ``compare`` (seed means), and the
paired landscape-block intervals of the first row of each pair minus the
second (``intervals.bootstrap_table``).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ...base.errors import DataError
from ...methods.hazard import group_of, structure
from .base import FOLDS, SHAPES, HeadBase
from .measures import confirm_measures, crossfit_cut, head_measures, margin, smooth
from .variants import Catalogue, hat_name

EXTRA_HEADS = ("reference", "trees1000", "context", "logheight")  # smoothed and re-cut, with every network variant
MEAN_WITH = ("reference", "trees1000", "context")  # averaged with the network "mlp"


def battery_table(work: Path, catalogue: Catalogue, log: Callable[[str], None] = print) -> tuple[pd.DataFrame, list[Path]]:
    """The measures of the reference and of every variant whose predictions exist; the files read."""
    base = HeadBase(work)
    n = base.n_panel
    meta = base.meta.iloc[:n]
    types_raw = meta["type"].to_numpy(dtype=object)
    cover, height, forest = base.cover[:n], base.height[:n], base.forest[:n]
    ref_name = catalogue.reference_name()
    ref_path = work / hat_name(ref_name, catalogue.reference[ref_name])
    if not ref_path.is_file():
        raise DataError(f"{ref_path} is missing: fit the reference first (`sfe evaluate hazard-heads fit {ref_name}`)")
    read = [ref_path]
    ref = pd.read_parquet(ref_path)
    c0, h0 = ref["cover_hat"].to_numpy(), ref["height_hat"].to_numpy()

    def measured(c: np.ndarray, h: np.ndarray, score: np.ndarray, shapes: np.ndarray | None = None) -> dict[str, float]:
        return head_measures(types_raw, cover, height, forest, c, h, score, shapes=shapes)

    rows = {"reference (embeddings, 200 trees)": measured(c0, h0, margin(c0, h0))}
    types = meta["type"].fillna("diverse").to_numpy(dtype=object)
    lidar = group_of(types, structure(cover, height))
    fold = base.fold[:n]
    hats = {}
    for name, spec in catalogue.variants.items():
        path = work / hat_name(name, spec)
        if not path.is_file():
            continue
        read.append(path)
        hat = pd.read_parquet(path)
        c = hat["cover_hat"].to_numpy() if "cover_hat" in hat else c0
        h = hat["height_hat"].to_numpy() if "height_hat" in hat else h0
        hats[name] = (c, h)
        if "height_hat" in hat or "cover_hat" in hat:
            rows[name] = measured(c, h, margin(c, h))
        if "p_closed_low" in hat:
            p = hat["p_closed_low"].to_numpy()
            for cut in (0.5, 0.3, 0.2):
                hh = np.where(p >= cut, np.minimum(h, 7.99), np.maximum(h, 8.0))
                cc = np.where(p >= cut, np.maximum(c, 0.5), c)
                rows[f"{name}: closed and low when probability >= {cut}"] = measured(cc, hh, p)
        if "p_closed_low" not in hat and "p_open_tall" in hat:
            proba = hat[[f"p_{s}" for s in SHAPES]].to_numpy()
            shapes = np.array(SHAPES, dtype=object)[np.nan_to_num(proba, nan=0.0).argmax(axis=1)]
            score = np.where(np.isfinite(proba[:, 0]), proba[:, 2], np.nan)
            rows[f"{name}: most probable structure"] = measured(c0, h0, score, shapes)
    extra = {"reference": (c0, h0), **hats}
    for name, (c, h) in extra.items():
        if name not in EXTRA_HEADS and not name.startswith("mlp"):
            continue
        cs, hs = smooth(meta, c), smooth(meta, h)
        rows[f"{name} + smoothed 3x3"] = measured(cs, hs, margin(cs, hs))
        shift = crossfit_cut(types, lidar, forest, fold, c, h, FOLDS)
        rows[f"{name} + height cut chosen in training folds (mean +{shift.mean():.1f} m)"] = \
            measured(c, h - shift, margin(c, h - shift))
    if "mlp" in hats:
        for other in MEAN_WITH:
            if other in extra:
                c, h = (extra[other][0] + hats["mlp"][0]) / 2, (extra[other][1] + hats["mlp"][1]) / 2
                rows[f"mean of {other} and mlp"] = measured(c, h, margin(c, h))
    log(f"{len(hats)} variants with predictions in {work}")
    return pd.DataFrame(rows).T, read


def confirm_table(work: Path, catalogue: Catalogue, log: Callable[[str], None] = print) -> tuple[pd.DataFrame, list[Path]]:
    """The measures of each row of ``confirm_table`` whose runs exist (cover and height averaged over the runs),
    each read with the meta of the base its runs were fitted on."""
    from .intervals import MetaCache, run_base

    meta_of = MetaCache(work)
    meta_of("c_")
    rows, inputs = {}, list[Path]()
    for label, names in catalogue.confirm_table.items():
        paths = [work / hat_name(name, catalogue.confirm[name]) for name in names]
        if not all(p.is_file() for p in paths):
            log(f"{label}: skipped, {', '.join(p.name for p in paths if not p.is_file())} missing")
            continue
        hs = [pd.read_parquet(p) for p in paths]
        inputs += [p for p in paths if p not in inputs]
        idx = hs[0].index.to_numpy()
        c = np.mean([x["cover_hat"].to_numpy() for x in hs], 0)
        h = np.mean([x["height_hat"].to_numpy() for x in hs], 0)
        m = meta_of(run_base(catalogue, names)).iloc[idx]
        rows[label] = confirm_measures(m["type"].to_numpy(dtype=object), m["cover"].to_numpy(float),
                                       m["height"].to_numpy(float), c, h)
    return pd.DataFrame(rows).T, [*meta_of.paths, *inputs]


def compare_tables(work: Path, catalogue: Catalogue, draws: int = 2000,
                   log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """The measures of each row of ``compare`` whose runs all exist, and the paired intervals of its pairs."""
    from .intervals import DRAWS, landscape_counts, pair_table

    base = HeadBase(work)
    n = base.n_panel
    meta = base.meta.iloc[:n]
    types_raw = meta["type"].to_numpy(dtype=object)
    cover, height, forest = base.cover[:n], base.height[:n], base.forest[:n]
    rows, hats, read = {}, {}, [base.file("b_meta.parquet")]
    for label, names in catalogue.compare.rows.items():
        paths = [work / hat_name(name, catalogue.spec(name)) for name in names]
        if not all(p.is_file() for p in paths):
            log(f"{label}: skipped, {', '.join(p.name for p in paths if not p.is_file())} missing")
            continue
        read += paths
        hs = [pd.read_parquet(p) for p in paths]
        c = np.mean([h["cover_hat"].to_numpy()[:n] for h in hs], 0)
        h = np.mean([x["height_hat"].to_numpy()[:n] for x in hs], 0)
        hats[label] = (c, h)
        rows[label] = head_measures(types_raw, cover, height, forest, c, h, margin(c, h))
    land, kinds = meta["landscape"].to_numpy()[forest], types_raw[forest]
    paired = {label for pair in catalogue.compare.pairs for label in pair if label in hats}
    counts = {label: landscape_counts(land, kinds, cover[forest], height[forest], hats[label][0][forest],
                                      hats[label][1][forest]) for label in paired}
    return pd.DataFrame(rows).T, pair_table(counts, catalogue.compare.pairs, draws or DRAWS), read


__all__ = ["EXTRA_HEADS", "MEAN_WITH", "battery_table", "compare_tables", "confirm_table"]
