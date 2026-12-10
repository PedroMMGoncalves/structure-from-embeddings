"""Two tests that use the yearly embedding trajectory of a landscape.

A landscape flown twice has embeddings for every year between the flights.
``data.yearly.build_yearly_embeddings`` reads them all on the landscape's
40 m grid and stores ``<data_root>/<name>/yearly_40m.parquet`` (``cell_id``
and one column ``y<year>_<band>`` per year and embedding band).

On the paired landscapes of the update test (``experiments.update``) the
trajectory answers two questions:

- ``map age``: a map of the new year made with the old LiDAR and the
  embeddings of an earlier year ``Y``. Its error against the new LiDAR, as a
  function of ``new year - Y``, is how fast an updated map goes out of date.
  The same curve without the old LiDAR (embeddings of year ``Y`` alone) is
  given beside it;
- ``trajectory``: the old LiDAR and the embeddings of every year between the
  flights, against the old LiDAR and only the two end years.

Folds, training caps and scores are those of the update test. With
``--neural`` three temporal networks join the strategies
(``temporal_strategies``): a small transformer over the yearly embeddings
between the flights, plus the old LiDAR structure as one more token, a
multilayer perceptron given the same numbers flattened, and the same
perceptron given only the two flight years. Needs ``torch``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..base.errors import DataError
from ..data.landscapes import Landscape
from ..data.pairs import STRUCTURE_COLUMNS, load_pairs
from ..data.subsample import cap_per_landscape
from ..data.tables import TABLES
from ..data.yearly import YEARLY_TABLE, year_columns
from ..methods.models import make_regressor
from ..methods.netmodel import device as torch_device
from ..methods.netmodel import torch_module
from ..methods.results import RESULT_COLUMNS
from ..methods.stats import subset_rows
from ..methods.validation import (
    CLUSTER_GAP_KM,
    FOLD_SEED,
    cluster_folds,
    cluster_record,
    landscape_clusters,
    landscape_order,
)
from .update import changed_cells

if TYPE_CHECKING:
    from ..base.runs import Run


def add_trajectory(tables: Sequence[pd.DataFrame], registry: dict[str, Landscape],
                   data_root: str | Path) -> list[pd.DataFrame]:
    """Join each paired table (``new_cell_id``) with its landscape's yearly embeddings."""
    out = []
    for table in tables:
        name = str(table["landscape"].iloc[0])
        path = registry[name].directory(data_root) / YEARLY_TABLE
        if not path.is_file():
            continue
        yearly = pd.read_parquet(path).rename(columns={"cell_id": "new_cell_id"})
        joined = table.merge(yearly, on="new_cell_id", how="inner")
        out.append(joined.dropna(subset=[c for c in yearly.columns if c != "new_cell_id"]))
    if not out:
        raise DataError(f"no paired landscape has {YEARLY_TABLE}; run `sfe {TABLES['yearly'].command}` first")
    return out


def trajectory_predictors(years: Sequence[int], first: int, last: int) -> dict[str, list[str]]:
    """Predictor sets, named ``<strategy> | <year>``; the year is the newest embedding used."""
    old = [f"old_{c}" for c in STRUCTURE_COLUMNS]
    sets: dict[str, list[str]] = {}
    for year in years:
        sets[f"update | {year}"] = [*old, *year_columns(first), *year_columns(year)] if year != first \
            else [*old, *year_columns(first)]
        sets[f"embeddings | {year}"] = year_columns(year)
    sets[f"trajectory | {last}"] = [*old, *(c for y in years for c in year_columns(y))]
    return sets


def trajectory_test(
    tables: Sequence[pd.DataFrame],
    years: Sequence[int],
    *,
    kind: str = "trees",
    folds: int = 5,
    targets: Sequence[str] = ("cover", "height", "shrub"),
    max_train_cells: int | None = 6000,
    seed: int = FOLD_SEED,
    extra: Callable[[pd.DataFrame, pd.DataFrame, Sequence[str]], dict[str, dict[str, np.ndarray]]] | None = None,
    log: Callable[[str], None] | None = None,
    clusters: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Score the map-age curve and the full trajectory on paired landscapes.

    ``extra(train, test, targets)`` may add strategies of its own (the
    neural models), returning ``{name: {target: predictions}}``; it sees the
    same folds and training cells. ``clusters`` (the cluster of each
    landscape) makes the folds deal whole clusters of nearby landscapes;
    without it every landscape is its own cluster.
    """
    years = sorted(years)
    first, last = years[0], years[-1]
    data = pd.concat(tables, ignore_index=True)
    names = landscape_order(data)
    if len(names) < folds:
        raise DataError(f"the trajectory test needs at least {folds} paired landscapes")
    sets = trajectory_predictors(years, first, last)
    sets["persistence | " + str(first)] = []
    fold_of = cluster_folds(names, folds, seed, clusters)
    rows: list[dict[str, Any]] = []
    for fold in range(folds):
        test_names = [n for n in names if fold_of[n] == fold]
        train = cap_per_landscape(data[~data["landscape"].isin(test_names)], max_train_cells, seed=seed)
        test = data[data["landscape"].isin(test_names)]
        predictions: dict[str, dict[str, np.ndarray]] = {}
        for label, columns in sets.items():
            if not columns:
                predictions[label] = {t: test[f"old_{t}"].to_numpy() for t in targets}
                continue
            predictions[label] = {}
            for target in targets:
                model = make_regressor(kind).fit(train[columns].to_numpy(), train[f"new_{target}"].to_numpy())
                predictions[label][target] = model.predict(test[columns].to_numpy())
        if extra is not None:
            predictions |= extra(train, test, targets)
        changed = changed_cells(test)
        for name in test_names:
            mask = (test["landscape"] == name).to_numpy()
            for label, predicted in predictions.items():
                strategy, year = label.split(" | ")
                base = {"experiment": "trajectory", "test": name, "predictors": strategy,
                        "model": kind if strategy in ("update", "embeddings", "trajectory") else strategy,
                        "k": last - int(year)}
                rows += subset_rows(base, test[mask], {t: p[mask] for t, p in predicted.items()},
                                    changed[mask], targets)
        if log:
            log(f"trajectory: fold {fold + 1} of {folds} done")
    return pd.DataFrame(rows)[list(RESULT_COLUMNS)]


def _sequence_arrays(frame: pd.DataFrame, years: Sequence[int], structure: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    seq = np.stack([frame[year_columns(y)].to_numpy(np.float32) for y in years], axis=1)
    old = frame[[f"old_{c}" for c in structure]].to_numpy(np.float32)
    return seq, old


def _temporal_net(torch: Any, bands: int, n_old: int, n_years: int, n_out: int, sequence: bool,
                  width: int = 64) -> Any:
    nn = torch.nn

    class Temporal(nn.Module):  # type: ignore[name-defined,misc]
        def __init__(self) -> None:
            super().__init__()
            self.sequence = sequence
            if sequence:
                self.embed = nn.Linear(bands, width)
                self.old = nn.Linear(n_old, width)
                self.position = nn.Parameter(torch.zeros(n_years + 1, width))
                layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.1, batch_first=True)
                self.encoder = nn.TransformerEncoder(layer, 2)
                self.head = nn.Linear(width, n_out)
            else:
                self.mlp = nn.Sequential(
                    nn.Linear(bands * n_years + n_old, 256), nn.GELU(), nn.Dropout(0.1),
                    nn.Linear(256, 128), nn.GELU(), nn.Linear(128, n_out))

        def forward(self, seq: Any, old: Any) -> Any:
            if not self.sequence:
                return self.mlp(torch.cat([seq.flatten(1), old], 1))
            tokens = torch.cat([self.old(old)[:, None], self.embed(seq)], 1) + self.position
            return self.head(self.encoder(tokens)[:, 0])

    return Temporal()


def temporal_strategies(
    years: Sequence[int],
    *,
    epochs: int = 30,
    batch: int = 1024,
    seed: int = 1977,
    log: Callable[[str], None] | None = None,
) -> Callable[[pd.DataFrame, pd.DataFrame, Sequence[str]], dict[str, dict[str, np.ndarray]]]:
    """The ``extra`` strategies of the trajectory test: transformer, its MLP control, MLP on two years."""
    years = sorted(years)

    def run(train: pd.DataFrame, test: pd.DataFrame, targets: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
        torch = torch_module("the neural heads")
        torch.manual_seed(seed)
        device = torch_device(torch)
        seq, old = _sequence_arrays(train, years, STRUCTURE_COLUMNS)
        t_seq, t_old = _sequence_arrays(test, years, STRUCTURE_COLUMNS)
        s_mean, s_std = seq.reshape(-1, seq.shape[-1]).mean(0), seq.reshape(-1, seq.shape[-1]).std(0) + 1e-6
        o_mean, o_std = old.mean(0), old.std(0) + 1e-6
        y = train[[f"new_{t}" for t in targets]].to_numpy(np.float32)
        y_mean, y_std = y.mean(0), y.std(0) + 1e-6

        def tensors(s: np.ndarray, o: np.ndarray) -> tuple[Any, Any]:
            return (torch.from_numpy(((s - s_mean) / s_std).astype(np.float32)).to(device),
                    torch.from_numpy(((o - o_mean) / o_std).astype(np.float32)).to(device))

        x_seq, x_old = tensors(seq, old)
        x_y = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32)).to(device)
        test_seq, test_old = tensors(t_seq, t_old)
        out: dict[str, dict[str, np.ndarray]] = {}
        every, flights = list(range(len(years))), [0, len(years) - 1]
        for label, sequence, picked in (("transformer", True, every), ("mlp on the trajectory", False, every),
                                        ("mlp on the flight years", False, flights)):
            started = time.time()
            train_seq, apply_seq = x_seq[:, picked], test_seq[:, picked]
            net = _temporal_net(torch, seq.shape[-1], old.shape[-1], len(picked), len(targets),
                                sequence).to(device)
            optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            steps = epochs * int(np.ceil(len(y) / batch))
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps)
            generator = torch.Generator(device=device).manual_seed(seed)
            net.train()
            for _ in range(epochs):
                order = torch.randperm(len(y), device=device, generator=generator)
                for start in range(0, len(y), batch):
                    pick = order[start:start + batch]
                    loss = ((net(train_seq[pick], x_old[pick]) - x_y[pick]) ** 2).mean()
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                    schedule.step()
            net.eval()
            with torch.no_grad():
                predicted = torch.cat([net(apply_seq[i:i + 8192], test_old[i:i + 8192])
                                       for i in range(0, len(apply_seq), 8192)]).cpu().numpy()
            predicted = predicted * y_std + y_mean
            out[f"{label} | {years[-1]}"] = {t: predicted[:, i] for i, t in enumerate(targets)}
            if log:
                log(f"  {label}: {time.time() - started:.0f} s")
        return out

    return run


def run_trajectory(
    registry: dict[str, Landscape],
    data_root: str | Path,
    suffix: str,
    run: Run,
    *,
    years: Sequence[int],
    kind: str,
    folds: int,
    neural: bool,
    log: Callable[[str], None],
    cluster_km: float = CLUSTER_GAP_KM,
) -> pd.DataFrame:
    """``sfe evaluate trajectory``: the map-age and trajectory test, written to ``results.csv`` of ``run``.

    The folds deal clusters of pairs whose boxes lie closer than ``cluster_km``
    km, returned in ``attrs["clusters"]`` of the result for the manifest.
    """
    tables = add_trajectory(load_pairs(registry, data_root, suffix), registry, data_root)
    log(f"{len(tables)} paired landscape(s) with yearly embeddings, "
        f"{sum(len(t) for t in tables)} cells")
    names = [str(table["landscape"].iloc[0]) for table in tables]
    clusters = landscape_clusters([registry[name] for name in names], cluster_km)
    extra = None
    if neural:
        extra = temporal_strategies(years, log=log)
    results = trajectory_test(tables, years, kind=kind, folds=folds, extra=extra, log=log, clusters=clusters)
    results.to_csv(run.path("results.csv"), index=False)
    results.attrs["clusters"] = cluster_record(clusters, cluster_km)
    return results


__all__ = [
    "add_trajectory",
    "run_trajectory",
    "temporal_strategies",
    "trajectory_predictors",
    "trajectory_test",
]
