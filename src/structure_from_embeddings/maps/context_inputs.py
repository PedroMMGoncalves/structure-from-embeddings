"""The context inputs of a model folder (``data.context``) in training, in its test and in its maps.

``check_family`` refuses a family and blocks that do not go together (the
yearly block needs a family that reads sequences, and such a family needs
the yearly block). ``add_landscape_context`` adds the columns of the blocks
to the cells of the training landscapes, landscape by landscape, so that
the neighbourhood is that of the whole landscape; cells left without a
value (the DEM has none there) leave the training, with a line in the log.
``make_estimator`` makes a family's estimator and gives a family that needs
them the names of its inputs and targets. ``context_years`` gives the
embedding years a map of a model reads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import ConfigError
from ..data.context import (
    POSITIONS,
    ContextSources,
    check_sources,
    context_frame,
    landscape_grid,
    landscape_reader,
    parse_blocks,
)
from ..data.landscapes import Landscape
from ..data.targets import CONTINUOUS_TARGETS
from ..methods.families.base import Estimator, Family


def check_family(family: Family, blocks: Sequence[str]) -> None:
    """ConfigError when the family and the blocks do not go together."""
    if "years" in blocks and not family.sequence:
        raise ConfigError(f"the yearly inputs (years) go with the temporal family, not {family.id}")
    if family.sequence and "years" not in blocks:
        raise ConfigError(f"the {family.id} family reads the yearly embeddings: give --inputs study, or a list with "
                          "years")


def make_estimator(family: Family, settings: Mapping[str, object], *, device: str, threads: int,
                   features: Sequence[str]) -> Estimator:
    """A fresh estimator; a family that reads sequences is told its input columns and targets."""
    estimator = family.make(settings, device=device, threads=threads)
    describe = getattr(estimator, "describe_inputs", None)
    if describe is not None:
        describe(list(features), list(CONTINUOUS_TARGETS))
    return estimator


def embedding_part(features: Sequence[str]) -> list[str]:
    """The embedding columns among a model's inputs."""
    return [c for c in features if c.startswith(("ae_", "te_"))]


def add_landscape_context(
    data: pd.DataFrame,
    landscapes: Sequence[Landscape],
    data_root: str | Path,
    blocks: Sequence[str],
    sources: ContextSources,
    embedding: Sequence[str],
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, list[str]]:
    """The cells with the columns of the blocks added, and those columns; cells without every value leave."""
    blocks = parse_blocks(list(blocks))
    check_sources(blocks, sources)
    parts = []
    columns: list[str] = []
    for ls in landscapes:
        at = np.flatnonzero((data["landscape"] == ls.name).to_numpy())
        if not at.size:
            continue
        cells = data.iloc[at]
        grid = landscape_grid(cells, ls.crs)
        read = landscape_reader(ls.directory(data_root), cells, int(ls.year), grid, embedding, log)
        frame = context_frame(blocks, sources, grid, cells["row"].to_numpy(), cells["col"].to_numpy(), int(ls.year),
                              read, embedding)
        frame.index = data.index[at]
        columns = list(frame.columns)
        parts.append(frame)
        log(f"{ls.name}: context inputs of {len(at)} cells ({', '.join(blocks)})")
    extra = pd.concat(parts).reindex(data.index)
    out = pd.concat([data, extra], axis=1)
    finite = np.isfinite(out[columns].to_numpy(np.float64)).all(axis=1)
    if not finite.all():
        log(f"{int((~finite).sum())} cells without every context input (no DEM value there) are left out")
        out = out[finite]
    return out, columns


def context_years(context: Mapping[str, Any] | None, year: int) -> list[int]:
    """The embedding years a map of ``year`` reads: the year, and with the yearly block the 8 before it."""
    if not context or "years" not in (context.get("blocks") or []):
        return [int(year)]
    return [int(year) - p for p in range(POSITIONS) if int(year) - p in EMBEDDING_YEARS]


__all__ = ["add_landscape_context", "check_family", "context_years", "embedding_part", "make_estimator"]
