"""Structural fire hazard groups of Fernandes (2009) from canopy cover and stand height.

Fernandes (2009) simulated surface fire spread, fireline intensity and crown
fire potential for the forest types of the Portuguese national forest
inventory under one dry, windy scenario. Each type is a dominant species
group with a simple structure, open or closed canopy and low or tall stand,
and the types fall into four hazard groups, 1 (lowest) to 4 (highest):

=========================================  =========  ===========  ==========  ========
Forest type                                Open,      Closed,      Closed,     Open,
                                           tall       tall         low         low
=========================================  =========  ===========  ==========  ========
Diverse forests, cork oak, deciduous oaks  1          1            2           3
Maritime pine                              1          2            4           3
Eucalypt                                   2          2            4           3
Acacia                                     1          1            4           3
=========================================  =========  ===========  ==========  ========

Deciduous oaks and *Acacia* occur only as closed, low types in the inventory
typology; their other structures take the group of the diverse forests.

The paper reports class means, not limits (Table III: crown cover of 22-44%
in open types and 60-84% in closed ones; stand height of about 6 m in low
types and 10 m in tall ones). The defaults, 50% cover and 8 m, lie between
those means, and the tests repeat every score for 40, 50 and 60% cover and
6, 8 and 10 m height. A cover equal to the threshold counts as closed and a
height equal to the threshold as tall.

The forest type comes from the dominant COS 2025 level-4 class of a 40 m
cell. Cover is the share of first returns above 2 m and height the 95th
percentile of the canopy height model, from LiDAR or from a model.

``mapped_class`` adds a class 0 for land outside forest, using the height
(5 m) and cover (10%) thresholds of the FAO forest definition applied to each
cell, without its area and land-use criteria. It serves maps where the
forest type is unknown and every cell takes the groups of one type.

The groups describe a structural potential under one simulated weather
scenario; they are not an observation of fire behaviour.

Fernandes, P. M.: Combining forest structure data and fuel modelling to
classify fire hazard in Portugal, Ann. For. Sci., 66, 415,
https://doi.org/10.1051/forest/2009013, 2009.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import pandas as pd

from ..base.errors import ConfigError

Numbers: TypeAlias = Sequence[float] | np.ndarray | pd.Series
Labels: TypeAlias = Sequence[str] | np.ndarray | pd.Series

COVER_CUT = 0.5
HEIGHT_CUT = 8.0
COVER_CUTS = (0.4, 0.5, 0.6)
HEIGHT_CUTS = (6.0, 8.0, 10.0)
FOREST_HEIGHT_M = 5.0
FOREST_COVER = 0.1
GROUP_LABELS = (1, 2, 3, 4)

# COS 2025 level-4 forest classes and the forest types of Fernandes (2009)
FOREST_TYPES: dict[str, str] = {
    "5.1.1.1": "cork_oak",
    "5.1.1.2": "diverse",  # holm oak
    "5.1.1.3": "deciduous_oak",
    "5.1.1.4": "diverse",  # chestnut
    "5.1.1.5": "diverse",  # carob
    "5.1.1.6": "eucalypt",
    "5.1.1.7": "acacia",
    "5.1.1.8": "diverse",  # other broadleaves
    "5.1.2.1": "maritime_pine",
    "5.1.2.2": "diverse",  # stone pine
    "5.1.2.3": "diverse",  # other conifers
}
# The groups of Fernandes (2009), section 3 (p. 415p6), which lists 19 forest types (its Table I). Group 2 reads:
# "Closed, low woodlands of deciduous oaks, Q. suber and diverse forests [...], closed and tall P. pinaster
# forest, and tall (either open or dense) E. globulus stands": open and tall eucalypt is named in group 2, the
# one open and tall type outside group 1 ("Open and tall forest types, and closed and tall Q. suber and diverse
# forests"). Deciduous oaks and Acacia are listed as closed and low only; their other structures take the row
# of the diverse forests.
_DIVERSE = {"open_tall": 1, "closed_tall": 1, "closed_low": 2, "open_low": 3}
GROUPS: dict[str, dict[str, int]] = {
    "diverse": _DIVERSE,
    "cork_oak": dict(_DIVERSE),
    "deciduous_oak": dict(_DIVERSE),
    "maritime_pine": {"open_tall": 1, "closed_tall": 2, "closed_low": 4, "open_low": 3},
    "eucalypt": {"open_tall": 2, "closed_tall": 2, "closed_low": 4, "open_low": 3},
    "acacia": {"open_tall": 1, "closed_tall": 1, "closed_low": 4, "open_low": 3},
}
_LOOKUP = {(forest, shape): group for forest, row in GROUPS.items() for shape, group in row.items()}


def check_thresholds(cover_cut: float, height_cut: float) -> None:
    """Raise ``ConfigError`` for a cover threshold outside (0, 1) or a height threshold that is not positive."""
    if not 0.0 < cover_cut < 1.0:
        raise ConfigError(f"the cover threshold must lie between 0 and 1, got {cover_cut}")
    if not height_cut > 0.0:
        raise ConfigError(f"the height threshold must be positive, got {height_cut}")


def structure(cover: Numbers, height: Numbers,
              cover_cut: float = COVER_CUT, height_cut: float = HEIGHT_CUT) -> np.ndarray:
    """Structure of each cell (``open_tall``, ``closed_tall``, ``closed_low``, ``open_low``).

    Cells with a missing cover or height get an empty string.
    """
    check_thresholds(cover_cut, height_cut)
    cover, height = np.asarray(cover, dtype=float), np.asarray(height, dtype=float)
    if cover.shape != height.shape:
        raise ValueError(f"cover and height differ in shape: {cover.shape} and {height.shape}")
    closed, tall = cover >= cover_cut, height >= height_cut
    out = np.where(closed, np.where(tall, "closed_tall", "closed_low"),
                   np.where(tall, "open_tall", "open_low")).astype(object)
    out[~(np.isfinite(cover) & np.isfinite(height))] = ""
    return out


def forest_type(cos_codes: Labels) -> np.ndarray:
    """Forest type of each COS level-4 code; an empty string for classes that are not forest."""
    codes = pd.Series(np.asarray(cos_codes, dtype=object)).astype(str)
    return codes.map(FOREST_TYPES).fillna("").to_numpy(dtype=object)


def group_of(forest_types: Labels, structures: Labels) -> np.ndarray:
    """Hazard group of each (forest type, structure) pair; 0 when either is unknown."""
    types, shapes = np.asarray(forest_types, dtype=object), np.asarray(structures, dtype=object)
    if types.shape != shapes.shape:
        raise ValueError(f"forest types and structures differ in shape: {types.shape} and {shapes.shape}")
    return np.fromiter((_LOOKUP.get((t, s), 0) for t, s in zip(types, shapes, strict=True)),
                       dtype=np.int8, count=types.size)


def hazard_group(forest_types: Labels, cover: Numbers, height: Numbers, cover_cut: float = COVER_CUT,
                 height_cut: float = HEIGHT_CUT) -> np.ndarray:
    """Hazard group 1-4 of each cell; 0 where the forest type is unknown or cover or height is missing."""
    return group_of(forest_types, structure(cover, height, cover_cut, height_cut))


def mapped_class(cover: Numbers, height: Numbers,
                 cover_cut: float = COVER_CUT, height_cut: float = HEIGHT_CUT, forest: str = "diverse",
                 forest_height: float = FOREST_HEIGHT_M, forest_cover: float = FOREST_COVER) -> np.ndarray:
    """Hazard group of one forest type with 0 for land outside forest; -1 where cover or height is missing.

    An unknown ``forest`` is a ``ConfigError``.
    """
    if forest not in GROUPS:
        raise ConfigError(f"unknown forest type {forest!r}; known: {', '.join(GROUPS)}")
    cover, height = np.asarray(cover, dtype=float), np.asarray(height, dtype=float)
    group = hazard_group(np.full(cover.shape, forest, dtype=object), cover, height, cover_cut, height_cut)
    valid = np.isfinite(cover) & np.isfinite(height)
    outside = valid & ((height < forest_height) | (cover < forest_cover))
    return np.where(~valid, -1, np.where(outside, 0, group)).astype(np.int8)


__all__ = [
    "COVER_CUT",
    "COVER_CUTS",
    "FOREST_COVER",
    "FOREST_HEIGHT_M",
    "FOREST_TYPES",
    "GROUPS",
    "GROUP_LABELS",
    "HEIGHT_CUT",
    "HEIGHT_CUTS",
    "check_thresholds",
    "forest_type",
    "group_of",
    "hazard_group",
    "mapped_class",
    "structure",
]
