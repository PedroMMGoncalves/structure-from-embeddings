"""The one colour palette of the package, as hex strings, and ``rgb`` for raster colour tables.

Figures and the colour tables of the class rasters read these values, so a
map and the figure drawn from it use the same colours. Sequential quantities
use ``RAMP``, the six structure types ``TYPE_COLOURS`` (light to dark with
their height, green-teal) and the four structural fire hazard groups
``HAZARD`` (yellow to dark red); text stays in neutral ink.
"""

from __future__ import annotations

from collections.abc import Sequence

# surface, ink and chrome
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# categorical series in fixed order and the sequential ramp
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#e87ba4")
RAMP = ("#f0efec", "#cde2fb", "#6da7ec", "#256abf", "#0d366b")
# the six structure types, ordered by height: light to dark in one green-teal family, apart from the hazard
# groups' yellow to red, so that a structure map and a hazard map of one area cannot be read for each other
TYPE_COLOURS = ("#dcefe3", "#a9d9be", "#6fbf9c", "#3a9d80", "#1d7666", "#0b4d47")
# hazard groups 1-4: yellow to dark red, lightness falling with the group
HAZARD = ("#f7de8a", "#ef8f3f", "#c9402a", "#6b1810")
# hillshaded terrain, its swatch (the 0.55 mix of dark and light) and the wash of unchanged cells
TERRAIN_DARK = "#8a8881"
TERRAIN_LIGHT = "#dcdad3"
TERRAIN_SWATCH = (183, 181, 174)
WASH = "#fbfaf7"
# categorical slots of the hazard, update and study-area figures
BLUE = "#2a78d6"
ORANGE = "#eb6834"
RED = "#e34948"
MAGENTA = "#e87ba4"
YELLOW = "#eda100"


def rgb(colour: str) -> tuple[int, int, int]:
    """``"#rrggbb"`` as three integers from 0 to 255."""
    value = colour.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def hex_colour(colour: Sequence[int]) -> str:
    """``#rrggbb`` of the first three values of an RGB or RGBA colour (``(234, 88, 12, 255)``: ``#ea580c``)."""
    return "#{:02x}{:02x}{:02x}".format(*colour[:3])


__all__ = [
    "AXIS",
    "BLUE",
    "GRID",
    "HAZARD",
    "INK",
    "INK2",
    "MAGENTA",
    "MUTED",
    "ORANGE",
    "RAMP",
    "RED",
    "SERIES",
    "SURFACE",
    "TERRAIN_DARK",
    "TERRAIN_LIGHT",
    "TERRAIN_SWATCH",
    "TYPE_COLOURS",
    "WASH",
    "YELLOW",
    "hex_colour",
    "rgb",
]
