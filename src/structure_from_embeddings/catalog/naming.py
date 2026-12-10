"""Where a tile lies, from its file name: the ``tile.naming`` of a provider entry (SPEC_v1 5.1.1).

A tile list (an index of kind ``file``) gives one URL per tile and no
footprint. The entry says how a file name gives the tile's corner:

.. code-block:: yaml

    tile:
      size_m: [1000, 1000]
      naming: {pattern: "TILE_{x}_{y}.laz", unit_m: 1000, corner: lower-left}

- ``pattern``: the whole file name as a glob pattern, ignoring case (``*``
  any text, ``?`` one character, ``[..]`` one character of a set, ``[!..]``
  one not in it), in which ``{x}`` and ``{y}`` stand for the digits of the
  corner's easting and northing (``{x:3}``: exactly three digits) and
  ``{year}`` for the four digits of the flight year (optional);
- ``unit_m``: the metres of one unit of ``{x}`` and ``{y}`` (1000 for
  kilometres, 100 for hectometres, 1 for metres);
- ``corner``: ``lower-left`` or ``upper-left``, the corner the numbers give;
- ``offset_m``: ``[east, north]`` in metres added to that corner, for a
  portal that leaves out a constant part of its coordinates (``[0, 0]`` when
  left out).

The pattern matches a file name as its list gives it, with or without the
extension. The tile is ``size_m`` wide and high from that corner, in the
entry's ``crs``. Where the entry says that the index gives the year
(``year_from: index``), a tile's year is its ``{year}``, read on the name as
listed; without one, the first four-digit year (19xx or 20xx) between
separators in its file name (with the extension), then in its folder.
Nothing here knows a portal: each entry carries its own naming.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

NAMING_KEYS = ("pattern", "unit_m", "corner", "offset_m")
CORNERS = ("lower-left", "upper-left")
PLACEHOLDER = re.compile(r"\{(x|y|year)(?::(\d+))?\}")
# a year between separators, e.g. "_2024_" in a file name or "_2017_" in a folder name
SEPARATED_YEAR = re.compile(r"[-_]((?:19|20)\d{2})(?=[-_.])")


def _translate(pattern: str) -> re.Pattern[str]:
    """The regular expression of a naming pattern (module docstring); ValueError naming what is wrong."""
    parts: list[str] = []
    seen: set[str] = set()
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "{":
            found = PLACEHOLDER.match(pattern, index)
            if found is None:
                raise ValueError(f"{pattern!r} has an unknown placeholder at {pattern[index:]!r}: the placeholders "
                                 "are {x}, {y} and {year}")
            name, width = found.group(1), found.group(2)
            if name in seen:
                raise ValueError(f"{pattern!r} names {{{name}}} twice")
            if width is not None and (name == "year" or int(width) < 1):
                raise ValueError(f"{pattern!r}: {found.group(0)} takes no such width"
                                 + (" ({year} is four digits)" if name == "year" else ""))
            seen.add(name)
            digits = r"\d{4}" if name == "year" else rf"\d{{{int(width)}}}" if width else r"\d+"
            parts.append(f"(?P<{name}>{digits})")
            index = found.end()
        elif char == "}":
            raise ValueError(f"{pattern!r} has a '}}' without its '{{'")
        elif char == "*":
            parts.append(".*?")  # the first place the rest matches, as a search from the left finds it
            index += 1
        elif char == "?":
            parts.append(".")
            index += 1
        elif char == "[":
            end = pattern.find("]", index + 1)
            body = pattern[index + 1:end] if end > index + 1 else ""
            if not body or body == "!":
                raise ValueError(f"{pattern!r} has a '[' without a set and its ']'")
            negate, body = body.startswith("!"), body[1:] if body.startswith("!") else body
            parts.append("[" + ("^" if negate else "") + body.replace("\\", "\\\\").replace("^", "\\^") + "]")
            index = end + 1
        else:
            parts.append(re.escape(char))
            index += 1
    missing = [name for name in ("x", "y") if name not in seen]
    if missing:
        raise ValueError(f"{pattern!r} lacks {', '.join('{' + name + '}' for name in missing)}: the corner's "
                         "easting and northing")
    return re.compile("".join(parts), re.IGNORECASE)


@dataclass(frozen=True)
class TileNaming:
    """How the file name of a tile gives its corner (module docstring)."""

    pattern: str
    unit_m: float
    corner: str
    offset_m: tuple[float, float] = (0.0, 0.0)

    @cached_property
    def regex(self) -> re.Pattern[str]:
        return _translate(self.pattern)

    def bounds(self, name: str, width: float, height: float) -> tuple[float, float, float, float] | None:
        """Left, bottom, right and top of the tile named ``name`` (a file name or a URL), or None when it does not match."""
        found = self.regex.fullmatch(name.rsplit("/", 1)[-1])
        if found is None:
            return None
        x = float(found.group("x")) * self.unit_m + self.offset_m[0]
        y = float(found.group("y")) * self.unit_m + self.offset_m[1]
        if self.corner == "lower-left":
            return x, y, x + width, y + height
        return x, y - height, x + width, y

    def year(self, url: str, *, listed: str | None = None) -> int | None:
        """The flight year a tile's URL gives: its ``{year}``, else a year between separators in its name, then folder.

        ``listed`` is the line of a tile list that ``url`` adds the format's
        extension to: the pattern matches the name as listed (`bounds`), so
        the ``{year}`` is read there; the other rule reads ``url``.
        """
        folder, _, name = url.rpartition("/")
        found = self.regex.fullmatch(name if listed is None else listed.rsplit("/", 1)[-1])
        if found is not None and "year" in self.regex.groupindex:
            return int(found.group("year"))
        separated = SEPARATED_YEAR.search(name) or SEPARATED_YEAR.search(folder)
        return int(separated.group(1)) if separated else None


def _number(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number, not {value!r}")
    return float(value)


def naming_from(value: Any) -> TileNaming:
    """The TileNaming of an entry's ``tile.naming`` mapping; ValueError naming the key that is wrong."""
    if not isinstance(value, Mapping):
        raise ValueError(f"must be a mapping of {', '.join(NAMING_KEYS)}, not {value!r}")
    raw = {str(key): item for key, item in value.items()}
    unknown = sorted(set(raw) - set(NAMING_KEYS))
    if unknown:
        raise ValueError(f"has unknown keys {', '.join(unknown)}; allowed: {', '.join(NAMING_KEYS)}")
    missing = [key for key in NAMING_KEYS[:3] if key not in raw]
    if missing:
        raise ValueError(f"lacks {', '.join(missing)}")
    pattern = raw["pattern"]
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError(f"pattern must be the file name of a tile with {{x}} and {{y}}, not {pattern!r}")
    unit = _number(raw["unit_m"], "unit_m")
    if unit <= 0:
        raise ValueError(f"unit_m must be the metres of one unit of {{x}} and {{y}}, not {raw['unit_m']!r}")
    if raw["corner"] not in CORNERS:
        raise ValueError(f"corner must be one of {', '.join(CORNERS)}, not {raw['corner']!r}")
    offset = raw.get("offset_m", [0, 0])
    if not isinstance(offset, (list, tuple)) or len(offset) != 2:
        raise ValueError(f"offset_m must be [east, north] in metres, not {offset!r}")
    naming = TileNaming(pattern, unit, str(raw["corner"]),
                        (_number(offset[0], "offset_m"), _number(offset[1], "offset_m")))
    _ = naming.regex  # a pattern that cannot be read is refused here, with the entry
    return naming


__all__ = ["CORNERS", "NAMING_KEYS", "TileNaming", "naming_from"]
