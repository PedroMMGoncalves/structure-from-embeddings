"""The mapping table of a forest layer's values to hazard types, as the dialogs read it before the map step does.

A table is read from its header and its comments only, as
``data/forest.read_table`` reads it, so that a table the package would refuse
is refused in the dialog (`table_messages`).
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Iterator

from .registry import ToolError

TABLE_COLUMNS = ("value", "hazard_type")  # the columns a mapping table needs (data/forest.read_table)
TABLE_TYPES = "hazard_types"  # the declaration that lists the allowed types in a table 3.2 wrote


def _table_header(path: str) -> tuple[list[str], Iterator[list[str]]]:
    """A mapping table as ``data/forest.read_table`` reads it: the ``#`` comments above its header, without the
    ``#``, and its rows from the header on (none when it holds only comments).

    The header is the first line that is neither empty nor a ``#`` comment; a
    semicolon separates the columns when the header holds more of them than
    commas. The text is UTF-8, with or without a byte-order mark; ToolError
    for any other encoding, OSError for a file that cannot be read.
    """
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        line = raw[: error.start].count(b"\n") + 1
        raise ToolError(f"The mapping table is not UTF-8 text (line {line}): save it as 'CSV UTF-8 (comma "
                        "delimited)' in a spreadsheet, or with the encoding UTF-8 in a text editor.") from error
    lines = text.splitlines()
    first = 0
    while first < len(lines) and (lines[first].lstrip().startswith("#") or not lines[first].strip()):
        first += 1
    comments = [line.lstrip().lstrip("#").strip() for line in lines[:first] if line.strip()]
    if first == len(lines):
        return comments, iter(())
    header = lines[first]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return comments, csv.reader(io.StringIO("\n".join(lines[first:])), delimiter=delimiter)


def table_columns(path: str) -> list[str]:
    """The column names of a mapping table in lower case, as ``data/forest.read_table`` finds them (`_table_header`:
    ToolError for a table that is not UTF-8, OSError for one that cannot be read)."""
    _comments, rows = _table_header(path)
    return [name.strip().lower() for name in next(rows, [])]


def table_messages(name: str, path: str) -> list[tuple[str, str, str]]:
    """A mapping table is a UTF-8 ``.csv`` with the columns ``value`` and ``hazard_type``."""
    if not path.lower().endswith(".csv"):
        return [(name, "error", "The mapping table must be a .csv file with columns value and hazard_type.")]
    if not os.path.isfile(path):
        return []  # Pro reports a missing input file itself
    try:
        columns = table_columns(path)
    except ToolError as error:
        return [(name, "error", str(error))]
    except OSError as error:
        return [(name, "warning", f"The mapping table could not be read here ({error}); the map step will try.")]
    if any(column not in columns for column in TABLE_COLUMNS):
        return [(name, "error", f"The mapping table needs the columns {' and '.join(TABLE_COLUMNS)} "
                 f"(it has: {', '.join(columns) or 'none'}).")]
    checked = table_types(path)
    if checked is not None and checked[0]:
        unknown, allowed = checked
        return [(name, "error", f"The mapping table has unknown hazard types: {', '.join(unknown)}; allowed: "
                                f"{', '.join(allowed)}.")]
    return []


def table_types(path: str) -> tuple[list[str], list[str]] | None:
    """The unknown hazard types of a table that lists its allowed ones (``# hazard_types: ...``, as 3.2 writes).

    ``(unknown, allowed)``; None for a table without the list, whose types
    the map step checks. Types are compared in lower case, as the package
    does. Call it on a table ``table_columns`` has read.
    """
    comments, rows = _table_header(path)
    allowed: list[str] | None = None
    for comment in comments:
        key, colon, text = comment.partition(":")
        if colon and key.strip().lower() == TABLE_TYPES:
            allowed = [part.strip().lower() for part in text.split(",") if part.strip()]
    if allowed is None:
        return None
    names = [cell.strip().lower() for cell in next(rows, [])]
    if "hazard_type" not in names:
        return None
    column = names.index("hazard_type")
    found = {row[column].strip().lower() for row in rows if len(row) > column and row[column].strip()}
    return sorted(found - set(allowed)), sorted(kind for kind in allowed if kind != "none") + ["none"]
