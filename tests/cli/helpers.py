"""Helpers of the CLI tests."""

import re

# rich draws usage errors in a box (U+2500 to U+257F) wrapped at the terminal width
BOX_DRAWING = re.compile("[─-╿]")
# and colours them where it takes the output for a terminal (typer forces one on GitHub Actions)
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def plain(output: str) -> str:
    """``output`` without colour codes and box-drawing characters, its whitespace collapsed to single spaces."""
    return " ".join(BOX_DRAWING.sub(" ", ANSI_ESCAPE.sub("", output)).split())
