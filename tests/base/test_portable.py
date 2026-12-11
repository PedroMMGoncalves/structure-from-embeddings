"""Portable records: no absolute path of the computer that wrote them."""

from __future__ import annotations

from pathlib import Path

import structure_from_embeddings
from structure_from_embeddings.base.portable import (
    is_absolute_path,
    portable,
    portable_path,
    shipped_path,
)

PACKAGE_DIR = Path(structure_from_embeddings.__file__).resolve().parent


def test_absolute_paths_of_windows_and_posix_are_told_from_other_text() -> None:
    for text in ("C:\\Users\\someone\\x.gpkg", "D:/data/burned", "\\\\server\\share\\a.tif", "/home/someone/a.csv"):
        assert is_absolute_path(text)
    for text in ("copernicus", "cos.gpkg", "data/burned", "/vsicurl/https://example.org/a.tif", "ctx", ""):
        assert not is_absolute_path(text)


def test_a_file_outside_the_package_keeps_its_name_only() -> None:
    assert portable_path("C:\\Users\\someone\\OneDrive - Org\\data\\cos2025v1.gpkg") == "cos2025v1.gpkg"
    assert portable_path("H:/raw/icnf_burned") == "icnf_burned"
    assert portable_path("/home/someone/dem.tif") == "dem.tif"
    assert portable_path("copernicus") == "copernicus"
    assert portable_path("relative/name.csv") == "relative/name.csv"
    assert portable_path("--forest=H:\\trial\\data\\cos_lousa.gpkg") == "--forest=cos_lousa.gpkg"
    assert portable_path("--run-dir=/home/someone/run") == "--run-dir=run"
    assert portable_path("--threads=1") == "--threads=1"


def test_a_file_of_the_package_keeps_its_place_in_the_package_and_is_found_again() -> None:
    table = next((PACKAGE_DIR / "data" / "mappings").glob("*.csv"))
    named = portable_path(str(table))
    assert named == f"structure_from_embeddings/data/mappings/{table.name}"
    assert shipped_path(named) == table
    assert shipped_path("structure_from_embeddings/data/mappings/no-such-table.csv") is None
    assert shipped_path("cos.gpkg") is None
    assert shipped_path(None) is None


def test_portable_reaches_every_depth_and_leaves_other_values() -> None:
    record = {"command": ["C:\\code\\cli\\__main__.py", "map", "train", "--forest", "D:/data/cos.gpkg"],
              "forest": {"path": Path("D:/data/cos.gpkg"), "layer": "cos", "table_sha256": "ab"},
              "cells": 12, "share": 0.5, "ok": True, "none": None, "dem": {"source": "copernicus"}}
    assert portable(record) == {
        "command": ["__main__.py", "map", "train", "--forest", "cos.gpkg"],
        "forest": {"path": "cos.gpkg", "layer": "cos", "table_sha256": "ab"},
        "cells": 12, "share": 0.5, "ok": True, "none": None, "dem": {"source": "copernicus"}}
