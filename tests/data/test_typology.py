"""Typology files (T18): own, project and file typologies keep their ids and give the same codes from the file."""

from __future__ import annotations

import json

import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data import typology as typ
from structure_from_embeddings.data.targets import _profile, fit_typology


def test_the_profile_is_the_one_fit_typology_clusters(data) -> None:
    assert np.array_equal(typ.profile(data), _profile(data))
    with pytest.raises(DataError, match="lack the columns a typology needs: cover"):
        typ.profile(data.drop(columns="cover"))


def test_an_own_typology_records_the_fit_and_assigns_its_codes_from_the_file(data, tmp_path) -> None:
    record = typ.fit_own(data, ["north", "centre", "south"], n_types=4)
    assert record["id"] == f"own-{record['sha256'][:8]}" and record["schema"] == typ.SCHEMA
    assert record["method"] == "data/targets.fit_typology" and record["seed"] == 0
    assert record["source"] == {"kind": "own", "landscapes": ["north", "centre", "south"], "cells": len(data),
                                "package_version": record["source"]["package_version"]}
    fitted = fit_typology(data, 4, 0)
    assert np.array_equal(typ.assign_types(record, data), fitted.assign(data))
    assert [c["code"] for c in record["classes"]] == [0, 1, 2, 3]
    heights = [c["height"] for c in record["classes"]]
    assert heights == sorted(heights)  # numbered by increasing mean height
    assert record["classes"][0]["name"].startswith("1: ") and record["classes"][0]["colour"].startswith("#")
    path = typ.write_typology(record, tmp_path / "typology.json")
    again = typ.read_typology(path)
    assert again == record and typ.read_typology(tmp_path)["id"] == record["id"]  # a folder holds its typology
    assert typ.resolve_typology(str(path), data, ["other"])["id"] == record["id"]  # file: the id is kept
    assert typ.class_names(again) == {c["code"]: c["name"] for c in record["classes"]}


def test_a_changed_or_foreign_file_is_refused(data, tmp_path) -> None:
    record = typ.fit_own(data, ["north"], n_types=3)
    changed = json.loads(json.dumps(record))
    changed["parameters"]["centres"][0][0] += 0.001
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(DataError, match="changed after it was written"):
        typ.read_typology(path)
    path.write_text(json.dumps({"schema": 2}), encoding="utf-8")
    with pytest.raises(DataError, match="not a typology file of schema 1"):
        typ.read_typology(path)
    with pytest.raises(ConfigError, match="typology file not found"):
        typ.read_typology(tmp_path / "absent.json")
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="not a readable typology file"):
        typ.read_typology(path)


def test_the_project_typology_is_shipped_and_keeps_its_id(data) -> None:
    record = typ.project_typology()
    assert record["id"] == "project-2e1c13ba" and record["source"]["kind"] == "project"
    assert len(record["source"]["landscapes"]) == 25 and len(record["classes"]) == 6
    assert typ.resolve_typology("project", data, ["north"]) == record
    codes = typ.assign_types(record, data)
    assert set(np.unique(codes)) <= set(range(6))


def test_two_typologies_never_share_an_id(data) -> None:
    north = data[data["landscape"] == "north"]
    south = data[data["landscape"] == "south"]
    a, b = typ.fit_own(north, ["north"], n_types=3), typ.fit_own(south, ["south"], n_types=3)
    assert a["id"] != b["id"]
    assert typ.fit_own(north, ["north"], n_types=3)["id"] == a["id"]  # the same fit, the same id
    # two models on one typology: tests/cli/test_model_commands.py, which trains them
