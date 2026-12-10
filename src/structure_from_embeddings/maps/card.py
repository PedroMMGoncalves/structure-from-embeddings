"""The card of a model folder: ``card.json`` and ``card.md``, written from ``model.json`` and ``test.json``.

No number on a card is typed by hand: every value comes from the two
records, so a card is written again whenever the test changes. ``summary``
gives the lines the training and test commands print.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..base.files import write_json_atomic, write_text_atomic
from .limits import structure_limits
from .test import evidence_block, range_lines

CARD_SCHEMA = 1


def _settings_text(settings: Mapping[str, Any]) -> str:
    changed = [f"{name}={entry['value']}" for name, entry in settings.items() if not entry.get("default")]
    return "defaults" if not changed else "; ".join(changed) + " (others at their defaults)"


def card_record(model: Mapping[str, Any], test: Mapping[str, Any] | None) -> dict[str, Any]:
    """The card as data: what the model is, what it was trained on, how it was tested, and its limits."""
    family = model["family"]
    return {
        "schema": CARD_SCHEMA,
        "model": {"family": family["id"], "label": family.get("label"), "chosen": family.get("chosen"),
                  "settings": model["settings"], "device": model["device"], "seed": model["seed"],
                  "created": model["created"], "model_sha256": model.get("sha256")},
        "training": {"landscapes": [{key: ls.get(key) for key in ("name", "year", "cells")}
                                    for ls in model["landscapes"]],
                     "cells": model.get("training_cells"), "cap_per_landscape": model.get("max_train_cells")},
        "typology": {"id": model["typology"]["id"], "source": model["typology"].get("source"),
                     "classes": model["typology"].get("classes", [])},
        "inputs": model["inputs"].get("sources", {}),
        "test": evidence_block(test),
        "tested": test is not None,
        "untested_reason": model.get("untested_reason") if test is None else None,
        "limits": structure_limits(test),
        "versions": model["versions"],
    }


def summary(card: Mapping[str, Any]) -> list[str]:
    """At most six lines: the family and how it was chosen, the training, the typology and the test."""
    model, training = card["model"], card["training"]
    cap = training.get("cap_per_landscape")
    lines = [
        f"family {model['family']} ({model.get('chosen') or 'given'}); settings: {_settings_text(model['settings'])}",
        f"{len(training['landscapes'])} landscapes, {training['cells']} training cells "
        f"({'at most ' + str(cap) if cap else 'all'} per landscape)",
        f"typology {card['typology']['id']}",
    ]
    tested = card.get("test")
    lines += range_lines(tested)[:3] if tested else [card.get("untested_reason") or range_lines(None)[0]]
    return lines[:6]


def card_markdown(card: Mapping[str, Any]) -> str:
    """The card as Markdown."""
    model, training, typology = card["model"], card["training"], card["typology"]
    out = [f"# Model card: {model['family']}", "",
           f"- **Family:** {model['family']} ({model.get('label')}); chosen: {model.get('chosen') or 'given'}",
           f"- **Created:** {model['created']}; device {model['device']}; seed {model['seed']}",
           f"- **Model record sha256:** `{model.get('model_sha256')}`", "", "## Settings", "",
           "| setting | value | default |", "| --- | --- | --- |"]
    out += [f"| {name} | {entry['value']} | {'yes' if entry.get('default') else 'no'} |"
            for name, entry in model["settings"].items()]
    cap = training.get("cap_per_landscape")
    out += ["", "## Training", "",
            f"{training['cells']} cells from {len(training['landscapes'])} landscapes "
            f"({'at most ' + str(cap) if cap else 'all cells'} per landscape).", "",
            "| landscape | LiDAR year | cells |", "| --- | --- | --- |"]
    out += [f"| {ls['name']} | {ls.get('year')} | {ls.get('cells')} |" for ls in training["landscapes"]]
    out += ["", "## Inputs", ""]
    out += [f"- {source}: {facts.get('columns')} columns, version {facts.get('version') or 'not recorded'}"
            for source, facts in card["inputs"].items()]
    out += ["", f"## Typology {typology['id']}", "", "| code | name |", "| --- | --- |"]
    out += [f"| {c['code']} | {c['name']} |" for c in typology.get("classes", [])]
    out += ["", "## Unseen-landscape test", ""]
    if card.get("test"):
        test = card["test"]
        out += [f"{test['design']}; {test['folds']}.", ""]
        out += [f"- {line}" for line in range_lines(test)]
        out += [f"- warning: {text}" for text in test.get("warnings") or []]
    else:
        out += [card.get("untested_reason") or range_lines(None)[0]]
    out += ["", "## Limits", ""]
    out += [f"- {line}" for line in card["limits"]]
    out += ["", "## Versions", ""]
    out += [f"- {name}: {value}" for name, value in card["versions"].items()]
    return "\n".join(out) + "\n"


def write_card(folder: str | Path, model: Mapping[str, Any], test: Mapping[str, Any] | None) -> list[Path]:
    """Write ``card.json`` and ``card.md`` into a model folder; return their paths."""
    folder = Path(folder)
    card = card_record(model, test)
    return [write_json_atomic(folder / "card.json", card), write_text_atomic(folder / "card.md", card_markdown(card))]


__all__ = ["CARD_SCHEMA", "card_markdown", "card_record", "summary", "write_card"]
