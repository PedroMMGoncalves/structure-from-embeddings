"""The limits every map product carries (specification 5.7): L1-L5.

Structure products carry L1 and L4, hazard products L1 to L5. The lines go
to the sidecar (``limits``), to the GeoTIFF tags ``LIMITS_1`` ... in the
order of the product, to the command's messages and JSON summary, and to the
map sheet. L4 states the model's unseen-landscape test, or that there is
none: a model is never refused for lacking one.

An updated LiDAR map (``map update``) carries L1, the test line of its
update model (the unseen-pair test of ``maps.update``, or that there is
none) and the update line: the years it bridges, the pairs the model learnt
the change from and whether the interval is an extrapolation of theirs. A
hazard map made from it carries those lines too (``inherited``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

LIMIT_TEXTS = {
    "L1": "Predicted from satellite embeddings calibrated on airborne LiDAR; not validated in the field.",
    "L2": ("Structural fire hazard: the intrinsic potential of the vegetation structure under one fire scenario "
           "(Fernandes 2009); not the probability of fire."),
    "L3": "Not an official hazard map.",
    "L4": "Unseen-landscape test: {n} landscapes; height RMSE {height}; cover RMSE {cover}.",
    "L5": "Forest types from {layer} ({field}) through {table}; hazard rules derived from Portuguese forest types.",
}
UNTESTED = "This model has no unseen-landscape test: its error here is unknown."
LIMIT_TAG = "LIMITS_{}"
UPDATE_EVIDENCE = ("Unseen-pair test: {n} landscapes flown twice; height RMSE {height} (the old map unchanged: "
                   "{height_kept}); cover RMSE {cover} (unchanged: {cover_kept}).")
UPDATE_LIMIT = ("Updated from the LiDAR map of {survey} to {year} with the embeddings of both years, by a model "
                "trained on {pairs} landscapes flown twice{apart}{beyond}.")
UPDATE_KIND = "update"  # the ``kind`` of the test record of an update model


def _span(values: Mapping[str, Any] | None, digits: int, unit: str = "") -> str:
    """``min-max`` of a test metric with its unit, or ``unknown`` when the test lacks it."""
    if not values or values.get("min") is None or values.get("max") is None:
        return "unknown"
    return f"{float(values['min']):.{digits}f}-{float(values['max']):.{digits}f}{unit}"


def evidence_line(test: Mapping[str, Any] | None) -> str:
    """L4 from a model's test record, or the line of an untested model.

    ``test`` holds ``landscapes`` (a count or a list) and ``rmse`` with the
    ``min`` and ``max`` over landscapes of ``height`` and ``cover``.
    """
    if not test:
        return UNTESTED
    landscapes = test.get("landscapes")
    count = len(landscapes) if isinstance(landscapes, (list, tuple)) else landscapes
    rmse = test.get("rmse") or {}
    if test.get("kind") == UPDATE_KIND:  # the unseen-pair test of an update model, beside the old map unchanged
        kept = (test.get("persistence") or {}).get("rmse") or {}
        return UPDATE_EVIDENCE.format(n=count, height=_span(rmse.get("height"), 1, " m"),
                                      height_kept=_span(kept.get("height"), 1, " m"),
                                      cover=_span(rmse.get("cover"), 2), cover_kept=_span(kept.get("cover"), 2))
    return LIMIT_TEXTS["L4"].format(n=count, height=_span(rmse.get("height"), 1, " m"), cover=_span(rmse.get("cover"), 2))


def structure_limits(test: Mapping[str, Any] | None) -> list[str]:
    """L1 and L4: the limits of a structure map."""
    return [LIMIT_TEXTS["L1"], evidence_line(test)]


def _years(count: int) -> str:
    """``1 year`` or ``<n> years``: 3.6 said "1 years is outside that range" (Pro check)."""
    return f"{count} year" if count == 1 else f"{count} years"


def update_line(*, survey: int, year: int, pairs: int, intervals: Sequence[int], extrapolation: bool) -> str:
    """The limit of an updated LiDAR map: the years it bridges, the pairs it learnt from, and their intervals."""
    spans = sorted(set(intervals))
    if not spans:
        apart = " (their intervals are not recorded)"
    else:
        apart = f" ({_years(spans[0])} apart)" if len(spans) == 1 else f" ({spans[0]}-{spans[-1]} years apart)"
    beyond = f"; {_years(year - survey)} is outside that range: an extrapolation" if extrapolation else ""
    return UPDATE_LIMIT.format(survey=survey, year=year, pairs=pairs, apart=apart, beyond=beyond)


def update_limits(test: Mapping[str, Any] | None, *, survey: int, year: int, pairs: int, intervals: Sequence[int],
                  extrapolation: bool) -> list[str]:
    """L1, the update model's test line and the update line: the limits of an updated LiDAR map."""
    return [LIMIT_TEXTS["L1"], evidence_line(test),
            update_line(survey=survey, year=year, pairs=pairs, intervals=intervals, extrapolation=extrapolation)]


def hazard_limits(test: Mapping[str, Any] | None, *, layer: str, field: str, table: str) -> list[str]:
    """L1 to L5: the limits of a hazard map made with forest types from ``layer`` (``field``) through ``table``."""
    return [LIMIT_TEXTS["L1"], LIMIT_TEXTS["L2"], LIMIT_TEXTS["L3"], evidence_line(test),
            LIMIT_TEXTS["L5"].format(layer=layer, field=field, table=table)]


def inherited(own: Sequence[str], upstream: object) -> list[str]:
    """``own`` followed by the limits of the product it was made from that it lacks (an updated map's lines).

    ``upstream`` is the ``limits`` of that product's record; anything but a
    list of lines adds nothing.
    """
    lines = list(own)
    if isinstance(upstream, list):
        lines += [str(line) for line in upstream if isinstance(line, str) and line not in lines]
    return lines


def limit_tags(lines: Sequence[str]) -> dict[str, str]:
    """The GeoTIFF tags of the limit lines: ``LIMITS_1`` ... in their order."""
    return {LIMIT_TAG.format(index): text for index, text in enumerate(lines, 1)}


def write_limit_tags(path: str | Path, lines: Sequence[str]) -> None:
    """Add the limit tags to the dataset tags of a GeoTIFF already written."""
    import rasterio  # noqa: PLC0415

    with rasterio.open(path, "r+") as dataset:
        dataset.update_tags(**limit_tags(lines))


__all__ = [
    "LIMIT_TAG",
    "LIMIT_TEXTS",
    "UNTESTED",
    "UPDATE_EVIDENCE",
    "UPDATE_KIND",
    "UPDATE_LIMIT",
    "evidence_line",
    "hazard_limits",
    "inherited",
    "limit_tags",
    "structure_limits",
    "update_limits",
    "update_line",
    "write_limit_tags",
]
