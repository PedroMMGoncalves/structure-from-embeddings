"""The variants of the battery, read from a YAML file (``variants.yaml`` beside this module by default).

The file holds the registries of the panel and the reserve, the reference,
the variants (in the order of the worker and of the report), the
confirmation runs and the rows of the confirmation and interval tables. A
variant is kept as the mapping the file gives (it is written back into the
record of its fit); only its keys and their types are checked here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ...base.errors import ConfigError

DEFAULT_VARIANTS = Path(__file__).resolve().parent / "variants.yaml"
KINDS = ("trees", "mlp", "temporal", "fine", "derived", "reference")
BLOCKS = ("emb", "ctx", "traj", "trajpast", "ae", "te", "s2", "chm", "s2ctx", "type", "fire", "terrain")
FITS = ("cover", "height", "low", "four")
# bn_: b_ + Navarra (diagnostic); t_: the transfer regions; bt_: b_ + targeted; ct_: c_ + targeted (the retained base)
BASES = ("b_", "c_", "bn_", "t_", "bt_", "ct_")
WEIGHTS = ("balanced", "boundary", "none")
# the keys of a variant and the types of their values
KEYS: dict[str, tuple[type, ...]] = {
    "kind": (str,), "fits": (list,), "x": (list,), "base": (str,), "weight": (str,), "model": (dict,),
    "rows": (str,), "quantile": (float,), "log": (bool,), "seed": (int,), "half": (bool,), "pinball": (float,),
    "bce": (float, int), "epochs": (int,), "reserve": (int,), "holdout": (int,), "needs": (list,),
    "gb": (int, float), "transfer": (str,), "diagnostic": (bool,),
    # the temporal head: width, attention heads, layers and feed-forward width of the encoder; rows read per buffer
    "d": (int,), "heads": (int,), "layers": (int,), "ff": (int,), "buffer_rows": (int,), "chunk": (int,),
}
TEMPORAL_KEYS = ("d", "heads", "layers", "ff", "buffer_rows", "chunk")
TABLES = ("panel", "confirm")


@dataclass(frozen=True)
class IntervalRows:
    """The rows of one interval table: label to the runs averaged, the row the differences are paired with, and
    further pairs of rows (first minus second) with their own paired intervals."""

    against: str
    rows: dict[str, list[str]]
    pairs: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class CompareRows:
    """The rows of the comparison table (label to the runs whose predictions are averaged) and the pairs of rows
    whose paired landscape-block intervals are reported (first minus second)."""

    rows: dict[str, list[str]]
    pairs: list[tuple[str, str]]


@dataclass(frozen=True)
class Catalogue:
    """What a variants file holds."""

    path: Path
    panel_registry: Path
    reserve_registries: tuple[Path, ...]
    # reserve landscapes built after the fixed order was drawn: trained on in the full bases, never in the order
    reserve_late: tuple[str, ...]
    reference: dict[str, dict[str, Any]]
    variants: dict[str, dict[str, Any]]
    confirm: dict[str, dict[str, Any]]
    transfer: dict[str, dict[str, Any]]
    transfer_regions: dict[Path, str]  # registry of a transfer region -> its label
    confirm_table: dict[str, list[str]]
    intervals: dict[str, IntervalRows]
    compare: CompareRows

    def spec(self, name: str) -> dict[str, Any]:
        """The variant, confirmation run or reference called ``name``; ConfigError naming the known ones."""
        for group in (self.reference, self.variants, self.confirm, self.transfer):
            if name in group:
                return group[name]
        known = [*self.reference, *self.variants, *self.confirm, *self.transfer]
        raise ConfigError(f"unknown variant {name!r} in {self.path}; known: {', '.join(known)}")

    def reference_name(self) -> str:
        """The name of the reference (the first entry of ``reference``)."""
        return next(iter(self.reference))


def check_variant(name: str, spec: object) -> dict[str, Any]:
    """``spec`` as a variant mapping; ConfigError for an unknown key, a wrong type or a value outside its set."""
    if not isinstance(spec, Mapping):
        raise ConfigError(f"variant {name!r} is not a mapping")
    for key, value in spec.items():
        if key not in KEYS:
            raise ConfigError(f"variant {name!r}: unknown key {key!r}; known: {', '.join(KEYS)}")
        if isinstance(value, bool) and bool not in KEYS[key] or not isinstance(value, KEYS[key]):
            raise ConfigError(f"variant {name!r}: {key} must be {' or '.join(t.__name__ for t in KEYS[key])}")
    kind = spec.get("kind", "trees")
    sets = {"kind": (kind, KINDS), "base": (spec.get("base", "b_"), BASES),
            "weight": (spec.get("weight", "balanced"), WEIGHTS), "rows": (spec.get("rows", "closed"), ("closed",))}
    for key, (value, allowed) in sets.items():
        if value not in allowed:
            raise ConfigError(f"variant {name!r}: {key} {value!r} is not one of {', '.join(allowed)}")
    for key, allowed in (("fits", FITS), ("x", BLOCKS)):
        unknown = [v for v in spec.get(key, []) if v not in allowed]
        if unknown:
            raise ConfigError(f"variant {name!r}: {key} {unknown} not in {', '.join(allowed)}")
    if kind == "trees" and not spec.get("fits"):
        raise ConfigError(f"variant {name!r}: a tree variant needs fits")
    if kind == "reference" and "reserve" not in spec:
        raise ConfigError(f"variant {name!r}: the reference needs reserve (the number of reserve landscapes)")
    if "holdout" in spec and kind not in ("mlp", "temporal"):
        raise ConfigError(f"variant {name!r}: holdout is a run of the network or the temporal head (kind mlp or temporal)")
    if "transfer" in spec and kind != "mlp":
        raise ConfigError(f"variant {name!r}: transfer is a run of the network (kind mlp)")
    if kind != "temporal" and any(key in spec for key in TEMPORAL_KEYS):
        raise ConfigError(f"variant {name!r}: {', '.join(TEMPORAL_KEYS)} are settings of the temporal head")
    if "holdout" in spec and "transfer" in spec:
        raise ConfigError(f"variant {name!r}: a run is a confirmation (holdout) or a transfer, not both")
    if spec.get("transfer", "b_") not in BASES:
        raise ConfigError(f"variant {name!r}: transfer {spec['transfer']!r} is not one of {', '.join(BASES)}")
    return dict(spec)


def _mapping(raw: Mapping[str, Any], key: str, path: Path) -> dict[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: {key} must be a mapping")
    return dict(value)


def _runs(table: Mapping[str, Any], known: Mapping[str, Any], where: str) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for label, names in table.items():
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ConfigError(f"{where}: row {label!r} must be a list of run names")
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ConfigError(f"{where}: row {label!r} names unknown runs {unknown}")
        rows[str(label)] = list(names)
    return rows


class UniqueKeyLoader(yaml.SafeLoader):
    """The safe YAML loader, refusing a key given twice in one mapping (the later one would replace the first)."""


def _unique_mapping(loader: UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    seen: set[Any] = set()
    for key_node, _value in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ConfigError(f"the key {key!r} is given twice (line {key_node.start_mark.line + 1})")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_catalogue(path: Path | None = None) -> Catalogue:
    """Read and check a variants file (default ``DEFAULT_VARIANTS``)."""
    path = Path(path) if path is not None else DEFAULT_VARIANTS
    if not path.is_file():
        raise ConfigError(f"the variants file {path} does not exist")
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader) or {}  # noqa: S506 - a safe loader
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path} must hold a mapping")
    groups = {key: {name: check_variant(name, spec) for name, spec in _mapping(raw, key, path).items()}
              for key in ("reference", "variants", "confirm", "transfer")}
    if len(groups["reference"]) != 1 or next(iter(groups["reference"].values())).get("kind") != "reference":
        raise ConfigError(f"{path}: reference must hold one entry of kind reference")
    seen: set[str] = set()
    for group in groups.values():
        clash = seen & set(group)
        if clash:
            raise ConfigError(f"{path}: names used twice: {sorted(clash)}")
        seen |= set(group)
    registries = _mapping(raw, "registries", path)
    reserve = registries.get("reserve", [])
    if not isinstance(registries.get("panel"), str) or not isinstance(reserve, list) or not reserve:
        raise ConfigError(f"{path}: registries needs panel (a file) and reserve (a list of files)")
    if any("transfer" in spec for key in ("reference", "variants", "confirm") for spec in groups[key].values()) or             not all("transfer" in spec for spec in groups["transfer"].values()):
        raise ConfigError(f"{path}: the runs with transfer, and only they, go under transfer")
    regions = _mapping(raw, "transfer_regions", path)
    if groups["transfer"] and not regions:
        raise ConfigError(f"{path}: transfer runs need transfer_regions (registry: label)")
    every = {**groups["reference"], **groups["variants"], **groups["confirm"]}
    intervals: dict[str, IntervalRows] = {}
    for table, spec in _mapping(raw, "intervals", path).items():
        if table not in TABLES or not isinstance(spec, Mapping):
            raise ConfigError(f"{path}: intervals.{table} is not one of {', '.join(TABLES)} with against and rows")
        rows = _runs(_mapping(spec, "rows", path), every, f"{path}: intervals.{table}")
        if spec.get("against") not in rows:
            raise ConfigError(f"{path}: intervals.{table}.against must be one of its rows")
        intervals[table] = IntervalRows(against=str(spec["against"]), rows=rows,
                                        pairs=_pairs(spec, rows, f"{path}: intervals.{table}"))
    compare = _mapping(raw, "compare", path)
    compare_rows = _runs(_mapping(compare, "rows", path), groups["variants"], f"{path}: compare")
    pairs = _pairs(compare, compare_rows, f"{path}: compare")
    late = raw.get("reserve_late", [])
    if not isinstance(late, list) or not all(isinstance(n, str) for n in late) or len(set(late)) != len(late):
        raise ConfigError(f"{path}: reserve_late must be a list of distinct landscape names")
    return Catalogue(
        path=path,
        panel_registry=Path(registries["panel"]),
        reserve_registries=tuple(Path(r) for r in reserve),
        reserve_late=tuple(late),
        reference=groups["reference"],
        variants=groups["variants"],
        confirm=groups["confirm"],
        transfer=groups["transfer"],
        transfer_regions={Path(k): str(v) for k, v in regions.items()},
        confirm_table=_runs(_mapping(raw, "confirm_table", path), groups["confirm"], f"{path}: confirm_table"),
        intervals=intervals,
        compare=CompareRows(rows=compare_rows, pairs=pairs),
    )


def _pairs(section: Mapping[str, Any], rows: Mapping[str, Any], where: str) -> list[tuple[str, str]]:
    """The ``pairs`` of a section: a list of [row, row] pairs of its rows (first minus second)."""
    pairs = section.get("pairs", [])
    if not isinstance(pairs, list) or not all(isinstance(p, list) and len(p) == 2 and all(r in rows for r in p)
                                             for p in pairs):
        raise ConfigError(f"{where}.pairs must be a list of [row, row] pairs of its rows")
    return [(str(a), str(b)) for a, b in pairs]


def hat_name(name: str, spec: Mapping[str, Any]) -> str:
    """The file a run writes its predictions to: ``hat_<name>.parquet``, ``confirm_<name>.parquet`` for a
    confirmation, ``transfer_<name>.parquet`` for a transfer, ``reserve_hat_<reserve>.parquet`` for the reference."""
    if spec.get("kind") == "reference":
        return f"reserve_hat_{spec['reserve']}.parquet"
    if spec.get("holdout"):
        return f"confirm_{name}.parquet"
    if spec.get("transfer"):
        return f"transfer_{name}.parquet"
    return f"hat_{name}.parquet"


__all__ = [
    "BASES",
    "BLOCKS",
    "DEFAULT_VARIANTS",
    "FITS",
    "KEYS",
    "KINDS",
    "WEIGHTS",
    "TEMPORAL_KEYS",
    "Catalogue",
    "CompareRows",
    "IntervalRows",
    "check_variant",
    "hat_name",
    "load_catalogue",
]
