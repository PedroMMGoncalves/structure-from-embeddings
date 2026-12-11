"""The families of this version and the default choice.

``FAMILIES`` maps each id to its declaration (``base.Family``). ``auto`` is
not a family: ``choose_default`` resolves it, to ``mlp`` when a GPU is
present and torch is installed, else to ``hgb``; it never picks a family
whose packages are missing.
"""

from __future__ import annotations

from typing import Any

from .base import Family, FamilyError
from .boosting import LGBM_FAMILY, XGB_FAMILY
from .net import NET_FAMILY
from .sklearn_models import SKLEARN_FAMILIES
from .tabm_net import TABM_FAMILY
from .temporal_net import TEMPORAL_FAMILY
from .torch_mlp import MLP_FAMILY

AUTO = "auto"
GPU_DEFAULT = "mlp"
CPU_DEFAULT = "hgb"
FAMILIES: dict[str, Family] = {family.id: family for family in (*SKLEARN_FAMILIES, XGB_FAMILY, LGBM_FAMILY, MLP_FAMILY,
                                                                 NET_FAMILY, TABM_FAMILY, TEMPORAL_FAMILY)}
# the order families are listed in: SPEC_v1 5.6, the temporal network of the study, then the entries that keep the
# kinds of earlier versions
ORDER = ("ridge", "rf", "hgb", "xgb", "lgbm", "knn", "mlp", "net", "tabm", "temporal", "trees", "mlp-sk")


def family(name: str) -> Family:
    """The declaration of ``name``; FamilyError naming the families otherwise."""
    if name not in FAMILIES:
        raise FamilyError(f"Unknown model family '{name}'; choose {AUTO} or one of: {', '.join(ORDER)}")
    return FAMILIES[name]


def choose_default(gpu: bool) -> str:
    """The family ``auto`` stands for: ``mlp`` with a GPU when it is available, else ``hgb``."""
    if gpu and FAMILIES[GPU_DEFAULT].available()[0]:
        return GPU_DEFAULT
    return CPU_DEFAULT


def resolve(name: str, gpu: bool) -> tuple[Family, str]:
    """The family a name stands for and how it was chosen (``auto`` resolved by ``choose_default``)."""
    if name.strip().lower() == AUTO:
        chosen = choose_default(gpu)
        why = "a GPU is present" if chosen == GPU_DEFAULT else ("no GPU" if not gpu else "torch is not installed")
        return FAMILIES[chosen], f"auto, {why}"
    return family(name.strip()), "given"


def describe_all(gpu: bool) -> list[dict[str, Any]]:
    """Every family in listing order, with its availability and whether ``auto`` picks it."""
    default = choose_default(gpu)
    return [{**FAMILIES[name].describe(), "auto": name == default} for name in ORDER]


__all__ = ["AUTO", "CPU_DEFAULT", "FAMILIES", "GPU_DEFAULT", "ORDER", "choose_default", "describe_all", "family",
           "resolve"]
