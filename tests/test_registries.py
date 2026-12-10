"""Invariants of the committed landscape registries (``configs/landscapes*.yaml``).

The registries behind the documented results keep their names, boxes, years,
flags and order: ``tests/registries.lock`` holds a hash of the ordered content
of every file, written by ``scripts/refresh_registry_lock.py``. Comments are
free to change.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.data.landscapes import Landscape, load_registry

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
LOCK = Path(__file__).resolve().parent / "registries.lock"

# file: (entries, test-only entries, pool entries, seed named in the header of a pool registry)
EXPECTED = {
    "landscapes.yaml": (25, 0, 0, None),
    "landscapes_canarias.yaml": (8, 8, 0, None),
    "landscapes_navarra_2017.yaml": (50, 50, 0, None),
    "landscapes_pool.yaml": (200, 0, 200, 2027),
    "landscapes_pool_catalunya.yaml": (50, 0, 50, 2027),
    "landscapes_pool_catalunya2.yaml": (80, 0, 80, 2028),
    "landscapes_pool_catalunya3.yaml": (36, 0, 36, 2029),
    "landscapes_pool_catalunya4.yaml": (22, 0, 22, 2030),
    "landscapes_pool_cyl.yaml": (100, 0, 100, 2027),
    "landscapes_pool_cyl2.yaml": (47, 0, 47, 2028),
    "landscapes_pool_cyl3.yaml": (33, 0, 33, 2029),
    "landscapes_pool_euskadi.yaml": (40, 0, 40, 2027),
    "landscapes_pool_euskadi2.yaml": (4, 0, 4, 2028),
    "landscapes_pool_gomera.yaml": (5, 0, 5, 2027),
    "landscapes_pool_navarra.yaml": (50, 0, 50, 2027),
    "landscapes_pool_navarra2.yaml": (10, 0, 10, 2028),
    "landscapes_pool_palma.yaml": (23, 0, 23, 2027),
    "landscapes_pool_pt2.yaml": (300, 0, 300, 2028),
    "landscapes_pool_targeted.yaml": (182, 0, 182, None),  # #104: chosen by a rule, not drawn at random
    "landscapes_pt_points.yaml": (25, 25, 0, None),
    "landscapes_spain.yaml": (4, 4, 0, None),
}
# the only pairs of files whose boxes may overlap, with the number of overlapping boxes
OVERLAPS = {
    ("landscapes.yaml", "landscapes_pt_points.yaml"): 25,
    ("landscapes_navarra_2017.yaml", "landscapes_pool_navarra.yaml"): 50,
}
SEED = re.compile(r"\bseed (\d{4})\b")


def registry_files() -> list[Path]:
    return sorted(CONFIGS.glob("landscapes*.yaml"))


def _entry(landscape: Landscape) -> list[object]:
    return [landscape.name, landscape.label, landscape.year, list(landscape.bbox), landscape.crs, landscape.source,
            landscape.laz_dir, landscape.laz_index, landscape.min_returns, landscape.test_only, landscape.pool,
            landscape.tile_km]


def registry_digest(path: Path) -> str:
    """SHA-256 of the ordered entries of a registry as read, with the defaults filled in; comments do not count."""
    entries = [_entry(landscape) for landscape in load_registry(path).values()]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode("utf-8")).hexdigest()


def lock_text() -> str:
    """The content of ``tests/registries.lock`` for the registries as they are now."""
    lines = ["# sha256 of the ordered content of each registry; written by scripts/refresh_registry_lock.py"]
    lines += [f"{registry_digest(path)}  {path.name}" for path in registry_files()]
    return "\n".join(lines) + "\n"


@cache
def _boxes(path: Path) -> np.ndarray:
    return np.array([landscape.bbox for landscape in load_registry(path).values()])


def _overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairs of boxes whose interiors intersect (boxes that only touch do not overlap)."""
    return ((a[:, None, 0] < b[None, :, 2]) & (b[None, :, 0] < a[:, None, 2])
            & (a[:, None, 1] < b[None, :, 3]) & (b[None, :, 1] < a[:, None, 3]))


def test_every_registry_loads_with_the_pinned_entries_and_flags() -> None:
    assert [path.name for path in registry_files()] == sorted(EXPECTED)
    for path in registry_files():
        registry = load_registry(path)
        counts = (len(registry), sum(ls.test_only for ls in registry.values()), sum(ls.pool for ls in registry.values()))
        assert counts == EXPECTED[path.name][:3], path.name


def test_names_are_unique_across_all_registries() -> None:
    merged = load_registry(registry_files())  # raises on a name defined in two files
    assert len(merged) == sum(entries for entries, *_ in EXPECTED.values()) == 1294


def test_every_pool_registry_names_its_seed_in_the_header() -> None:
    for path in registry_files():
        seed = EXPECTED[path.name][3]
        if seed is None:
            continue
        header = itertools.takewhile(lambda line: line.startswith("#") or not line.strip(),
                                     path.read_text(encoding="utf-8").splitlines())
        named = [int(m.group(1)) for line in header for m in SEED.finditer(line)]
        assert named == [seed], path.name
        assert 2027 <= seed <= 2030


def test_every_pool_registry_is_named_in_the_data_doc() -> None:
    """``docs/DATA.md`` lists every pool registry in a table row with its entries and its seed."""
    rows = [line for line in (ROOT / "docs" / "DATA.md").read_text(encoding="utf-8").splitlines()
            if line.startswith("| `configs/landscapes")]
    for path in registry_files():
        entries, _, pool, seed = EXPECTED[path.name]
        if not pool:
            continue
        named = [row for row in rows if row.startswith(f"| `configs/{path.name}` |")]
        assert len(named) == 1, path.name
        cells = [cell.strip() for cell in named[0].strip("|").split("|")]
        assert (cells[1], cells[2], cells[3]) == (str(entries), "pool", "" if seed is None else str(seed)), (path.name, cells)


def test_each_navarra_2017_landscape_has_its_2024_twin_with_the_same_box() -> None:
    old = load_registry(CONFIGS / "landscapes_navarra_2017.yaml")
    new = load_registry(CONFIGS / "landscapes_pool_navarra.yaml")
    twins = {name: name.removesuffix("_2017") for name in old}
    assert all(name.endswith("_2017") for name in old)
    assert all(twin in new and new[twin].bbox == old[name].bbox for name, twin in twins.items())
    assert len(twins) == 50


def test_no_two_boxes_of_one_registry_overlap() -> None:
    for path in registry_files():
        boxes = _boxes(path)
        inside = np.triu(_overlaps(boxes, boxes), k=1)
        assert not inside.any(), f"{path.name}: {int(inside.sum())} overlapping pair(s)"


def test_only_the_allowed_registries_overlap_each_other() -> None:
    found = {}
    for first, second in itertools.combinations(registry_files(), 2):
        count = int(_overlaps(_boxes(first), _boxes(second)).sum())
        if count:
            found[(first.name, second.name)] = count
    assert found == OVERLAPS


@pytest.mark.parametrize("path", registry_files(), ids=lambda p: p.name)
def test_registry_content_matches_the_lock(path: Path) -> None:
    locked = dict(reversed(line.split("  ", 1)) for line in LOCK.read_text(encoding="utf-8").splitlines()
                  if line and not line.startswith("#"))
    assert locked.get(path.name) == registry_digest(path), (
        f"{path.name} changed: a registry behind documented results keeps its names, boxes, years, flags and "
        "order; if the change is meant, rerun scripts/refresh_registry_lock.py and say why in the commit")


def test_lock_lists_every_registry() -> None:
    assert LOCK.read_text(encoding="utf-8") == lock_text()


def test_registry_grids_closer_than_the_buffer_are_the_known_pairs() -> None:
    """Review F10: of the grids within 500 m, all but the two Canary pairs are copies of one ground (identical
    grids: the 25 Portuguese landscapes rebuilt from their points and the 50 Navarra landscapes flown twice),
    and every copy lies between the two files of one of the allowed overlaps."""
    pytest.importorskip("rasterio")
    from structure_from_embeddings.data.landscapes import close_grids, same_grid

    everything = load_registry(registry_files())
    file_of = {name: path.name for path in registry_files() for name in load_registry(path)}
    close = close_grids(everything.values())
    copies = [(a, b) for a, b, _gap in close if same_grid(everything[a], everything[b])]
    others = [(a, b, gap) for a, b, gap in close if not same_grid(everything[a], everything[b])]
    assert others == [("palma_tilos", "palma_barlovento", -160.0), ("gomera_garajonay", "gomera_norte", 400.0)]
    assert len(copies) == sum(OVERLAPS.values()) == 75
    by_files: dict[tuple[str, ...], int] = {}
    for a, b in copies:
        key = tuple(sorted((file_of[a], file_of[b])))
        by_files[key] = by_files.get(key, 0) + 1
    assert by_files == OVERLAPS


def test_targeted_pool_respects_panel_distance() -> None:
    """The targeted landscapes (#104) lie more than 5 km from every panel box and more than 1 km from the reserve."""
    from structure_from_embeddings.data.sampling import separation_km

    targeted = load_registry(CONFIGS / "landscapes_pool_targeted.yaml")
    panel = [ls.bbox for ls in load_registry(CONFIGS / "landscapes.yaml").values()]
    reserve = [ls.bbox for name in ("landscapes_pool.yaml", "landscapes_pool_pt2.yaml")
               for ls in load_registry(CONFIGS / name).values()]
    assert len(targeted) == 182 and all(ls.pool and not ls.test_only for ls in targeted.values())
    closest_panel = min(separation_km(ls.bbox, box) for ls in targeted.values() for box in panel)
    closest_reserve = min(separation_km(ls.bbox, box) for ls in targeted.values() for box in reserve)
    assert closest_panel > 5.0, closest_panel
    assert closest_reserve > 1.0, closest_reserve
