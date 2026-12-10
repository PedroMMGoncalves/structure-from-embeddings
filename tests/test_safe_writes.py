"""Every file the package writes goes through ``<name>.part`` and a rename (SPEC_v1 5.9)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "structure_from_embeddings"
# the research commands write their tables and summary into their own run folder, which no command reuses and
# whose manifest, written last through a part file, says whether the run finished (deviation B2-11)
RESEARCH_RUNS = [*sorted((PACKAGE / "experiments").glob("*.py")), PACKAGE / "cli" / "evaluate_commands.py"]
# the writers of tables, tiles, caches, rasters, sidecars, figures, registries, model files, settings and manifests
WRITERS = [path for path in sorted(PACKAGE.rglob("*.py")) if path not in RESEARCH_RUNS]
TARGET_FIRST = ("rasterio.open", "np.savez_compressed", "np.savez", "np.save")


def _is_part(node: ast.AST | None) -> bool:
    """Whether a write target is a part: the name ``atomic_path`` binds, a ``<name>.part`` path, a handle on it."""
    return node is not None and "part" in ast.unparse(node)


def _write_mode(node: ast.Call, position: int) -> bool:
    """Whether an ``open`` call (mode at ``position``) opens a whole file to write (``w``, ``x``; ``a`` is a log)."""
    modes = [*node.args[position:position + 1], *(k.value for k in node.keywords if k.arg == "mode")]
    return any(isinstance(m, ast.Constant) and isinstance(m.value, str) and m.value[:1] in "wx" for m in modes)


def _unsafe_writes(path: Path) -> list[str]:
    """Writes whose target is not a part."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        first = node.args[0] if node.args else None
        receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
        if name.endswith((".write_text", ".write_bytes")) and not _is_part(receiver):
            found.append(f"{path.name}:{node.lineno} {name}")
        elif name in TARGET_FIRST or name == "joblib.dump":
            target = node.args[1] if name == "joblib.dump" and len(node.args) > 1 else first
            mode = node.args[1] if name == "rasterio.open" and len(node.args) > 1 else None
            writes = name != "rasterio.open" or (isinstance(mode, ast.Constant) and mode.value == "w")
            if writes and not _is_part(target):
                found.append(f"{path.name}:{node.lineno} {name}({ast.unparse(target) if target else ''})")
        elif name.endswith((".to_csv", ".to_parquet", ".savefig")) and not _is_part(first):
            found.append(f"{path.name}:{node.lineno} {name}")
        elif name == "open" and _write_mode(node, 1) and not _is_part(first):
            found.append(f"{path.name}:{node.lineno} open({ast.unparse(first) if first else ''})")
        elif name.endswith(".open") and name != "rasterio.open" and _write_mode(node, 0) and not _is_part(receiver):
            found.append(f"{path.name}:{node.lineno} {name}")
    return found


def test_every_writer_writes_a_part_and_renames_it() -> None:
    assert PACKAGE / "data" / "build.py" in WRITERS and PACKAGE / "figures" / "style.py" in WRITERS
    unsafe = [line for path in WRITERS for line in _unsafe_writes(path)]
    assert not unsafe, unsafe


def test_the_check_finds_a_direct_write(tmp_path: Path) -> None:
    module = tmp_path / "writer.py"
    module.write_text(
        "np.savez_compressed(saved, all=a)\nfig.savefig(path)\nwith path.open('wb') as handle: pass\n"
        "open(path, 'w')\nlog.open('a')\nwith atomic_path(saved) as part, part.open('wb') as part_file:\n"
        "    np.savez_compressed(part_file, all=a)\n", encoding="utf-8")
    assert sorted(line.split()[0] for line in _unsafe_writes(module)) == [
        "writer.py:1", "writer.py:2", "writer.py:3", "writer.py:4"]


def test_a_geotiff_leaves_no_part(tmp_path: Path) -> None:
    pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.transform import Affine

    from structure_from_embeddings.maps.geotiff import write_class_raster

    path = write_class_raster(np.zeros((3, 4), dtype=np.uint8), tmp_path / "c.tif", transform=Affine(40.0, 0.0, 0.0, 0.0, -40.0, 400.0),
                              crs="EPSG:32629", colours={0: (1, 2, 3, 255)}, description="x", class_names={0: "a"})
    assert path.is_file() and [p.name for p in tmp_path.iterdir()] == ["c.tif"]


def test_the_count_cache_of_a_tile_is_never_half_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run killed while it writes the counts of a tile leaves no cache, so the next run counts it again."""
    import numpy as np

    from structure_from_embeddings.data.tile_counts import TileCounts, save_tile, saved_tile
    from structure_from_embeddings.lidar.extract import Extraction, PixelProducts

    saved = tmp_path / "tile.npz"
    lost = {"kept": 12, "by_class": {}, "return_numbers": True, "later": 0, "owned": 0}  # the record of #85
    tile = TileCounts(Extraction(4, 4), PixelProducts(20, 20), (0, 0), lost, [])
    tile.extraction.kept[3] = (12, 5)
    save_tile(saved, tile)
    again = saved_tile(saved)
    assert again is not None and again.extraction.kept[3].tolist() == [12, 5] and again.lost["kept"] == 12
    assert [p.name for p in tmp_path.iterdir()] == ["tile.npz"]

    def killed(handle, **arrays):
        handle.write(b"PK\x03\x04 half a zip")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez_compressed", killed)
    with pytest.raises(KeyboardInterrupt):
        save_tile(tmp_path / "other.npz", tile)
    assert [p.name for p in tmp_path.iterdir()] == ["tile.npz"]


def test_a_figure_leaves_no_part(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from structure_from_embeddings.figures import style

    fig, ax = style.pyplot().subplots()
    ax.plot([0, 1], [1, 0])
    path = style.save(fig, tmp_path / "quick.png", "sfe test")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and [p.name for p in tmp_path.iterdir()] == ["quick.png"]
