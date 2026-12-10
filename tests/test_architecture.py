"""The package's layering rules (design section 3), checked with the standard library only.

Layers: base 0; geo, lidar, catalog 1; data 2; methods 3; experiments 4; maps 5;
figures 6; cli 7. Every module but the top-level ``__init__`` sits in a layer's
subpackage, and no rule has an exception. The limit of 600 lines also holds for
the toolbox of version 1 (``shells/arcgis``).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

PACKAGE = "structure_from_embeddings"
SRC = Path(__file__).resolve().parents[1] / "src"
ROOT = SRC / PACKAGE

LAYERS = {
    "base": 0, "geo": 1, "lidar": 1, "catalog": 1, "data": 2, "methods": 3,
    "experiments": 4, "maps": 5, "figures": 6, "cli": 7,
}
MAX_LINES = 600
# what importing the CLI and building its command tree must not load (rule 5)
HEAVY = (
    "numpy", "pandas", "sklearn", "scipy", "rasterio", "geopandas", "pyogrio", "pyproj", "torch",
    "matplotlib", "requests", "laspy", "gcsfs", "geotessera", "xgboost", "lightgbm", "tabm",
)


def _modules() -> dict[str, Path]:
    """Every module of the package by dotted name under the package ("" for the package itself)."""
    found = {}
    for path in sorted(ROOT.rglob("*.py")):
        parts = list(path.relative_to(ROOT).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        found[".".join(parts)] = path
    return found


MODULES = _modules()
FLAT = {name for name, path in MODULES.items() if name and path.parent == ROOT and path.stem != "__init__"}


def _layer(module: str) -> int:
    if not module:
        return 0  # the top-level __init__ (the version)
    return LAYERS[module.split(".")[0]]


def _imports(module: str) -> Iterator[tuple[str, int, list[str]]]:
    """(imported module, line, names imported from it) for every import of a package module.

    Every import statement counts: module level, function bodies, ``TYPE_CHECKING``
    and ``try`` blocks. ``from x import y`` where ``x.y`` is a module imports that module.
    """
    path = MODULES[module]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = module.split(".") if module else []
    if path.stem != "__init__":
        package = package[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == PACKAGE or alias.name.startswith(PACKAGE + "."):
                    yield alias.name[len(PACKAGE) + 1:], node.lineno, []
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package[: len(package) - (node.level - 1)] if node.level > 1 else package
                base = ".".join([*parts, *([node.module] if node.module else [])])
            elif node.module and (node.module == PACKAGE or node.module.startswith(PACKAGE + ".")):
                base = node.module[len(PACKAGE) + 1:]
            else:
                continue
            names = []
            for alias in node.names:
                submodule = f"{base}.{alias.name}" if base else alias.name
                if submodule in MODULES:
                    yield submodule, node.lineno, []
                else:
                    names.append(alias.name)
            if names:
                yield base, node.lineno, names


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def test_every_module_has_a_layer() -> None:
    assert not FLAT, f"modules at the package root, outside every layer: {sorted(FLAT)}"
    unknown = {name.split(".")[0] for name in MODULES if name}
    assert unknown <= set(LAYERS), f"subpackages without a layer: {sorted(unknown - set(LAYERS))}"


def test_imports_point_down_the_layers() -> None:
    upward: list[str] = []
    for module in MODULES:
        for target, line, _names in _imports(module):
            assert target in MODULES, f"{MODULES[module].name}:{line} imports {target!r}, not a module"
            if _layer(target) > _layer(module):
                upward.append(f"{MODULES[module].relative_to(ROOT).as_posix()}:{line} imports {target}")
    assert not upward, f"imports up the layers: {upward}"


def test_no_private_names_cross_modules() -> None:
    found: set[tuple[str, str, str]] = set()
    for module in MODULES:
        for target, _line, names in _imports(module):
            if target != module:
                found.update((module, target, name) for name in names if _private(name))
    assert not found, f"private names imported from another module: {sorted(found)}"


def test_subpackage_inits_hold_no_imports() -> None:
    for module, path in MODULES.items():
        if path.stem != "__init__" or module in ("", "cli"):
            continue  # the top-level __init__ holds the version, cli/__init__ exposes the app
        body = ast.parse(path.read_text(encoding="utf-8")).body
        for index, node in enumerate(body):
            docstring = index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str)
            future = isinstance(node, ast.ImportFrom) and node.module == "__future__" \
                and [alias.name for alias in node.names] == ["annotations"]
            assert docstring or future, f"{path.relative_to(ROOT).as_posix()}:{node.lineno} is not a docstring"


def test_importing_the_cli_loads_no_science_library() -> None:
    code = (
        "import json, sys, structure_from_embeddings.cli as c, typer.main; "
        "typer.main.get_command(c.app); "
        f"print(json.dumps([c.__file__, sorted(m for m in sys.modules if m.split('.')[0] in {set(HEAVY)!r})]))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), *filter(None, [env.get("PYTHONPATH")])])
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    cli_file, loaded = json.loads(completed.stdout.strip().splitlines()[-1])
    assert Path(cli_file).resolve().is_relative_to(ROOT)  # this checkout, not an installed copy
    assert loaded == []


def test_no_module_exceeds_600_lines() -> None:
    lines = {
        path.relative_to(ROOT).as_posix(): len(path.read_text(encoding="utf-8").splitlines())
        for path in MODULES.values()
    }
    over = {name for name, count in lines.items() if count > MAX_LINES}
    assert not over, f"over {MAX_LINES} lines: {sorted(over)}"


TOOLBOX = SRC.parent / "shells" / "arcgis"


def test_no_toolbox_module_exceeds_600_lines() -> None:
    """The version 1 toolbox keeps the package's limit: its ``.pyt`` and every module beside it or in its
    helper package."""
    files = sorted(path for path in TOOLBOX.rglob("*") if path.suffix in (".py", ".pyt")
                   and "__pycache__" not in path.relative_to(TOOLBOX).parts)
    lines = {path.relative_to(TOOLBOX).as_posix(): len(path.read_text(encoding="utf-8").splitlines())
             for path in files}
    assert {"structure-from-embeddings.pyt", "sfe_runner.py", "sfe_edge.py", "sfe_tools/__init__.py"} <= set(lines)
    over = {name for name, count in lines.items() if count > MAX_LINES}
    assert not over, f"over {MAX_LINES} lines: {sorted(over)}"
