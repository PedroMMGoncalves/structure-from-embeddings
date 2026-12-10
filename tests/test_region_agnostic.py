"""P1: product code assumes no country, no land-cover map and no project landscape (T5).

The facts of a place live in data files: provider entries, forest-type
mappings, typologies, example layers. This scan reads the code of every
product module (the package without the research modules below, and the
toolbox) and refuses, outside docstrings and comments, the names of the
countries and regions of the shipped entries, the project's landscape names,
the land-cover map ``cos`` and EPSG codes (other than EPSG:4326, the one CRS
of every coverage and lookup). It also refuses the names that any module
binds to such a value at its top level (``PT_TM06 = "EPSG:3763"``,
``DEFAULT_CRS = PT_TM06``, ``INDEX_REGIONS``): a research module may hold
them, a product module may not use them. A product module with a research
part names that part in ``RESEARCH_NAMES``: the statement that binds the
name and its uses are left out, the rest of the module is scanned. A
research option of a product command is named by its parameter too
(``cos`` of ``map hazard``), whose uses as a name are left out.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "structure_from_embeddings"
TOOLBOX = ROOT / "shells" / "arcgis"
# the research modules, which may name the places and maps of the documented results, each with its reason
RESEARCH = {
    "catalog/dgt.py": "the DGT Data Center",
    "catalog/dgt_client.py": "the DGT Data Center",
    "catalog/height_map.py": "the tiles of the ETH baseline over the project's areas",
    "catalog/sentinel2.py": "the Sentinel-2 baseline of the project's landscapes",
    "catalog/tile_index.py": "the naming of the Spanish regional portals, for the research builds and pools",
    "cli/cos_hazard.py": "map hazard --cos, the forest types of the COS map, kept unchanged (P10)",
    "cli/evaluate_commands.py": "the experiments",
    "cli/figures_commands.py": "the research figures",
    "cli/hazard_heads_commands.py": "the battery of hazard heads (the COS reference of the targeted landscapes)",
    "cli/research_data_commands.py": "the research data commands (DGT download, pool draws by region, COS reference)",
    "data/baselines.py": "the baselines of the project's landscapes",
    "data/build.py": "the DGT build of the project's landscapes",
    "data/burned.py": "the ICNF burned areas of mainland Portugal, the fire history of the hazard heads",
    "data/covariates.py": "the covariates of the attribution test",
    "data/landcover.py": "COS, the land-cover map of the landcover experiment",
    "data/regions.py": "the regions of the pool draws",
    "data/sampling.py": "the pool draws of the scaling test",
    "figures/hazard.py": "the figures of the hazard tests",
    "figures/results.py": "the figures of the documented results",
    "figures/study_area.py": "the map of the project's landscapes",
    "figures/terrain.py": "the relief under the research maps",
    "maps/cos_hazard.py": "map hazard --cos, the forest types of the COS map, kept unchanged (P10)",
}
RESEARCH_FOLDERS = ("experiments/",)
# the research parts of product modules: (module, name) leaves out the top-level statement that binds the name
# (a function, a class, a constant, an import) and every use of the name in that module, and nothing else; a
# parameter of a function of the module (a research option) is bound by no statement: only its uses are left out
RESEARCH_NAMES = {
    ("base/constants.py", "PT_TM06"): "the CRS of the project's landscapes (its users are scanned by name)",
    ("cli/map_commands.py", "COS_OPTION"): "the option --cos of map hazard, kept unchanged (P10)",
    ("cli/map_commands.py", "IN_PLACE_OF_COS"): "the end of the help of map hazard --forest, which names --cos",
    ("cli/map_commands.py", "cos"): "the parameter of --cos in map hazard: its uses, names only (texts are scanned)",
    ("cli/map_commands.py", "cos_hazard"): "the map of map hazard --cos",
    ("cli/map_commands.py", "refuse_cos_with_forest"): "the check that map hazard has no --cos with --forest",
    ("cli/map_predict_commands.py", "PT_TM06"): "the default --crs of the --bbox map, the project's, kept unchanged (P10)",
    ("data/embeddings.py", "PT_TM06"): "the default CRS of the readers, the project's (the products pass theirs)",
    ("data/landscapes.py", "DEFAULT_CRS"): "the CRS of a registry entry that names none: the project's landscapes",
    ("data/landscapes.py", "PT_TM06"): "the value of DEFAULT_CRS",
    ("maps/predict.py", "PT_TM06"): "the default CRS of the --bbox map, kept unchanged (P10)",
    ("methods/hazard.py", "forest_type"): "the forest types of the COS classes, for map hazard --cos (limit L5)",
}
PLACES = {
    "portugal", "portuguesa", "spain", "espana", "españa", "france", "netherlands", "nederland", "navarra",
    "catalunya", "cataluna", "cataluña", "euskadi", "castilla", "canarias", "gomera", "lousa", "lousã", "madeira",
    "azores", "acores", "açores", "andalucia", "galicia", "extremadura",
}
EPSG = re.compile(r"EPSG:(\d+)", re.IGNORECASE)
GLOBAL_EPSG = {"4326"}
WORD = re.compile(r"[a-zà-ÿ]+")


POOL_NAME = re.compile(r"^[a-z]\d{3}(_\d{4})?$")  # pool landscapes are numbered: too short to scan for


def _landscape_names() -> set[str]:
    """The names of the project's landscapes in every committed registry, but the numbered pools."""
    names = set()
    for path in sorted((ROOT / "configs").glob("landscapes*.yaml")):
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        names |= {str(name).lower() for name in loaded.get("landscapes", {}) if not POOL_NAME.match(str(name))}
    return {word for name in names for word in WORD.findall(name.replace("_", " ")) if len(word) >= 4}


def product_files() -> list[Path]:
    package = [path for path in sorted(PACKAGE.rglob("*.py"))
               if path.relative_to(PACKAGE).as_posix() not in RESEARCH
               and not path.relative_to(PACKAGE).as_posix().startswith(RESEARCH_FOLDERS)]
    # the toolbox of version 1 (P10)
    shell = [*sorted((TOOLBOX / "sfe_tools").glob("*.py")),
             *(TOOLBOX / name for name in ("sfe_runner.py", "sfe_edge.py", "structure-from-embeddings.pyt"))]
    return [*package, *shell]


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value,
                                                                                                    str):
                found.add(id(first.value))
    return found


def _bound(node: ast.stmt) -> set[str]:
    """The names a top-level statement binds: a function or a class, the targets of an assignment, an import."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {target.id for target in node.targets if isinstance(target, ast.Name)}
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return {node.target.id}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {alias.asname or alias.name.rsplit(".", 1)[-1] for alias in node.names}
    return set()


def _left_out(tree: ast.Module, allowed: frozenset[str]) -> set[int]:
    """The nodes of the top-level statements that bind names of ``allowed`` only, and the imports of those names."""
    found: set[int] = set()
    for node in tree.body:
        names = _bound(node)
        if names and names <= allowed and not isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update(id(sub) for sub in ast.walk(node))
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and (node.asname or node.name.rsplit(".", 1)[-1]) in allowed:
            found.add(id(node))
    return found


def _texts(path: Path, allowed: frozenset[str] = frozenset()) -> list[tuple[int, str, str]]:
    """``(line, kind, text)`` of every string constant (not a docstring) and every name the code defines or uses.

    The research names ``allowed`` (``RESEARCH_NAMES``) are left out: the
    statement that binds each and every use of it.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    skip = _docstrings(tree) | _left_out(tree, allowed)
    found: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append((node.lineno, "text", node.value))
        elif isinstance(node, ast.Name):
            found.append((node.lineno, "name", node.id))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((node.lineno, "name", node.name))
        elif isinstance(node, ast.arg):
            found.append((node.lineno, "name", node.arg))
        elif isinstance(node, ast.keyword) and node.arg:
            found.append((node.value.lineno, "name", node.arg))
        elif isinstance(node, ast.Attribute) and node.attr != "cos":  # math.cos and numpy.cos are not the map
            found.append((node.lineno, "name", node.attr))
        elif isinstance(node, ast.alias):  # what an import brings in, under its own name and its alias
            found += [(node.lineno, "name", name) for name in (node.name.rsplit(".", 1)[-1], node.asname) if name]
    return [(line, kind, text) for line, kind, text in found if not (kind == "name" and text in allowed)]


def _regional_text(text: str, landscapes: set[str]) -> bool:
    words = set(WORD.findall(text.lower().replace("_", " ")))
    return bool(words & (PLACES | landscapes)) or "cos" in words or bool(set(EPSG.findall(text)) - GLOBAL_EPSG)


def _bindings(tree: ast.Module) -> list[tuple[list[str], ast.AST]]:
    """The names a module binds at its top level, with the value each is bound to."""
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name) and not t.id.startswith("__")]
            found.append((names, node.value))  # __all__ lists names; it binds none to a value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found.append(([node.target.id], node.value))
    return [(names, value) for names, value in found if names]


def regional_names(files: list[Path], landscapes: set[str]) -> dict[str, str]:
    """The top-level names of ``files`` bound to a place, ``cos``, an EPSG code but 4326 or another such name.

    Maps each name to the first module that binds it; a name bound to a
    regional name (``DEFAULT_CRS = PT_TM06``) is regional too.
    """
    trees = {path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path)) for path in files}
    found: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for path, tree in trees.items():
            for names, value in _bindings(tree):
                if all(name in found for name in names):
                    continue
                regional = any(
                    (isinstance(sub, ast.Constant) and isinstance(sub.value, str) and _regional_text(sub.value,
                                                                                                    landscapes))
                    or (isinstance(sub, ast.Name) and sub.id in found) for sub in ast.walk(value))
                if regional:
                    for name in names:
                        found.setdefault(name, path.name)
                    changed = True
    return found


def _aliases(path: Path, regional: dict[str, str]) -> dict[str, str]:
    """``regional`` with the names a module imports a regional name as (``import PT_TM06 as GRID``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = dict(regional)
    for node in ast.walk(tree):
        if isinstance(node, ast.alias) and node.asname and node.name.rsplit(".", 1)[-1] in regional:
            found[node.asname] = regional[node.name.rsplit(".", 1)[-1]]
    return found


def findings(path: Path, landscapes: set[str], regional: dict[str, str] | None = None,
             allowed: frozenset[str] = frozenset()) -> list[str]:
    """What the scan refuses in one module; ``regional`` (from ``regional_names``) adds the regional names.

    ``allowed`` holds the research names of the module (``RESEARCH_NAMES``), which are left out.
    """
    found = []
    regional = _aliases(path, regional) if regional else {}
    for line, kind, text in sorted(_texts(path, allowed), key=lambda item: item[0]):
        words = set(WORD.findall(text.lower().replace("_", " ")))
        places = sorted(words & (PLACES | landscapes))
        if places:
            found.append(f"{path.name}:{line} {kind} {text[:60]!r} names {', '.join(places)}")
        if "cos" in words:
            found.append(f"{path.name}:{line} {kind} {text[:60]!r} names the land-cover map cos")
        codes = sorted(set(EPSG.findall(text)) - GLOBAL_EPSG) if kind == "text" else []
        if codes:
            found.append(f"{path.name}:{line} text {text[:60]!r} names EPSG:{', EPSG:'.join(codes)}")
        if kind == "name" and regional and text in regional:
            found.append(f"{path.name}:{line} name {text!r}, which {regional[text]} binds to a regional value")
    return found


def test_product_modules_name_no_place_no_land_cover_map_and_no_epsg_code() -> None:
    landscapes = _landscape_names()
    assert {"lousa", "gredos"} <= landscapes | PLACES
    files = product_files()
    assert PACKAGE / "catalog" / "providers.py" in files and PACKAGE / "data" / "plan.py" in files
    assert PACKAGE / "maps" / "update.py" in files  # the update of tool 3.6 is a product (B10)
    # what tools 1.4, 2.1, 3.1, 3.3 and 3.5 run, beside their research parts
    assert {PACKAGE / name for name in ("data/landscapes.py", "data/embeddings.py", "maps/hazard.py",
                                        "maps/predict.py", "base/settings.py", "figures/sheet.py",
                                        "cli/map_commands.py", "cli/data_commands.py")} <= set(files)
    assert all(path.is_file() for path in files)
    regional = regional_names(sorted(PACKAGE.rglob("*.py")), landscapes)
    assert {"PT_TM06", "DEFAULT_CRS", "COS_CRS", "INDEX_REGIONS", "REGION_OF_CRS"} <= set(regional)
    names: dict[Path, frozenset[str]] = {}
    for module, name in RESEARCH_NAMES:
        names[PACKAGE / module] = names.get(PACKAGE / module, frozenset()) | {name}
    found = [line for path in files for line in findings(path, landscapes, regional, names.get(path, frozenset()))]
    assert not found, "\n".join(found)


def test_the_research_list_names_modules_that_exist() -> None:
    missing = [name for name in RESEARCH if not (PACKAGE / name).is_file()]
    assert not missing, missing


def _parameters(tree: ast.Module) -> set[str]:
    """The parameters of the functions a module defines at its top level."""
    return {arg.arg for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}


def test_the_research_names_are_bound_at_the_top_of_product_modules_or_are_parameters() -> None:
    for module, name in RESEARCH_NAMES:
        path = PACKAGE / module
        assert path.is_file() and module not in RESEARCH and not module.startswith(RESEARCH_FOLDERS), module
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert any(name in _bound(node) for node in tree.body) or name in _parameters(tree), (module, name)


def test_the_scan_leaves_out_the_research_names_of_a_module_and_nothing_else(tmp_path: Path) -> None:
    module = tmp_path / "mixed.py"
    module.write_text(
        "from .constants import GRID_CRS, YEARS\n\n"
        "NOTE = 'measured in Spain'\n\n"
        "def box_map(crs=GRID_CRS):\n"
        "    return 'EPSG:3763', NOTE\n\n"
        "def area_map(crs=GRID_CRS):\n"
        "    return crs, YEARS, NOTE, 'Navarra'\n", encoding="utf-8")
    regional = {"GRID_CRS": "constants.py", **regional_names([module], set())}
    assert set(regional) == {"GRID_CRS", "NOTE"}
    found = findings(module, set(), regional, frozenset({"box_map", "NOTE"}))
    assert [line.split(" ", 3)[:3] for line in found] == [
        ["mixed.py:1", "name", "'GRID_CRS',"], ["mixed.py:8", "name", "'GRID_CRS',"], ["mixed.py:9", "text", "'Navarra'"]]
    assert len(findings(module, set(), regional)) == 9  # without the research names


# a place planted in a product option of a real product command module: (module, text, planted text, place)
PLANTED_IN_PRODUCT_OPTIONS = [
    ("cli/map_predict_commands.py", '"--aoi", help=', '"--aoi", "--lousa-area", help=', "lousa"),  # tools 3.1, 3.3
    ("cli/map_commands.py", "a stand is closed, 0-1", "a stand is closed in Portugal, 0-1", "portugal"),  # 3.3, 3.4
    ("cli/map_commands.py", 'file geodatabase)" + IN_PLACE_OF_COS', 'file geodatabase) of Spain" + IN_PLACE_OF_COS',
     "spain"),  # the product half of the help of --forest
]


@pytest.mark.parametrize(("module", "text", "planted", "place"), PLANTED_IN_PRODUCT_OPTIONS)
def test_the_research_names_of_a_product_command_leave_its_product_options_scanned(
        tmp_path: Path, module: str, text: str, planted: str, place: str) -> None:
    """The research part of a product command is named, not the command: a place in its other options is found."""
    landscapes = _landscape_names()
    regional = regional_names(sorted(PACKAGE.rglob("*.py")), landscapes)
    allowed = frozenset(name for listed, name in RESEARCH_NAMES if listed == module)
    path = PACKAGE / module
    source = path.read_text(encoding="utf-8")
    assert source.count(text) == 1 and not findings(path, landscapes, regional, allowed)
    copy = tmp_path / path.name
    copy.write_text(source.replace(text, planted), encoding="utf-8")
    line = source[:source.index(text)].count("\n") + 1
    found = findings(copy, landscapes, regional, allowed)
    assert len(found) == 1 and found[0].startswith(f"{path.name}:{line} text "), found
    assert found[0].endswith(f"names {place}"), found


def test_the_scan_finds_what_it_refuses(tmp_path: Path) -> None:
    module = tmp_path / "planted.py"
    module.write_text(
        '"""A docstring may say Portugal and EPSG:3763."""\n'
        "import math\n\n"
        "def lousa_grid(crs='EPSG:3763'):\n"
        "    # a comment may say Navarra\n"
        "    return math.cos(0.0), 'EPSG:4326', cos_field, 'Spain'\n", encoding="utf-8")
    found = findings(module, {"lousa"})
    assert [line.split(" ", 2)[:2] for line in found] == [
        ["planted.py:4", "name"], ["planted.py:4", "text"], ["planted.py:6", "name"], ["planted.py:6", "text"]]


def test_the_scan_finds_a_regional_constant_used_by_name(tmp_path: Path) -> None:
    """A product module that takes a research module's CRS through its constant is refused at each use."""
    research = tmp_path / "constants.py"
    research.write_text('GRID_CRS = "EPSG:3763"\nLOCAL = GRID_CRS\nYEARS = range(2017, 2026)\n'
                        'REGIONS: dict = {"navarra": {"tile_km": 1.0}}\n', encoding="utf-8")
    regional = regional_names([research], set())
    assert regional == {"GRID_CRS": "constants.py", "LOCAL": "constants.py", "REGIONS": "constants.py"}
    product = tmp_path / "product.py"
    product.write_text(
        "from .constants import YEARS, LOCAL as CRS\n"
        "from . import constants\n\n"
        "def grid(bbox, crs=CRS):\n"
        "    return bbox, crs, YEARS, constants.REGIONS\n", encoding="utf-8")
    found = findings(product, set(), regional)
    assert [line.split(" ", 3)[:3] for line in found] == [
        ["product.py:1", "name", "'LOCAL',"], ["product.py:1", "name", "'CRS',"], ["product.py:4", "name", "'CRS',"],
        ["product.py:5", "name", "'REGIONS',"]]
    assert all("binds to a regional value" in line for line in found)
