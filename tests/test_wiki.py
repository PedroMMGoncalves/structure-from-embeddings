"""The user guide of ``docs/wiki``: its links resolve, its sidebar lists every page, and it converts to a wiki."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / "docs" / "wiki"
LINK = re.compile(r"\]\(([^)\s#]+)(?:#[^)\s]*)?\)")


def _pages() -> list[Path]:
    return sorted(WIKI.glob("*.md"))


def test_every_relative_link_of_the_guide_is_a_file() -> None:
    missing = [(page.name, target) for page in _pages() for target in LINK.findall(page.read_text(encoding="utf-8"))
               if not target.startswith("http") and not (WIKI / target).resolve().is_file()]
    assert not missing


def test_the_sidebar_and_the_home_page_list_every_page() -> None:
    names = {page.name for page in _pages()} - {"Home.md", "_Sidebar.md"}
    assert names
    for index in ("Home.md", "_Sidebar.md"):
        assert names <= set(LINK.findall((WIKI / index).read_text(encoding="utf-8"))), index


def test_the_guide_names_no_section_by_number() -> None:  # pages are read in any order
    assert not [page.name for page in _pages() if re.search(r"\bsection\s+\d", page.read_text(encoding="utf-8"))]


def test_the_pages_convert_to_wiki_links() -> None:
    spec = importlib.util.spec_from_file_location("publish_wiki", ROOT / "scripts" / "publish_wiki.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = module.wiki_text("[a](Outputs.md#x) [b](../CLI.md#y) ![c](../figures/f.png) [d](https://e.org)")
    assert text == ("[a](Outputs#x) [b](https://github.com/PedroMMGoncalves/structure-from-embeddings/blob/master/"
                    "docs/CLI.md#y) ![c](https://github.com/PedroMMGoncalves/structure-from-embeddings/raw/master/"
                    "docs/figures/f.png) [d](https://e.org)")
