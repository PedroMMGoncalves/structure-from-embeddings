"""The documentation against the code: the command reference, the command names and the linked figures."""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

from structure_from_embeddings.cli.legacy import REMOVED, RENAMED, RENAMED_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
# the documents a user reads for the commands; the CHANGELOG keeps the old names on purpose
DOCS = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md", ROOT / "CONTRIBUTING.md",
                                               ROOT / "shells" / "arcgis" / "README.md"]
LINK = re.compile(r"\]\(([^)\s#]+\.png)\)")


def _cli_reference() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cli_reference", ROOT / "scripts" / "cli_reference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_reference_is_current() -> None:
    reference = _cli_reference()
    assert reference.REFERENCE == ROOT / "docs" / "CLI.md"
    assert reference.REFERENCE.read_text(encoding="utf-8") == reference.reference_text(), (
        "docs/CLI.md is not the reference of the current commands; run python scripts/cli_reference.py")


def _text(path: Path) -> str:
    """A document's text; for docs/CLI.md without its tables of old command names."""
    text = path.read_text(encoding="utf-8")
    if path.name == "CLI.md" and path.parent.name == "docs":
        heading = _cli_reference().OLD_NAMES_HEADING
        assert heading in text
        text = text.split(heading)[0]
    return text


def test_no_doc_names_an_old_command() -> None:
    """No document sends a user to a flat command name of 0.2 or to a removed command.

    A rule catches ``sfe <old>`` anywhere (prose, backticks, code blocks), an old
    name followed by an option in backticks (`` `train --confidence` ``), ``see
    <old>``, and the flat ``sfe evaluate --experiments ...`` form.
    """
    rules = [re.compile(r"(?<![\w-])sfe evaluate --(?!help)")]
    for old in sorted({*RENAMED, *REMOVED}):
        name = re.escape(old)
        rules += [re.compile(rf"(?<![\w-])sfe {name}(?![\w-])"), re.compile(rf"`{name} --"),
                  re.compile(rf"\bsee {name}(?![\w-])")]
    found = [f"{path.relative_to(ROOT).as_posix()}:{number}: {line.strip()}"
             for path in DOCS
             for number, line in enumerate(_text(path).splitlines(), 1)
             if any(rule.search(line) for rule in rules)]
    assert not found, found


def test_no_doc_names_a_renamed_option() -> None:
    """No document gives an option by its old name (``map forest-table --field``), outside the old-names tables."""
    rules = [re.compile(rf"(?<![\w-]){re.escape(old)}(?![\w-])")
             for renamed in RENAMED_OPTIONS.values() for old in renamed]
    found = [f"{path.relative_to(ROOT).as_posix()}:{number}: {line.strip()}"
             for path in DOCS
             for number, line in enumerate(_text(path).splitlines(), 1)
             if any(rule.search(line) for rule in rules)]
    assert not found, found


def test_linked_figures_exist() -> None:
    """Every PNG a document links (``![...](figures/x.png)``) is a file of ``docs/figures``."""
    links = [(path, target) for path in DOCS for target in LINK.findall(path.read_text(encoding="utf-8"))]
    figures = [(path, (path.parent / target).resolve()) for path, target in links]
    assert any(target.parent == ROOT / "docs" / "figures" for _, target in figures)
    missing = [f"{path.relative_to(ROOT).as_posix()}: {target}" for path, target in figures if not target.is_file()]
    assert not missing, missing


def _broken_paragraphs(text: str) -> list[tuple[int, str]]:
    """The lines outside code blocks that open a paragraph mid-sentence: a space and a lower-case word after an
    empty line, where an edit took a heading and the start of a sentence with it."""
    found, fence, previous = [], False, ""
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence and not previous.strip() and re.match(r" [a-z`]", line):
            found.append((number, line.strip()))
        previous = line
    return found


def test_no_paragraph_starts_mid_sentence() -> None:  # Phase C review: docs/PROVENANCE.md lost "## Figures"
    """An edit of docs/PROVENANCE.md took the heading "## Figures" and "Every figure is a PNG" with it, leaving a
    paragraph that opened on " written at 300 dpi by ..."; no document keeps a paragraph that opens so."""
    assert _broken_paragraphs("Text.\n\n written at 300 dpi by\n") == [(3, "written at 300 dpi by")]
    found = [f"{path.relative_to(ROOT).as_posix()}:{number}: {line}"
             for path in DOCS for number, line in _broken_paragraphs(path.read_text(encoding="utf-8"))]
    assert not found, found
    assert "## Figures\n\nEvery figure is a PNG written at 300 dpi" in (ROOT / "docs" / "PROVENANCE.md").read_text(
        encoding="utf-8")


def test_every_part_is_said_to_be_distributed_under_one_licence() -> None:  # Phase C review: the DGT port
    """The licence moved to GPL-3.0-or-later, and NOTICE and docs/CREDITS.md say the DGT port is under it, but
    the port's own docstrings still said "distributed under Apache-2.0". Every text that says what this package,
    or a part of it, is distributed under names GPL-3.0-or-later (or "the same licence" as the GPL toolbox)."""
    texts = [ROOT / "NOTICE", *DOCS, *sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "shells").rglob("*.py"))]
    found = []
    for path in texts:
        for match in re.finditer(r"distributed\s+under\s+(.{0,40})", path.read_text(encoding="utf-8"), re.S):
            said = " ".join(match.group(1).replace("#", " ").split())
            if not said.startswith(("the same licence", "GPL-3.0-or-later", "the GNU General Public")):
                found.append(f"{path.relative_to(ROOT).as_posix()}: distributed under {said}")
    assert not found, found
    assert any("distributed under" in path.read_text(encoding="utf-8")
               for path in (ROOT / "src" / "structure_from_embeddings" / "catalog").glob("dgt*.py"))


def test_the_docs_quote_the_rules_of_the_package() -> None:
    """Review R2-10: a rule quoted in the docs or the changelog is the rule of the package; an unreleased entry
    that quoted an earlier counting or grid rule read as the rule of the release."""
    from structure_from_embeddings.lidar.blocks import GRID_RULE
    from structure_from_embeddings.lidar.layers import COUNT_RULES

    for path in (*DOCS, ROOT / "CHANGELOG.md"):
        text = path.read_text(encoding="utf-8")
        for quoted in re.findall(r"mean-ground/highest-first/[^\s`'\")]*", text):
            assert quoted == GRID_RULE, (path.name, quoted)
        for quoted in re.findall(r"mean-ground/highest-first[^\s`'\")]*/count-\d+", text):
            assert quoted == GRID_RULE, (path.name, quoted)
        for number in re.findall(r"`COUNT_RULES` (\d+)", text):
            assert int(number) == COUNT_RULES, (path.name, number)
