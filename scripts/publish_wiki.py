"""Write the pages of ``docs/wiki`` as a GitHub wiki expects them.

    python scripts/publish_wiki.py <folder>

The pages of ``docs/wiki`` link each other and the documents of the
repository with relative paths, so they read in the repository as they are.
A GitHub wiki is a separate repository (``<repository>.wiki.git``) in which
pages link by name and anything else by address: this script copies the
pages to ``<folder>`` with the links rewritten, ready to commit there.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / "docs" / "wiki"
REPOSITORY = "https://github.com/PedroMMGoncalves/structure-from-embeddings"
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s#]+)(#[^)\s]*)?\)")


def wiki_text(text: str, branch: str = "master") -> str:
    """``text`` with page links by name and the links into the repository as addresses on ``branch``."""
    def rewrite(match: re.Match[str]) -> str:
        image, label, target, anchor = match.group(1), match.group(2), match.group(3), match.group(4) or ""
        if target.startswith(("http://", "https://")):
            return match.group(0)
        if "/" not in target:  # another page of the wiki
            return f"[{label}]({target.removesuffix('.md')}{anchor})"
        path = (WIKI / target).resolve().relative_to(ROOT).as_posix()
        kind = "raw" if image else "blob"
        return f"{image}[{label}]({REPOSITORY}/{kind}/{branch}/{path}{anchor})"

    return LINK.sub(rewrite, text)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    target = Path(argv[0])
    target.mkdir(parents=True, exist_ok=True)
    pages = sorted(WIKI.glob("*.md"))
    for page in pages:
        (target / page.name).write_text(wiki_text(page.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    print(f"wrote {len(pages)} pages to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
