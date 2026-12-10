"""Check the built distributions of a release before they are published.

    python scripts/check_release.py dist --tag v0.3.0

``dist`` holds the files of ``python -m build``: one wheel and one sdist.
The check fails (exit 1, one line per fault) when the version of either file
differs from the package version or from the tag (``v`` and the version),
when ``CITATION.cff`` gives another version, when the wheel lacks the
LICENSE or NOTICE, holds anything but the package and its metadata, or is
larger than ``MAX_WHEEL_MB``, and when the sdist holds a file of the ignored
``outputs`` folder. Without ``--tag`` the tag is not checked.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "structure_from_embeddings"
MAX_WHEEL_MB = 5.0
LICENCES = ("LICENSE", "NOTICE")


def _version_of_source() -> str:
    text = (ROOT / "src" / PACKAGE / "__init__.py").read_text(encoding="utf-8")
    found = re.search(r"""(?m)^__version__ *= *(['"])(.+?)\1""", text)
    return found.group(2) if found else ""


def _version_of_citation() -> str:
    found = re.search(r"(?m)^version: *['\"]?([^'\"\s]+)", (ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    return found.group(1) if found else ""


def problems(dist: Path, tag: str | None) -> list[str]:
    """Every fault of the distributions in ``dist``; an empty list when there is none."""
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        return [f"{dist} must hold one wheel and one sdist, found {len(wheels)} wheel(s) and {len(sdists)} sdist(s)"]
    wheel, sdist = wheels[0], sdists[0]
    version = _version_of_source()
    found: list[str] = []
    wheel_version = wheel.name.split("-")[1]
    sdist_version = sdist.name.removeprefix(f"{PACKAGE}-").removesuffix(".tar.gz")
    for name, value in (("wheel", wheel_version), ("sdist", sdist_version), ("CITATION.cff", _version_of_citation())):
        if value != version:
            found.append(f"{name} has version {value}, the package {version}")
    if tag is not None and tag != f"v{version}":
        found.append(f"tag {tag} does not match the package version {version} (expected v{version})")
    names = zipfile.ZipFile(wheel).namelist()
    info = f"{PACKAGE}-{wheel_version}.dist-info/"
    for licence in LICENCES:
        if f"{info}licenses/{licence}" not in names:
            found.append(f"the wheel has no {licence}")
    found += [f"the wheel holds {name}, outside the package" for name in names
              if not name.startswith((f"{PACKAGE}/", info))]
    size = wheel.stat().st_size / 2**20
    if size > MAX_WHEEL_MB:
        found.append(f"the wheel is {size:.1f} MB, above {MAX_WHEEL_MB:g} MB")
    with tarfile.open(sdist) as archive:
        found += [f"the sdist holds {name.split('/', 1)[1]}, from the ignored outputs folder"
                  for name in archive.getnames() if name.split("/", 1)[-1].startswith("outputs/")]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist", type=Path, help="the folder of the built wheel and sdist")
    parser.add_argument("--tag", help="the release tag, v and the version")
    args = parser.parse_args(argv)
    found = problems(args.dist, args.tag)
    for problem in found:
        print(problem, file=sys.stderr)
    if not found:
        print(f"{args.dist}: wheel and sdist of {_version_of_source()} are ready")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
