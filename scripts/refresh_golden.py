"""Regenerate the expected files of the golden regression tests (``tests/golden``).

    python scripts/refresh_golden.py [--case NAME ...] [--write]

Builds every case (or the named ones), compares each with its expected file
and prints whether it is new, unchanged or changed. Only ``--write`` writes
the files of new and changed cases. pytest never runs this script: a refresh
belongs in a commit that says why the numbers moved.

Run it from the repository with one thread (``OMP_NUM_THREADS=1``,
``MKL_NUM_THREADS=1``, ``OPENBLAS_NUM_THREADS=1``); it imports the package
from this repository's ``src`` whatever else is installed.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tests.golden.cases import CASES, csv_text, differences, read_csv_text  # noqa: E402

import structure_from_embeddings  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", action="append", default=[], metavar="NAME", help="only this case (repeatable)")
    parser.add_argument("--write", action="store_true", help="write the expected files of new and changed cases")
    args = parser.parse_args(argv)
    known = {case.name: case for case in CASES}
    unknown = [name for name in args.case if name not in known]
    if unknown:
        parser.error(f"unknown case(s): {', '.join(unknown)}; known: {', '.join(known)}")
    chosen = [known[name] for name in args.case] if args.case else list(CASES)
    print(f"package: {structure_from_embeddings.__file__}")
    changed = 0
    for case in chosen:
        missing = [module for module in case.needs if not _importable(module)]
        if missing:
            print(f"{case.name}: skipped, needs {', '.join(missing)}")
            continue
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # as pytest runs the cases (filterwarnings = error)
            text = csv_text(case.build())
        seconds = time.perf_counter() - started
        if not case.expected.is_file():
            status = "new"
        else:
            problems = differences(read_csv_text(case.expected.read_text(encoding="utf-8")), read_csv_text(text))
            status = "unchanged" if not problems else "changed: " + "; ".join(problems)
        if status != "unchanged":
            changed += 1
            if args.write:
                case.expected.parent.mkdir(parents=True, exist_ok=True)
                case.expected.write_text(text, encoding="utf-8", newline="\n")
                status += " (written)"
        print(f"{case.name}: {status} ({seconds:.1f} s)")
    verb = "written" if args.write else "to write"
    print(f"{len(chosen)} case(s), {changed} new or changed{f' and {verb}' if changed else ''}")
    return 0


def _importable(module: str) -> bool:
    try:
        __import__(module)
    except ImportError:
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
