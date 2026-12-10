"""Rewrite ``tests/registries.lock``, the hashes of the committed landscape registries.

    python scripts/refresh_registry_lock.py

Prints the registries whose content changed. A change to a registry behind
documented results is a change to those results: commit the new lock with
the reason.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tests.test_registries import LOCK, lock_text  # noqa: E402


def main() -> int:
    new = lock_text()
    old = LOCK.read_text(encoding="utf-8") if LOCK.is_file() else ""
    before = set(old.splitlines())
    changed = [line.split("  ", 1)[1] for line in new.splitlines()
               if line not in before and not line.startswith("#")]
    LOCK.write_text(new, encoding="utf-8", newline="\n")
    print(f"{LOCK}: {len(changed)} registr{'y' if len(changed) == 1 else 'ies'} changed"
          + (f" ({', '.join(changed)})" if changed else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
