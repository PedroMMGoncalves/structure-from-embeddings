"""Write the project's typology, ``data/typologies/project-2026.json``, from the project's panel.

    python scripts/write_project_typology.py --data-root <folder of the built landscapes>

The panel is the registry ``configs/landscapes.yaml`` (every landscape that is
neither test-only nor in the pool). Its tables are read as every experiment
reads them (``data.loading.load_landscapes``), the structure types are
fitted on all of their cells (``data.targets.fit_typology``, six types,
seed 0) and the result is written as a typology of kind ``project``. It is
run once; the file is shipped with the package and chosen with
``sfe map train --typology project``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from structure_from_embeddings import __version__
    from structure_from_embeddings.data.landscapes import choose, load_registry
    from structure_from_embeddings.data.loading import load_landscapes
    from structure_from_embeddings.data.targets import N_TYPES, TYPOLOGY_SEED, fit_typology
    from structure_from_embeddings.data.typology import (
        PROJECT_TYPOLOGY,
        typologies_dir,
        typology_record,
        write_typology,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", type=Path, default=ROOT / "configs" / "landscapes.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=typologies_dir() / PROJECT_TYPOLOGY)
    args = parser.parse_args(argv)
    panel = choose(load_registry(args.registry), None, args.data_root, built=True, pool=False, test_only=False)
    data = load_landscapes(panel, args.data_root)
    record = typology_record(fit_typology(data, N_TYPES, TYPOLOGY_SEED), data, kind="project",
                             landscapes=[ls.name for ls in panel], seed=TYPOLOGY_SEED, package_version=__version__)
    write_typology(record, args.output)
    print(f"wrote {args.output}: {record['id']}, {len(panel)} landscapes, {len(data)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
