"""Write the .pyt.xml files of the version 1 toolbox from its registry: the help ArcGIS Pro shows.

    python scripts/toolbox_help.py

The toolbox writes the same files itself when ArcGIS Pro opens it
(``sfe_tools.write_help``); they are not in the repository. This script
writes them without Pro, to read them after a change of a label, a
description or a help text.
"""

from __future__ import annotations

import sys
from pathlib import Path

SHELL = Path(__file__).resolve().parents[1] / "shells" / "arcgis"


def main() -> None:
    sys.path.insert(0, str(SHELL))
    import sfe_tools  # noqa: PLC0415 - the helpers sit beside the toolbox, as the .pyt finds them

    for name in sfe_tools.write_help(SHELL):
        print(f"wrote {SHELL / name}")


if __name__ == "__main__":
    main()
