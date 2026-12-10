"""Write the .pyt.xml files of the version 1 toolbox from its registry: the help ArcGIS Pro shows.

    python scripts/toolbox_help.py

Each tool's file carries its description and the help of every parameter
(``shells/arcgis/sfe_tools/parameter_help.py``); the toolbox's file its
summary. Run it after a change of a label, a description or a help text;
``tests/test_arcgis_help.py`` fails while the files differ from the registry.
ArcGIS Pro rewrites the files when it opens the toolbox, adding only a date
stamp; ``git checkout -- shells/arcgis`` drops it.
"""

from __future__ import annotations

import sys
from pathlib import Path

SHELL = Path(__file__).resolve().parents[1] / "shells" / "arcgis"


def main() -> None:
    sys.path.insert(0, str(SHELL))
    import sfe_tools  # noqa: PLC0415 - the helpers sit beside the toolbox, as the .pyt finds them

    for name, text in sfe_tools.metadata_files().items():
        (SHELL / name).write_text(text, encoding="utf-8", newline="\r\n")  # as Pro writes them (.gitattributes)
        print(f"wrote {SHELL / name}")


if __name__ == "__main__":
    main()
