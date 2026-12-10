"""The restored burned-area builder against a table it wrote before its removal (real data, read-only).

Set SFE_RUN_LIVE=1 and SFE_BURNED_CHECK=<data root>;<landscape>, the data root holding the landscape's built
folder (table_40m.csv, mdt_2m.tif, mds_2m.tif), its kept burned_40m.csv and raw/icnf_areas_ardidas. The new
table is written into the test's temporary folder; nothing is written under the data root.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("SFE_RUN_LIVE") != "1" or not os.environ.get("SFE_BURNED_CHECK"),
                       reason="set SFE_RUN_LIVE=1 and SFE_BURNED_CHECK=<data root>;<landscape>"),
]


def test_a_kept_burned_table_is_reproduced_byte_for_byte(tmp_path: Path) -> None:
    from structure_from_embeddings.data.burned import (
        BURNED_TABLE,
        build_burned,
        default_burned_layers,
        load_layers,
    )

    root, name = os.environ["SFE_BURNED_CHECK"].split(";")
    source = Path(root) / name
    path = build_burned(source, load_layers(default_burned_layers(root)), destination=tmp_path / name)
    assert path.read_bytes() == (source / BURNED_TABLE).read_bytes()
