"""T22, on demand: each shipped provider lists the tiles of one known box and answers one HEAD; nothing is downloaded.

The DGT download address refuses a HEAD (403) and works once: pt-dgt is asked for the first kilobyte of its tile
instead (a GET with a range, answered 206), which uses the address; the fetcher asks the index for a new one.

Run with ``SFE_RUN_LIVE=1``. pt-dgt needs its account in the accounts file of
your profile (0.2 Manage Accounts, or ``SFE_PT_DGT_USER`` and ``SFE_PT_DGT_PASSWORD``):
the test suite points ``SFE_ACCOUNTS`` at a temporary file, so the live run
reads ``SFE_LIVE_ACCOUNTS`` or the default file under ``LOCALAPPDATA``. The
boxes are small places inside each coverage [tbv]; a box without tiles is
reported, not hidden.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
LIVE = os.environ.get("SFE_RUN_LIVE", os.environ.get("FUELGEOFM_RUN_LIVE")) == "1"
BOXES = {  # west, south, east, north in EPSG:4326, about 1 km wide [tbv]
    "pt-dgt": (-8.245, 40.100, -8.235, 40.108),
    "es-navarra": (-1.650, 42.810, -1.640, 42.818),
    "es-castilla-leon": (-4.730, 41.650, -4.720, 41.658),
    "es-catalunya": (1.850, 41.600, 1.860, 41.608),
    "es-euskadi": (-2.680, 42.850, -2.670, 42.858),
}


@pytest.mark.skipif(not LIVE, reason="set SFE_RUN_LIVE=1 to run live integration tests")
@pytest.mark.parametrize("provider_id", sorted(BOXES))
def test_a_shipped_provider_lists_a_box_and_answers_a_head(provider_id: str, tmp_path: Path) -> None:
    from structure_from_embeddings.base.accounts import APP_FOLDER, FILE_NAME, Accounts
    from structure_from_embeddings.catalog.account_check import forget_sessions, session_for
    from structure_from_embeddings.catalog.http import USER_AGENT
    from structure_from_embeddings.catalog.indexes import find_tiles
    from structure_from_embeddings.catalog.providers import find_provider, load_providers

    provider = find_provider(load_providers(), provider_id)
    default = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / APP_FOLDER / FILE_NAME
    accounts = Accounts(os.environ.get("SFE_LIVE_ACCOUNTS") or default)
    if provider.access["type"] == "account" and accounts.get(str(provider.access["account"])) is None:
        pytest.skip(f"no account for {provider_id} in {accounts.path}")
    try:
        session = session_for(provider, accounts)
        tiles = find_tiles(provider, provider.survey(), BOXES[provider_id], cache=tmp_path / "index",
                           session=session)
        assert tiles, f"{provider_id}: no tile meets {BOXES[provider_id]}"
        url = tiles[0].source
        if url.lower().startswith("ftp://"):
            with urllib.request.urlopen(url, timeout=60) as answer:  # noqa: S310 - the entry's own tile
                assert answer is not None
        elif provider.access.get("test") == "login-search":
            response = session.get(url, stream=True, timeout=60, headers={"User-Agent": USER_AGENT,
                                                                          "Range": "bytes=0-1023"})
            response.close()
            assert response.status_code in (200, 206), (provider_id, response.status_code)
        else:
            response = session.head(url, allow_redirects=True, timeout=60, headers={"User-Agent": USER_AGENT})
            assert response.status_code == 200, (provider_id, url, response.status_code)
    finally:
        forget_sessions()
