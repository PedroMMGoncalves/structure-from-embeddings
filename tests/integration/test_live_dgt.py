"""Live DGT CDD smoke test: authentication + STAC search, no downloads."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    os.environ.get("SFE_RUN_LIVE", os.environ.get("FUELGEOFM_RUN_LIVE")) != "1",
    reason="set SFE_RUN_LIVE=1 to run live integration tests",
)
def test_dgt_authentication_and_search() -> None:
    """The account of pt-dgt in the accounts file of your profile (0.2 Manage Accounts), or SFE_LIVE_ACCOUNTS: the test
    suite points SFE_CONFIG_DIR and SFE_ACCOUNTS at temporary folders, which hide the old credentials file."""
    from pathlib import Path

    from structure_from_embeddings.base.accounts import APP_FOLDER, FILE_NAME, Accounts
    from structure_from_embeddings.catalog.dgt import DgtCredentials
    from structure_from_embeddings.catalog.dgt_client import DgtCddClient

    default = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / APP_FOLDER / FILE_NAME
    account = Accounts(os.environ.get("SFE_LIVE_ACCOUNTS") or default).get("pt-dgt")
    if account is None:
        pytest.skip("no pt-dgt account in the accounts file of the profile")

    client = DgtCddClient()
    client.authenticate(DgtCredentials(account.user, account.secret))
    assert client.stac_ok()
    assets = client.collect_assets((-8.5, 40.0, -8.49, 40.01), ["MDT-2m"])
    assert isinstance(assets, dict)
