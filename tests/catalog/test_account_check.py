"""Access tests of the providers (T10, outcomes): against a server on this machine and a fake login only."""

from __future__ import annotations

import http.server
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from structure_from_embeddings.base.accounts import Accounts
from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.catalog import account_check
from structure_from_embeddings.catalog.account_check import (
    AccessResult,
    LoginRefused,
    check_access,
    provider_states,
    session_for,
)
from structure_from_embeddings.catalog.dgt import DGT_AUTH_HOST, DGT_CDD_BASE, DGT_CDD_SEARCH
from structure_from_embeddings.catalog.providers import (
    find_provider,
    load_providers,
    parse_entry,
    shipped_folder,
)

from ..base.fakes import FakeCipher

requests = pytest.importorskip("requests")
CANARY = "canary-Pa55word-7f3c"


class _Answer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        return

    def _code(self) -> int:
        return 401 if "refused" in self.path or "locked" in self.path else 500 if "broken" in self.path else 200

    def do_HEAD(self) -> None:  # noqa: N802 - the http.server name
        self.send_response(self._code())
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = b'{"features": [], "links": []}'
        self.send_response(self._code())
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def base() -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answer)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def accounts(tmp_path: Path) -> Accounts:
    return Accounts(tmp_path / "profile" / "accounts.ini", environ={"SFE_PROJECT": str(tmp_path / "p"),
                                                                    "SFE_CONFIG_DIR": str(tmp_path / "c")},
                    cipher=FakeCipher())


def _listed(tmp_path: Path, url: str, retries: int = 3) -> Any:
    """A direct provider whose tile list (on disk) names one tile at ``url``."""
    listing = tmp_path / "list.txt"
    listing.write_text(url + "/las_cam_536-4713_2024_NAV.laz\n", encoding="utf-8")
    raw = yaml.safe_load((shipped_folder() / "es-navarra.yaml").read_text(encoding="utf-8"))
    raw["surveys"] = [{"id": "2024", "years": [2024, 2024], "index": {"kind": "file", "url": str(listing)}}]
    raw["limits"] = {**raw["limits"], "retries": retries}
    return parse_entry(raw, shipped_folder() / "es-navarra.yaml")


def _stac(url: str, **access: Any) -> Any:
    raw = yaml.safe_load((shipped_folder() / "pt-dgt.yaml").read_text(encoding="utf-8"))
    raw["surveys"][0]["index"]["url"] = url
    raw["access"] = {**raw["access"], **access}
    return parse_entry(raw, shipped_folder() / "pt-dgt.yaml")


def test_a_head_on_a_known_tile(tmp_path: Path, base: str, accounts: Accounts) -> None:
    found = check_access(_listed(tmp_path, base + "/ok"), accounts)
    assert (found.result, found.detail, found.exit_code) == ("accepted", "HTTP 200 on las_cam_536-4713_2024_NAV.laz", 0)
    refused = check_access(_listed(tmp_path, base + "/refused"), accounts)
    assert (refused.result, refused.code, refused.exit_code) == ("refused", 401, 3)
    assert refused.message(find_provider(load_providers(), "es-navarra")).startswith(
        "es-navarra refused the request (HTTP 401)")
    broken = check_access(_listed(tmp_path, base + "/broken"), accounts)
    assert (broken.result, broken.detail) == ("unreachable", "HTTP 500")
    closed = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answer)
    port = closed.server_address[1]
    closed.server_close()
    gone = check_access(_listed(tmp_path, f"http://127.0.0.1:{port}", retries=0), accounts, timeout=10)
    assert gone.result == "unreachable" and gone.detail in ("ConnectionError", "ConnectTimeout")
    assert f"did not answer: check the network or proxy ({gone.detail})" in gone.message(
        find_provider(load_providers(), "es-navarra"))


def _euskadi(tmp_path: Path, url: str) -> Any:
    """The shipped FTP entry es-euskadi, its tile list (on disk) naming one tile at ``url``."""
    listing = tmp_path / "euskadi.txt"
    listing.write_text(url + "\n", encoding="utf-8")
    raw = yaml.safe_load((shipped_folder() / "es-euskadi.yaml").read_text(encoding="utf-8"))
    raw["surveys"][0]["index"] = {"kind": "file", "url": str(listing)}
    return parse_entry(raw, shipped_folder() / "es-euskadi.yaml")


def test_a_head_on_an_ftp_tile_is_its_login_and_one_size(tmp_path: Path, accounts: Accounts) -> None:
    """requests has no FTP adapter: the test of an ftp:// tile goes through ftplib, with no transfer."""
    from .ftp_server import serving_ftp

    with serving_ftp({"4850-47980.laz": b"x" * 1000}) as ftp:
        tile = ftp.url("full/4850-47980.laz")
        found = check_access(_euskadi(tmp_path, tile), accounts, timeout=10)
        assert (found.result, found.detail, found.exit_code) == ("accepted", "FTP 213 on 4850-47980.laz", 0)
        assert [c for c in ftp.commands if c.split()[0] in ("SIZE", "RETR")] == ["SIZE 4850-47980.laz"]
        missing = check_access(_euskadi(tmp_path, ftp.url("full/4850-47985.laz")), accounts, timeout=10)
        assert (missing.result, missing.detail, missing.exit_code) == ("unreachable", "FTP 550 on 4850-47985.laz", 3)
        assert missing.message(_euskadi(tmp_path, tile)) == ("es-euskadi did not answer: check the network or proxy "
                                                             "(FTP 550 on 4850-47985.laz)")
        ftp.refused = True
        refused = check_access(_euskadi(tmp_path, tile), accounts, timeout=10)
        assert (refused.result, refused.detail, refused.exit_code) == ("refused", "FTP 530 on 4850-47980.laz", 3)
        assert not [c for c in ftp.commands if c.startswith("RETR")]
        port = ftp.server_address[1]
    gone = check_access(_euskadi(tmp_path, f"ftp://127.0.0.1:{port}/full/4850-47980.laz"), accounts, timeout=10)
    assert gone.result == "unreachable" and gone.detail in ("ConnectionRefusedError", "TimeoutError")


def test_an_index_query_is_one_search(base: str, accounts: Accounts) -> None:
    direct = {"type": "direct", "test": "index-query"}
    assert check_access(_stac(base + "/search", **direct), accounts).result == "accepted"
    locked = check_access(_stac(base + "/locked/search", **direct), accounts)
    assert (locked.result, locked.code) == ("refused", 401)


def test_a_login_test_through_the_hook(accounts: Accounts) -> None:
    provider = find_provider(load_providers(), "pt-dgt")
    calls: list[str] = []

    def accept(session: Any, account: Any, provider: Any, timeout: float) -> None:
        calls.append(account.user)

    def refuse(session: Any, account: Any, provider: Any, timeout: float) -> None:
        raise LoginRefused("the login page came back", 401)

    def unplugged(session: Any, account: Any, provider: Any, timeout: float) -> None:
        raise requests.ConnectionError("no route")

    missing = check_access(provider, accounts, session=object(), logins={"dgt-cdd": accept})
    assert (missing.result, missing.exit_code) == ("missing", 2) and calls == []
    assert missing.message(provider) == "No account for pt-dgt: run 0.2 Manage Accounts (sign up at " \
                                        "https://cdd.dgterritorio.gov.pt)"
    accounts.set("pt-dgt", "me@example.org", CANARY)
    assert check_access(provider, accounts, session=object(), logins={"dgt-cdd": accept}).result == "accepted"
    assert calls == ["me@example.org"]
    refused = check_access(provider, accounts, session=object(), logins={"dgt-cdd": refuse})
    assert refused.message(provider) == ("pt-dgt refused the login (HTTP 401): check the account at "
                                         "https://cdd.dgterritorio.gov.pt (the login page came back)")
    gone = check_access(provider, accounts, session=object(), logins={"dgt-cdd": unplugged})
    assert (gone.result, gone.detail) == ("unreachable", "ConnectionError")
    assert all(CANARY not in text for text in (refused.message(provider), gone.message(provider), str(refused)))


class _Page:
    def __init__(self, url: str, status: int = 200, text: str = "") -> None:
        self.url, self.status_code, self.text = url, status, text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)


class FakeKeycloak:
    """The pages of the CDD login as DgtCddClient.authenticate reads them, for one user and password."""

    def __init__(self, password: str) -> None:
        self.password, self.headers, self.logged = password, {}, False

    def get(self, url: str, **kwargs: Any) -> _Page:
        if url == DGT_CDD_BASE:
            return _Page(url)
        form = ('<form id="kc-form-login" action="/realms/dgterritorio/login-actions/authenticate">'
                '<input type="hidden" name="session_code" value="abc"></form>')
        return _Page(url, text=form)

    def post(self, url: str, **kwargs: Any) -> _Page:
        if url == DGT_CDD_SEARCH:
            return _Page(url, 200 if self.logged else 401)
        assert url.startswith(DGT_AUTH_HOST) and kwargs["data"]["session_code"] == "abc"
        self.logged = kwargs["data"]["password"] == self.password
        return _Page(DGT_CDD_BASE + "/home" if self.logged else url)


def test_the_cdd_login_accepts_and_refuses(accounts: Accounts) -> None:
    provider = find_provider(load_providers(), "pt-dgt")
    accounts.set("pt-dgt", "me@example.org", CANARY)
    assert check_access(provider, accounts, session=FakeKeycloak(CANARY)).result == "accepted"
    refused = check_access(provider, accounts, session=FakeKeycloak("another"))
    assert refused.result == "refused" and "check the credentials" in refused.detail and CANARY not in refused.detail


def test_one_login_per_run(accounts: Accounts) -> None:
    provider = find_provider(load_providers(), "pt-dgt")
    account_check.forget_sessions()
    logins: list[str] = []

    def accept(session: Any, account: Any, provider: Any, timeout: float) -> None:
        logins.append(account.user)

    with pytest.raises(ConfigError, match="No account for pt-dgt: run 0.2 Manage Accounts"):
        session_for(provider, accounts, logins={"dgt-cdd": accept}, make=object)
    accounts.set("pt-dgt", "me", CANARY)
    first = session_for(provider, accounts, logins={"dgt-cdd": accept}, make=object)
    assert session_for(provider, accounts, logins={"dgt-cdd": accept}, make=object) is first and logins == ["me"]
    assert session_for(provider, accounts, fresh=True, logins={"dgt-cdd": accept}, make=object) is not first

    def refuse(session: Any, account: Any, provider: Any, timeout: float) -> None:
        raise LoginRefused("no", 401)

    with pytest.raises(DataError, match=r"pt-dgt refused the login \(HTTP 401\): check the account at"):
        session_for(provider, accounts, fresh=True, logins={"dgt-cdd": refuse}, make=object)
    account_check.forget_sessions()


def test_a_local_folder_and_the_states_of_the_providers(tmp_path: Path, accounts: Accounts) -> None:
    raw = yaml.safe_load((shipped_folder() / "es-navarra.yaml").read_text(encoding="utf-8"))
    raw.update(access={"type": "local", "test": "folder"}, coverage="from-index", id="local-mine", priority=100,
               surveys=[{"id": "local", "years": [2023, 2023],
                         "index": {"kind": "folder", "path": str(tmp_path), "tiles": "x.gpkg"}}])
    local = parse_entry(raw, tmp_path / "local-mine.yaml")
    assert check_access(local, accounts).result == "accepted"
    raw["surveys"][0]["index"]["path"] = str(tmp_path / "gone")
    assert check_access(parse_entry(raw, tmp_path / "local-mine.yaml"), accounts).result == "unreachable"
    providers = load_providers()
    rows = {row["provider"]: row for row in provider_states(providers, accounts)}
    assert rows["pt-dgt"]["state"] == "missing" and rows["es-navarra"]["state"] == "not needed"
    accounts.set("pt-dgt", "me", CANARY)
    accounts.record("pt-dgt", "accepted")
    rows = {row["provider"]: row for row in provider_states(providers, accounts)}
    assert (rows["pt-dgt"]["state"], rows["pt-dgt"]["user"]) == ("accepted", "me")
    assert all(CANARY not in str(value) for row in rows.values() for value in row.values())
    assert AccessResult("es-navarra", "not needed").message(providers[0]).endswith("no account needed")
