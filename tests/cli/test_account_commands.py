"""``sfe config accounts``, the account rows of ``config check`` and ``sfe data providers fetch`` (T4, T8-T10).

No request leaves this machine: logins are fakes, and the tiles come from a server on 127.0.0.1.
"""

from __future__ import annotations

import http.server
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from structure_from_embeddings.base import accounts as accounts_module
from structure_from_embeddings.catalog import account_check
from structure_from_embeddings.catalog.account_check import LoginRefused
from structure_from_embeddings.catalog.providers import shipped_folder
from structure_from_embeddings.cli import app

from ..base.fakes import FakeCipher
from .helpers import plain

CANARY = "canary-Pa55word-7f3c"


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Settings, accounts and an old-credentials project folder of this test; a workspace set as tool 0.1 sets it."""
    monkeypatch.setenv("SFE_CONFIG_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("SFE_ACCOUNTS", str(tmp_path / "profile" / "accounts.ini"))
    monkeypatch.setenv("SFE_PROJECT", str(tmp_path / "project"))
    monkeypatch.delenv("SFE_SECRET", raising=False)
    if os.name != "nt":  # DPAPI is Windows only: elsewhere the stand-in cipher
        monkeypatch.setattr(accounts_module, "Dpapi", lambda **kwargs: FakeCipher())
    assert CliRunner().invoke(app, ["config", "set", "--workspace", str(tmp_path / "ws")]).exit_code == 0
    yield tmp_path / "profile" / "accounts.ini"
    account_check.forget_sessions()


def _accept(session: Any, account: Any, provider: Any, timeout: float) -> None:
    return None


def _refuse(session: Any, account: Any, provider: Any, timeout: float) -> None:
    raise LoginRefused("the login page came back", 401)


def _states(tmp_path: Path) -> dict[str, dict[str, Any]]:
    out = tmp_path / "accounts.json"
    result = CliRunner().invoke(app, ["config", "accounts", "list", "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    return {item["provider"]: item for item in json.loads(out.read_text(encoding="utf-8"))["items"]}


def test_accounts_are_saved_tested_listed_and_removed(tmp_path: Path, profile: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    states = _states(tmp_path)
    assert states["pt-dgt"]["state"] == "missing" and states["es-navarra"]["state"] == "not needed"
    result = CliRunner().invoke(app, ["config", "accounts", "set", "pt-dgt", "--user", "me@example.org"])
    assert result.exit_code == 2 and "give the password in the environment variable SFE_SECRET" in plain(result.output)
    monkeypatch.setenv("SFE_SECRET", CANARY)
    result = CliRunner().invoke(app, ["config", "accounts", "set", "es-navarra", "--user", "me"])
    assert result.exit_code == 2 and "es-navarra needs no account" in plain(result.output)
    monkeypatch.setenv("SFE_SECRET", CANARY)
    out = tmp_path / "set.json"
    result = CliRunner().invoke(app, ["config", "accounts", "set", "pt-dgt", "--user", "me@example.org",
                                      "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    assert "SFE_SECRET" not in os.environ  # read once, then dropped from the process
    assert CANARY not in result.output and CANARY not in out.read_text(encoding="utf-8")
    assert CANARY not in profile.read_text(encoding="utf-8") and "password = dpapi:" in profile.read_text(
        encoding="utf-8")
    assert _states(tmp_path)["pt-dgt"]["text"] == "saved but not tested"
    monkeypatch.setitem(account_check.LOGINS, "dgt-cdd", _accept)
    result = CliRunner().invoke(app, ["config", "accounts", "test", "pt-dgt"])
    assert result.exit_code == 0 and "pt-dgt: accepted (login and one search)" in result.output
    assert _states(tmp_path)["pt-dgt"]["state"] == "accepted"
    monkeypatch.setitem(account_check.LOGINS, "dgt-cdd", _refuse)
    result = CliRunner().invoke(app, ["config", "accounts", "test", "pt-dgt"])
    assert result.exit_code == 3
    assert "pt-dgt refused the login (HTTP 401): check the account at https://cdd.dgterritorio.gov.pt" in plain(
        result.output)
    assert _states(tmp_path)["pt-dgt"]["text"].startswith("refused (HTTP 401) on ")
    result = CliRunner().invoke(app, ["config", "accounts", "remove", "pt-dgt"])
    assert result.exit_code == 0 and "removed the account of pt-dgt" in result.output
    assert _states(tmp_path)["pt-dgt"]["state"] == "missing"
    result = CliRunner().invoke(app, ["config", "accounts", "test", "pt-dgt"])
    assert result.exit_code == 2 and "No account for pt-dgt: run 0.2 Manage Accounts" in plain(result.output)
    result = CliRunner().invoke(app, ["config", "accounts", "test", "xx-none"])
    assert result.exit_code == 2 and "no provider 'xx-none'" in plain(result.output)


def test_the_old_credentials_keep_working(tmp_path: Path, profile: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = tmp_path / "user" / "credentials.toml"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text(f'[dgt]\nusername = "old@example.org"\npassword = "{CANARY}"\n', encoding="utf-8")
    assert _states(tmp_path)["pt-dgt"]["state"] == "saved"  # listed; imported at its first use
    assert not profile.exists()
    seen: list[str] = []
    monkeypatch.setitem(account_check.LOGINS, "dgt-cdd", lambda s, account, p, t: seen.append(account.secret))
    result = CliRunner().invoke(app, ["config", "accounts", "test", "pt-dgt"])
    assert result.exit_code == 0 and "the old file stays" in plain(result.output) and seen == [CANARY]
    assert CANARY in old.read_text(encoding="utf-8") and CANARY not in profile.read_text(encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "accounts", "remove", "pt-dgt"])
    assert "still holds a password for pt-dgt: remove it there too" in plain(result.output)
    from structure_from_embeddings.base.settings import load_credentials

    assert load_credentials().password == CANARY  # type: ignore[union-attr]  # the research downloads read it


def _scan(folder: Path, *texts: str) -> list[str]:
    """Every file under ``folder`` that holds the canary, in UTF-8 or UTF-16."""
    found = []
    for path in folder.rglob("*"):
        if path.is_file():
            raw = path.read_bytes()
            if any(form in raw for form in (CANARY.encode(), CANARY.encode("utf-16-le"))):
                found.append(str(path))
    return found + [text[:40] for text in texts if CANARY in text]


def test_a_canary_secret_never_appears_in_argv_logs_or_run_folders(tmp_path: Path, profile: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """T4 on the command line: set through SFE_SECRET with a run folder; nothing written holds the secret."""
    run = tmp_path / "accounts_run"
    monkeypatch.setenv("SFE_SECRET", CANARY)
    argv = ["--run-dir", str(run), "--progress", "events", "config", "accounts", "set", "pt-dgt", "--user", "me",
            "--json-out", str(run / "set.json")]
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    listed = CliRunner().invoke(app, ["--run-dir", str(run), "config", "accounts", "list", "--json-out",
                                      str(run / "accounts.json")])
    assert listed.exit_code == 0 and "saved but not tested" in listed.output
    assert (run / "progress.jsonl").is_file() and (run / "set.json").is_file()
    assert _scan(run, result.output, listed.output, " ".join(argv)) == []
    assert _scan(profile.parent) == [] and _scan(tmp_path / "ws") == [] and _scan(tmp_path / "user") == []


def test_config_check_gives_the_state_of_each_account_without_a_request(tmp_path: Path, profile: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.base import machine

    monkeypatch.setattr(machine, "gpu_facts", lambda: {"torch": None, "cuda": False, "gpu": None, "memory_gb": None})
    out = tmp_path / "status.json"
    assert CliRunner().invoke(app, ["config", "check", "--json-out", str(out)]).exit_code == 0
    rows = {row["name"]: row for row in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert rows["Account pt-dgt"]["state"] == "warning" and "Save and test" in rows["Account pt-dgt"]["fix"]
    assert not any(name.startswith("Account es-") for name in rows)  # direct providers need none
    store = accounts_module.Accounts()
    store.set("pt-dgt", "me", CANARY)
    store.record("pt-dgt", "accepted")
    assert CliRunner().invoke(app, ["config", "check", "--json-out", str(out)]).exit_code == 0
    rows = {row["name"]: row for row in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert rows["Account pt-dgt"]["state"] == "ok" and rows["Account pt-dgt"]["value"].startswith("accepted on ")
    assert CANARY not in out.read_text(encoding="utf-8")


class _Head(http.server.BaseHTTPRequestHandler):
    def do_HEAD(self) -> None:  # noqa: N802 - the http.server name
        self.send_response(int(self.path.strip("/")))
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        return


def test_one_head_per_provider_index() -> None:
    from structure_from_embeddings.catalog import reach
    from structure_from_embeddings.catalog.providers import load_providers

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Head)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert reach.probe(base + "/200")[0] == "ok"
        assert reach.probe(base + "/401") [0] == "ok" and "reached" in reach.probe(base + "/405")[1]
        assert reach.probe(base + "/407") == ("warning", "answered HTTP 407")
        assert reach.probe(base + "/503") == ("warning", "answered HTTP 503")
    finally:
        server.shutdown()
        server.server_close()
    endpoints = dict(reach.provider_endpoints(load_providers()))  # what each probe would ask for: no request
    assert endpoints["pt-dgt"] == "https://cdd.dgterritorio.gov.pt/dgt-be/v1/search"
    assert endpoints["es-castilla-leon"].startswith("https://ss3.scayle.es/")
    assert endpoints["es-navarra"].startswith("https://filescartografia.navarra.es/") and endpoints[
        "es-navarra"].endswith(".laz")


def test_an_ftp_index_is_reached_and_tested_with_one_size_and_no_transfer(
        tmp_path: Path, profile: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """es-euskadi serves its tiles by FTP: the online check and the account test ask one SIZE, no RETR."""
    from structure_from_embeddings.catalog import reach
    from structure_from_embeddings.catalog.account_check import known_url
    from structure_from_embeddings.cli.config_commands import _provider_reach_rows

    from ..catalog.ftp_server import serving_ftp

    with serving_ftp({"4850-47980.laz": b"x" * 1000}) as ftp:
        assert reach.probe(ftp.url("full/4850-47980.laz"))[1].startswith("FTP 213 in ")
        assert reach.probe(ftp.url("full/4850-47985.laz")) == ("warning", "answered FTP 550")
        raw = yaml.safe_load((shipped_folder() / "es-euskadi.yaml").read_text(encoding="utf-8"))
        folder = tmp_path / "ws" / "providers"
        folder.mkdir(parents=True)
        (folder / "list.txt").write_text(ftp.url("full/4850-47980.laz") + "\n", encoding="utf-8")
        raw.update(replaces="es-euskadi", coverage=str(shipped_folder() / raw["coverage"]),
                   surveys=[{"id": "2017", "years": [2017, 2017], "index": {"kind": "file", "url": "list.txt"}}])
        (folder / "es-euskadi.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
        tested = CliRunner().invoke(app, ["config", "accounts", "test", "es-euskadi"])
        assert tested.exit_code == 0, tested.output
        assert "es-euskadi: accepted (FTP 213 on 4850-47980.laz)" in tested.output
        monkeypatch.setattr(reach, "provider_endpoints", lambda providers: [  # no request to another provider
            (p.id, known_url(p)) for p in providers if p.id == "es-euskadi"])
        (row,) = _provider_reach_rows(tmp_path / "ws")
        assert (row.name, row.state) == ("Reach es-euskadi", "ok") and row.value.startswith("FTP 213 in ")
        assert not [command for command in ftp.commands if command.startswith("RETR")]


def test_an_answer_without_a_status_is_an_answer() -> None:
    """urllib's FTP handler answers with no status code: the probe of 0.1 Test connections took it for an error."""
    import email.message
    import io
    import urllib.response

    from structure_from_embeddings.catalog import reach

    def opener(request: Any, timeout: float) -> Any:
        return urllib.response.addinfourl(io.BytesIO(b""), email.message.Message(), request.full_url)

    assert reach.probe("http://index.example/tiles.txt", opener=opener)[0] == "ok"
    assert reach.reach("http://source.example/", opener=opener)[0] == "ok"


# ---------------------------------------------------------------------- sfe data providers fetch


def _entry(workspace: Path, listing: Path) -> None:
    folder = workspace / "providers"
    folder.mkdir(parents=True, exist_ok=True)
    entry = {
        "schema": 1, "id": "my-lidar", "name": "Test LiDAR on this machine", "country": "ES", "priority": 30,
        "verified": False, "coverage": str(shipped_folder() / "coverage" / "es-navarra.geojson"),
        "access": {"type": "direct", "test": "head"}, "crs": "EPSG:25830", "grid_crs": "EPSG:25830",
        "format": "laz", "classification": {"ground": [2], "exclude": [7, 18]}, "year_from": "survey",
        "surveys": [{"id": "2024", "years": [2024, 2024], "index": {"kind": "file", "url": str(listing)}}],
        "tile": {"size_m": [1000, 1000], "naming": {"pattern": "*[-_]{x:3}[-_]{y:4}[-_]*", "unit_m": 1000,
                                                     "corner": "upper-left"}},
        "limits": {"parallel": 1, "retries": 1, "timeout_s": 30},
        "bytes_per_km2": 1_000_000, "licence": {"name": "test data"},
    }
    (folder / "my-lidar.yaml").write_text(yaml.safe_dump(entry), encoding="utf-8")


def test_tiles_are_fetched_into_the_store_and_a_rerun_downloads_nothing(tmp_path: Path, profile: Path) -> None:
    pytest.importorskip("laspy")
    pytest.importorskip("requests")
    from pyproj import Transformer

    from ..catalog.clouds import write_cloud
    from ..catalog.tile_server import serving

    name = "las_cam_536-4713_2024_NAV.laz"  # upper-left corner 536 km, 4713 km
    cloud = write_cloud(tmp_path / "src" / name, 536_000.0, 4_712_000.0, crs=25830, points=5_000).read_bytes()
    lon, lat = Transformer.from_crs("EPSG:25830", "EPSG:4326", always_xy=True).transform(536_500.0, 4_712_500.0)
    bbox = f"{lon - 0.001!r},{lat - 0.001!r},{lon + 0.001!r},{lat + 0.001!r}"
    with serving({name: cloud}) as server:
        listing = tmp_path / "list.txt"
        listing.write_text(server.url(f"full/{name}") + "\n", encoding="utf-8")
        _entry(tmp_path / "ws", listing)
        command = ["data", "providers", "fetch", "my-lidar", "--bbox", bbox]
        dry = CliRunner().invoke(app, [*command, "--dry-run"])
        assert dry.exit_code == 0 and "1 tiles meet the box; 0.00 GB to download" in dry.output
        assert server.requests == []
        capped = CliRunner().invoke(app, [*command, "--max-download-gb", "0.0001"])
        assert capped.exit_code == 4 and "above the 0.0001 GB budget" in plain(capped.output)
        out = tmp_path / "fetch.json"
        result = CliRunner().invoke(app, [*command, "--json-out", str(out)])
        assert result.exit_code == 0, result.output
        stored = tmp_path / "ws" / "lidar" / "my-lidar" / "2024" / name
        assert stored.read_bytes() == cloud and "1 fetched, 0 already in the store" in result.output
        assert json.loads(out.read_text(encoding="utf-8"))["command"] == "data providers fetch"
        again = CliRunner().invoke(app, command)
        assert again.exit_code == 0 and "0 fetched, 1 already in the store" in again.output
        assert len(server.requests) == 1
        listing.write_text(server.url(f"missing/{name}") + "\n", encoding="utf-8")
        stored.unlink()
        failed = CliRunner().invoke(app, command)
        assert failed.exit_code == 3 and "1 of 1 tiles failed: " + name in plain(failed.output)


def test_the_index_read_of_a_fetch_is_given_the_cancel_check(tmp_path: Path, profile: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    from structure_from_embeddings.base.jobs import Job
    from structure_from_embeddings.catalog import indexes

    seen: dict[str, Any] = {}

    def find_tiles(*args: Any, **kwargs: Any) -> list[Any]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr(indexes, "find_tiles", find_tiles)
    listing = tmp_path / "list.txt"
    listing.write_text("", encoding="utf-8")
    _entry(tmp_path / "ws", listing)
    result = CliRunner().invoke(app, ["data", "providers", "fetch", "my-lidar", "--bbox=-1.66,42.80,-1.64,42.82"])
    assert result.exit_code == 3 and "No tile of my-lidar" in plain(result.output)
    assert isinstance(getattr(seen["check"], "__self__", None), Job) and seen["check"].__name__ == "check"
