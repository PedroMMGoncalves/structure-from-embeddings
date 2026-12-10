"""The accounts file of the providers (SPEC_v1 5.2, T10): INI round trip, encryption, overrides, legacy, places."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from structure_from_embeddings.base import accounts
from structure_from_embeddings.base.accounts import Accounts, IniText, env_names
from structure_from_embeddings.base.errors import ConfigError

from .fakes import FakeCipher

CANARY = "canary-Pa55word-7f3c"


def _store(tmp_path: Path, **kwargs: object) -> Accounts:
    # the old credentials files of these tests: the user's in tmp/config, the project's in tmp/project
    environ = kwargs.pop("environ", {"SFE_CONFIG_DIR": str(tmp_path / "config"),
                                     "SFE_PROJECT": str(tmp_path / "project")})
    return Accounts(tmp_path / "profile" / "accounts.ini", environ=environ, cipher=FakeCipher(), **kwargs)  # type: ignore[arg-type]


def test_the_ini_keeps_comments_and_other_lines() -> None:
    text = "; my notes\n[other]\n# about other\nx = 1\n\n[pt-dgt]\nuser = old  \n; kept\n"
    ini = IniText(text)
    ini.set("pt-dgt", "user", "new")
    ini.set("pt-dgt", "password", "dpapi:abc")
    ini.set("es-x", "user", "u")
    assert ini.sections() == ["other", "pt-dgt", "es-x"]
    assert ini.items("pt-dgt") == {"user": "new", "password": "dpapi:abc"}
    out = ini.text()
    assert out.startswith("; my notes\n[other]\n# about other\nx = 1\n\n[pt-dgt]\nuser = new\n; kept\npassword = ")
    ini.remove("pt-dgt", "password")
    assert ini.drop("es-x") and not ini.drop("es-x")
    assert IniText(ini.text()).items("pt-dgt") == {"user": "new"} and "; kept" in ini.text()


def test_an_account_round_trips_encrypted_with_its_comments(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.path.parent.mkdir(parents=True)
    store.path.write_text("; my own comment\n[pt-dgt]\n; the old one\nuser = x\ntoken = typed-by-hand\n",
                          encoding="utf-8")
    written = store.set("pt-dgt", "me@example.org", CANARY)
    text = written.read_text(encoding="utf-8")
    assert CANARY not in text and "typed-by-hand" not in text  # the hand-typed token is encrypted now
    assert "; my own comment" in text and "; the old one" in text
    assert text.count("password = dpapi:") == 1 and "token = dpapi:" in text
    found = store.get("pt-dgt")
    assert found is not None and (found.user, found.secret, found.source) == ("me@example.org", CANARY,
                                                                             str(store.path))
    assert found.extra == {"token": "typed-by-hand"}
    assert CANARY not in repr(found) and CANARY not in str(found.redacted())


@pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI")
def test_dpapi_round_trips_and_needs_the_same_entropy() -> None:
    sealed = accounts.Dpapi().protect(CANARY.encode())
    assert CANARY.encode() not in sealed and accounts.Dpapi().unprotect(sealed) == CANARY.encode()
    with pytest.raises(ConfigError, match="could not decrypt"):
        accounts.Dpapi(b"another entropy").unprotect(sealed)


@pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI")
def test_the_default_cipher_is_dpapi_and_the_file_holds_no_clear_secret(tmp_path: Path) -> None:
    store = Accounts(tmp_path / "accounts.ini", environ={})
    store.set("pt-dgt", "me", CANARY)
    raw = store.path.read_bytes()
    assert CANARY.encode() not in raw and CANARY.encode("utf-16-le") not in raw
    assert Accounts(tmp_path / "accounts.ini", environ={}).get("pt-dgt").secret == CANARY  # type: ignore[union-attr]


def test_other_systems_are_refused_with_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accounts, "WINDOWS", False)
    store = Accounts(tmp_path / "accounts.ini", environ={})
    with pytest.raises(ConfigError, match=r"Windows DPAPI.*SFE_PT_DGT_USER and SFE_PT_DGT_PASSWORD"):
        store.set("pt-dgt", "me", CANARY)
    assert not store.path.exists()
    environ = {"SFE_PT_DGT_USER": "me", "SFE_PT_DGT_PASSWORD": CANARY}
    assert Accounts(tmp_path / "accounts.ini", environ=environ).get("pt-dgt").secret == CANARY  # type: ignore[union-attr]


def test_the_environment_wins(tmp_path: Path) -> None:
    assert env_names("es-castilla-leon") == ("SFE_ES_CASTILLA_LEON_USER", "SFE_ES_CASTILLA_LEON_PASSWORD")
    _store(tmp_path).set("pt-dgt", "file-user", "file-secret")
    environ = {"SFE_PT_DGT_USER": "env-user", "SFE_PT_DGT_PASSWORD": "env-secret"}
    found = _store(tmp_path, environ=environ).get("pt-dgt")
    assert found is not None and (found.user, found.secret, found.source) == ("env-user", "env-secret", "environment")
    assert _store(tmp_path, environ=environ).state("pt-dgt").source == "environment"
    old = {"DGT_CDD_USERNAME": "old-user", "DGT_CDD_PASSWORD": "old-secret"}  # the old variables, for its table
    found = _store(tmp_path, environ=old).get("pt-dgt", legacy="dgt")
    assert found is not None and (found.user, found.source) == ("old-user", "environment (DGT_CDD_USERNAME)")
    assert _store(tmp_path, environ=old).get("pt-dgt").user == "file-user"  # type: ignore[union-attr]


def test_the_old_credentials_are_imported_once_and_the_old_file_stays(tmp_path: Path) -> None:
    config = tmp_path / "config"
    config.mkdir()
    old = config / "credentials.toml"
    old.write_text(f'[dgt]\nusername = "old@example.org"\npassword = "{CANARY}"\n', encoding="utf-8")
    store = _store(tmp_path)
    assert store.get("pt-dgt") is None  # no table named: nothing imported
    listed = store.state("pt-dgt", legacy="dgt")  # listed as saved; nothing is written before its first use
    assert (listed.state, listed.user) == ("saved", "old@example.org") and "imported at its first use" in str(
        listed.source)
    assert not store.path.exists()
    found = store.get("pt-dgt", legacy="dgt")
    assert found is not None and (found.user, found.secret) == ("old@example.org", CANARY)
    assert found.source == f"imported from {old}" and "the old file stays" in store.notes[0]
    assert CANARY in old.read_text(encoding="utf-8")  # the old file is not touched
    text = store.path.read_text(encoding="utf-8")
    assert CANARY not in text and "[_imported]" in text
    again = _store(tmp_path)
    assert again.get("pt-dgt", legacy="dgt").source == str(again.path)  # type: ignore[union-attr]
    assert again.notes == []
    assert again.remove("pt-dgt") and not again.remove("pt-dgt")
    assert again.get("pt-dgt", legacy="dgt") is None  # a removed account is not imported again


def test_states_and_test_results_never_hold_the_secret(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.state("pt-dgt").state == "missing" and store.states() == []
    store.set("pt-dgt", "me", CANARY)
    assert store.state("pt-dgt").text() == "saved but not tested"
    store.record("pt-dgt", "refused", "HTTP 401")
    state = store.state("pt-dgt")
    assert (state.state, state.detail, state.user) == ("refused", "HTTP 401", "me")
    assert state.text().startswith("refused (HTTP 401) on 20")
    store.record("pt-dgt", "accepted")
    assert store.state("pt-dgt").detail == "" and store.states()[0].state == "accepted"
    store.set("pt-dgt", "me", "another")
    assert store.state("pt-dgt").state == "saved"  # a new secret is untested
    assert all(CANARY not in str(value) for state in store.states() for value in state.as_dict().values())
    with pytest.raises(ConfigError, match="a test result is one of"):
        store.record("pt-dgt", "fine")
    with pytest.raises(ConfigError, match="give the user name and the password"):
        store.set("pt-dgt", " ", CANARY)


def test_a_secret_another_user_encrypted_is_refused_with_the_fix(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.path.parent.mkdir(parents=True)
    store.path.write_text("[pt-dgt]\nuser = me\npassword = dpapi:bm90IG91cnM=\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot be decrypted: save the account again"):
        store.get("pt-dgt")


@pytest.mark.parametrize("place", ["workspace", "repository", "project", "synced", "variable"])
def test_the_file_is_refused_in_the_workspace_a_project_a_repository_or_a_synced_folder(
        tmp_path: Path, place: str) -> None:
    folder = tmp_path / place / "inner"
    folder.mkdir(parents=True)
    environ: dict[str, str] = {}
    workspace = None
    if place == "workspace":
        workspace = tmp_path / place
    elif place == "repository":
        (tmp_path / place / ".git").mkdir()
    elif place == "project":
        (tmp_path / place / "Fire.aprx").write_bytes(b"")
    elif place == "synced":
        environ["OneDrive"] = str(tmp_path / place)
    else:
        environ["SFE_PROJECT"] = str(tmp_path / place)
    store = Accounts(folder / "accounts.ini", environ=environ, cipher=FakeCipher(), workspace=workspace)
    with pytest.raises(ConfigError, match=r"accounts file .* is refused: it lies in .*Keep it in the user profile"):
        store.set("pt-dgt", "me", CANARY)
    with pytest.raises(ConfigError, match="is refused"):
        store.get("pt-dgt")
    assert not (folder / "accounts.ini").exists()


def test_the_default_file_is_in_the_local_profile(tmp_path: Path) -> None:
    assert accounts.accounts_file({"LOCALAPPDATA": str(tmp_path)}) == (
        tmp_path / "structure-from-embeddings" / "accounts.ini")
    assert accounts.accounts_file({"SFE_ACCOUNTS": str(tmp_path / "a.ini"), "LOCALAPPDATA": "x"}) == tmp_path / "a.ini"
