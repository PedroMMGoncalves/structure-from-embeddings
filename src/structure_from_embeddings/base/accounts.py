"""Accounts of the LiDAR providers (SPEC_v1 5.2): one credential per provider, encrypted in the user profile.

The file is ``%LOCALAPPDATA%\\structure-from-embeddings\\accounts.ini``
(``SFE_ACCOUNTS`` overrides it): one section per account, named by the
account id of the provider entry (``access.account``, else the provider id),
with ``user = ...`` and ``password = dpapi:<base64>``. Other secret fields
(``token``, ``key``) are encrypted too, and comments and other lines stay
when the file is written. A test of the account records its result, detail
and date beside it (``result``, ``detail``, ``tested``), never the secret.

The encryption is Windows DPAPI in current-user scope, through ctypes
``CryptProtectData`` with a fixed application entropy: only the same Windows
user on the same machine reads the secrets back. Other systems have no DPAPI,
and the file is refused there with what to do instead: the environment
variables below carry the account.

The environment wins: ``SFE_<ID>_USER`` and ``SFE_<ID>_PASSWORD`` (the id in
upper case, ``-`` as ``_``). An entry that names a table of the old
``credentials.toml`` (``access.legacy``) also takes that table's environment
variables, and on the first read of an account the file does not hold, the
table is imported and encrypted, once; the old file stays, and a note says
so. The file is refused when it lies under the workspace, an ArcGIS project
folder, a git repository or a synced folder.
"""

from __future__ import annotations

import base64
import ctypes
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from .errors import ConfigError
from .manifest import utc_now

ACCOUNTS_ENV = "SFE_ACCOUNTS"
SECRET_ENV = "SFE_SECRET"  # the secret of `sfe config accounts set`, as the toolbox passes it to the child
APP_FOLDER = "structure-from-embeddings"
FILE_NAME = "accounts.ini"
ENCRYPTED = "dpapi:"
ENTROPY = b"structure-from-embeddings accounts 1"  # the fixed application entropy of every secret
SECRET_KEYS = ("password", "token", "key")
RESULT_KEYS = ("result", "detail", "tested")
ACCOUNT_STATES = ("missing", "saved", "accepted", "refused", "unreachable")
LEGACY_SECTION = "_imported"  # the old tables already imported (never an account id: ids start with a letter)
HEADER = ("; structure-from-embeddings: the accounts of the LiDAR providers, one section each.\n"
          "; Secrets are encrypted for this Windows user (DPAPI); edit them with 0.2 Manage Accounts or\n"
          "; `sfe config accounts set`. SFE_<ID>_USER and SFE_<ID>_PASSWORD override a section.\n")
NO_DPAPI = ("the accounts file is encrypted with Windows DPAPI, which this system does not have: give the "
            "account in the environment instead ({user} and {password})")
_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(?:[;#].*)?$")
_ENTRY = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*[=:]\s*(.*?)\s*$")
_COMMENT = (";", "#")
WINDOWS = os.name == "nt"  # DPAPI exists only there


@dataclass(frozen=True)
class Account:
    """One provider account: its id and user, where it came from, and its secret (never in ``repr``)."""

    id: str
    user: str
    source: str  # "environment", "environment (<variable>)", the accounts file, or "imported from <file>"
    secret: str = field(repr=False)
    extra: Mapping[str, str] = field(default_factory=dict, repr=False)  # the other secret fields (token, key)

    def redacted(self) -> dict[str, str]:
        return {"id": self.id, "user": self.user, "source": self.source, "secret": "***"}


@dataclass(frozen=True)
class State:
    """What is known of an account, without its secret: missing, saved, or the result of its last test."""

    id: str
    state: str
    user: str | None = None
    source: str | None = None
    detail: str = ""
    tested: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return asdict(self)

    def text(self) -> str:
        """``saved but not tested``, ``refused (HTTP 401) on 2026-11-24``, ..."""
        if self.state == "missing":
            return "missing"
        if self.state == "saved":
            return "saved but not tested"
        detail = f" ({self.detail})" if self.detail else ""
        return f"{self.state}{detail}" + (f" on {self.tested[:10]}" if self.tested else "")


class Cipher(Protocol):
    """What encrypts the secrets of the file (Windows DPAPI; a stand-in in the tests)."""

    def protect(self, data: bytes) -> bytes: ...

    def unprotect(self, data: bytes) -> bytes: ...


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_ulong), ("pbData", ctypes.POINTER(ctypes.c_char))]


class Dpapi:
    """Windows DPAPI in current-user scope (``CryptProtectData``), with the package's fixed entropy."""

    UI_FORBIDDEN = 0x01  # CRYPTPROTECT_UI_FORBIDDEN: never a prompt

    def __init__(self, entropy: bytes = ENTROPY, *, user: str = "SFE_<ID>_USER",
                 password: str = "SFE_<ID>_PASSWORD") -> None:
        if not WINDOWS:
            raise ConfigError(NO_DPAPI.format(user=user, password=password))
        self.entropy = entropy

    def protect(self, data: bytes) -> bytes:
        return self._call("CryptProtectData", data)

    def unprotect(self, data: bytes) -> bytes:
        return self._call("CryptUnprotectData", data)

    def _call(self, name: str, data: bytes) -> bytes:
        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined,unused-ignore]
        source, entropy = ctypes.create_string_buffer(data, len(data)), ctypes.create_string_buffer(
            self.entropy, len(self.entropy))
        blob_in = _Blob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_char)))
        blob_entropy = _Blob(len(self.entropy), ctypes.cast(entropy, ctypes.POINTER(ctypes.c_char)))
        blob_out = _Blob()
        if not getattr(crypt32, name)(ctypes.byref(blob_in), None, ctypes.byref(blob_entropy), None, None,
                                      self.UI_FORBIDDEN, ctypes.byref(blob_out)):
            code = ctypes.get_last_error()  # type: ignore[attr-defined,unused-ignore]
            raise ConfigError(f"Windows could not {'encrypt' if name == 'CryptProtectData' else 'decrypt'} the "
                              f"secret (error {code}): save the account again with this Windows user")
        try:
            return ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            kernel32.LocalFree(blob_out.pbData)


class IniText:
    """An INI file kept as its lines: values read and set by section and key; comments and other lines stay."""

    def __init__(self, text: str = "") -> None:
        self.lines = text.splitlines()

    def _span(self, section: str) -> tuple[int, int] | None:
        start = None
        for index, line in enumerate(self.lines):
            match = _SECTION.match(line)
            if match is None:
                continue
            if start is not None:
                return start, index
            if match.group(1).strip() == section:
                start = index
        return None if start is None else (start, len(self.lines))

    def sections(self) -> list[str]:
        return [m.group(1).strip() for line in self.lines if (m := _SECTION.match(line))]

    def items(self, section: str) -> dict[str, str]:
        span = self._span(section)
        found: dict[str, str] = {}
        for line in self.lines[span[0] + 1:span[1]] if span else []:
            match = None if line.lstrip().startswith(_COMMENT) else _ENTRY.match(line)
            if match:
                found[match.group(1).lower()] = match.group(2)
        return found

    def set(self, section: str, key: str, value: str) -> None:
        entry = f"{key} = {value}"
        span = self._span(section)
        if span is None:
            self.lines += ([""] if self.lines and self.lines[-1].strip() else []) + [f"[{section}]", entry]
            return
        start, end = span
        for index in range(start + 1, end):
            match = None if self.lines[index].lstrip().startswith(_COMMENT) else _ENTRY.match(self.lines[index])
            if match and match.group(1).lower() == key:
                self.lines[index] = entry
                return
        last = max((i for i in range(start + 1, end) if self.lines[i].strip()), default=start)
        self.lines.insert(last + 1, entry)

    def remove(self, section: str, key: str) -> None:
        span = self._span(section)
        if span is not None:
            self.lines = [line for index, line in enumerate(self.lines) if not (
                span[0] < index < span[1] and not line.lstrip().startswith(_COMMENT)
                and (m := _ENTRY.match(line)) and m.group(1).lower() == key)]

    def drop(self, section: str) -> bool:
        """Remove a section with its lines; False when there is none."""
        span = self._span(section)
        if span is None:
            return False
        del self.lines[span[0]:span[1]]
        return True

    def text(self) -> str:
        return "\n".join(self.lines).rstrip("\n") + "\n"


def accounts_file(environ: Mapping[str, str] | None = None) -> Path:
    """``SFE_ACCOUNTS``, else ``%LOCALAPPDATA%\\structure-from-embeddings\\accounts.ini`` (the home folder elsewhere)."""
    env = os.environ if environ is None else environ
    if env.get(ACCOUNTS_ENV):
        return Path(env[ACCOUNTS_ENV]).expanduser()
    base = env.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_FOLDER / FILE_NAME


def env_names(account: str) -> tuple[str, str]:
    """``SFE_<ID>_USER`` and ``SFE_<ID>_PASSWORD`` of an account id (upper case, ``-`` as ``_``)."""
    stem = "SFE_" + re.sub(r"[^A-Z0-9]", "_", account.upper())
    return f"{stem}_USER", f"{stem}_PASSWORD"


def _aprx_in(folder: Path) -> bool:
    try:
        return any(path.suffix.lower() == ".aprx" for path in folder.iterdir())
    except OSError:
        return False


def location_problem(path: Path, *, workspace: Path | None = None,
                     environ: Mapping[str, str] | None = None) -> str | None:
    """Why the accounts file may not lie at ``path`` (the workspace, a project, a repository, a synced folder)."""
    from .machine import synced  # noqa: PLC0415

    env = os.environ if environ is None else environ
    resolved = path.expanduser().resolve()
    project = env.get("SFE_PROJECT")
    for folder, what in ((workspace, "the workspace"), (Path(project) if project else None, "the project folder")):
        if folder is not None and resolved.is_relative_to(Path(folder).expanduser().resolve()):
            return f"it lies in {what} {folder}"
    for parent in resolved.parents:
        if (parent / ".git").exists():
            return f"it lies in the git repository {parent}"
        if _aprx_in(parent):
            return f"it lies in the ArcGIS project folder {parent}"
    if synced(resolved, env):
        return "it lies in a synced folder"
    return None


class Accounts:
    """The accounts file of this user, read and written as SPEC_v1 5.2 says.

    ``cipher`` is Windows DPAPI unless given (a stand-in in the tests);
    ``workspace`` is refused as a place for the file; ``legacy`` reads a
    table of the old credentials files (``base.settings.stored_credentials``
    unless given). ``notes`` collects what a reader should be told, such as an
    import from the old file.
    """

    def __init__(self, path: str | Path | None = None, *, environ: Mapping[str, str] | None = None,
                 cipher: Cipher | None = None, workspace: Path | None = None,
                 legacy: Callable[[str], tuple[str, str, str] | None] | None = None) -> None:
        self.environ = os.environ if environ is None else environ
        self.path = Path(path) if path is not None else accounts_file(self.environ)
        self.workspace = workspace
        self._cipher = cipher
        self._legacy = legacy or self._stored
        self.notes: list[str] = []

    # ------------------------------------------------------------------ the file

    def _stored(self, table: str) -> tuple[str, str, str] | None:
        from .settings import stored_credentials  # noqa: PLC0415

        found = stored_credentials(table, environ=self.environ)
        return None if found is None else (found.username, found.password, found.source)

    def _checked(self) -> Path:
        problem = location_problem(self.path, workspace=self.workspace, environ=self.environ)
        if problem:
            raise ConfigError(f"the accounts file {self.path} is refused: {problem}. Keep it in the user profile: "
                              f"unset {ACCOUNTS_ENV}, or point it outside the workspace, projects, repositories and "
                              "synced folders")
        return self.path

    def _read(self) -> IniText:
        path = self._checked()
        try:
            return IniText(path.read_text(encoding="utf-8") if path.is_file() else "")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"the accounts file {path} cannot be read: {exc}") from exc

    def _write(self, ini: IniText) -> Path:
        path = self._checked()
        text = ini.text() if ini.lines else ""
        if not text.lstrip().startswith(_COMMENT):
            text = HEADER + text
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        try:
            part.write_text(text, encoding="utf-8")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
        return path

    def cipher(self, account: str = "<ID>") -> Cipher:
        if self._cipher is None:
            user, password = env_names(account)
            self._cipher = Dpapi(user=user, password=password)
        return self._cipher

    def _encrypt(self, account: str, value: str) -> str:
        return ENCRYPTED + base64.b64encode(self.cipher(account).protect(value.encode("utf-8"))).decode("ascii")

    def _decrypt(self, account: str, key: str, value: str) -> str:
        if not value.startswith(ENCRYPTED):
            return value  # typed in by hand: encrypted at the next write
        try:
            return self.cipher(account).unprotect(base64.b64decode(value[len(ENCRYPTED):])).decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ConfigError(f"the {key} of {account} in {self.path} cannot be decrypted: save the account "
                              "again (0.2 Manage Accounts)") from exc

    # ------------------------------------------------------------------ the interface

    def get(self, account: str, *, legacy: str | None = None) -> Account | None:
        """The account: from the environment, the file, or imported from the old table ``legacy``; else None."""
        user_var, password_var = env_names(account)
        if self.environ.get(user_var) and self.environ.get(password_var):
            return Account(account, self.environ[user_var], "environment", self.environ[password_var])
        if legacy:
            from .settings import legacy_environment  # noqa: PLC0415

            old = legacy_environment(legacy, self.environ)
            if old is not None:
                return Account(account, old.username, old.source, old.password)
        ini = self._read()
        items = ini.items(account)
        if items.get("user") and items.get("password"):
            secrets = {key: self._decrypt(account, key, items[key]) for key in SECRET_KEYS if items.get(key)}
            return Account(account, items["user"], str(self.path), secrets.pop("password"), secrets)
        if legacy and legacy not in ini.items(LEGACY_SECTION) and account not in ini.sections():
            found = self._legacy(legacy)
            if found is not None:
                user, secret, origin = found
                self._save(ini, account, user, {"password": secret})
                ini.set(LEGACY_SECTION, legacy, f"{account}, from {origin} on {utc_now()[:10]}")
                self._write(ini)
                self.notes.append(f"the account {account} was imported from the [{legacy}] table of {origin} and "
                                  f"encrypted in {self.path}; the old file stays: remove its password when it is no "
                                  "longer needed")
                return Account(account, user, f"imported from {origin}", secret)
        return None

    def _save(self, ini: IniText, account: str, user: str, secrets: Mapping[str, str]) -> None:
        ini.set(account, "user", user)
        for key, value in secrets.items():
            ini.set(account, key, self._encrypt(account, value))
        for key in RESULT_KEYS:  # a new secret has not been tested
            ini.remove(account, key)

    def set(self, account: str, user: str, secret: str, **extra: str) -> Path:
        """Save the user and secret of an account (``extra``: other secret fields), encrypted; the file it wrote."""
        if not user.strip() or not secret:
            raise ConfigError(f"give the user name and the password of {account}")
        unknown = sorted(set(extra) - set(SECRET_KEYS))
        if unknown:
            raise ConfigError(f"unknown secret fields {', '.join(unknown)}; known: {', '.join(SECRET_KEYS)}")
        ini = self._read()
        typed = {key: value for key, value in ini.items(account).items()
                 if key in SECRET_KEYS and key != "password" and key not in extra and value
                 and not value.startswith(ENCRYPTED)}  # fields typed in by hand are encrypted now
        self._save(ini, account, user.strip(), {"password": secret, **typed, **extra})
        return self._write(ini)

    def remove(self, account: str) -> bool:
        """Remove an account from the file; False when it held none. An old table is not imported again."""
        ini = self._read()
        if not ini.drop(account):
            return False
        self._write(ini)
        return True

    def record(self, account: str, result: str, detail: str = "") -> None:
        """Record the result of a test of the account (accepted, refused or unreachable), never its secret."""
        if result not in ACCOUNT_STATES[2:]:
            raise ConfigError(f"a test result is one of {', '.join(ACCOUNT_STATES[2:])}, not {result!r}")
        ini = self._read()
        ini.set(account, "result", result)
        if detail:
            ini.set(account, "detail", detail.replace("\n", " "))
        else:
            ini.remove(account, "detail")
        ini.set(account, "tested", utc_now())
        self._write(ini)

    def state(self, account: str, *, legacy: str | None = None) -> State:
        """The state of one account, read without decrypting or writing anything.

        An account that the old table ``legacy`` holds, not imported yet, is
        saved: `get` imports it at its first use.
        """
        user_var, password_var = env_names(account)
        ini = self._read()
        items = ini.items(account)
        if self.environ.get(user_var) and self.environ.get(password_var):
            user, source = self.environ[user_var], "environment"
        elif legacy and (old := _legacy_user(legacy, self.environ)) is not None:
            user, source = old
        elif items.get("user") and items.get("password"):
            user, source = items["user"], str(self.path)
        elif legacy and legacy not in ini.items(LEGACY_SECTION) and account not in ini.sections() and (
                found := self._legacy(legacy)) is not None:
            return State(account, "saved", found[0], f"{found[2]} (imported at its first use)")
        else:
            return State(account, "missing")
        result = items.get("result")
        if result not in ACCOUNT_STATES[2:]:
            return State(account, "saved", user, source)
        return State(account, str(result), user, source, items.get("detail", ""), items.get("tested"))

    def states(self, accounts: Iterable[str] | None = None) -> list[State]:
        """The state of each account named, or of every account in the file."""
        wanted = list(accounts) if accounts is not None else [
            name for name in self._read().sections() if name != LEGACY_SECTION]
        return [self.state(name) for name in wanted]


def _legacy_user(table: str, environ: Mapping[str, str]) -> tuple[str, str] | None:
    from .settings import legacy_environment  # noqa: PLC0415

    found = legacy_environment(table, environ)
    return None if found is None else (found.username, found.source)


def get(provider: str, *, legacy: str | None = None) -> Account | None:
    """The account of a provider (SPEC_v1 5.2 ``get``) from the default file and the environment."""
    return Accounts().get(provider, legacy=legacy)


def set_account(provider: str, user: str, secret: str) -> Path:
    """SPEC_v1 5.2 ``set``: save an account, encrypted, in the default file."""
    return Accounts().set(provider, user, secret)


def remove(provider: str) -> bool:
    """SPEC_v1 5.2 ``remove``."""
    return Accounts().remove(provider)


def states(accounts: Iterable[str] | None = None) -> list[State]:
    """SPEC_v1 5.2 ``states``: the state of each account, without a secret."""
    return Accounts().states(accounts)


__all__ = [
    "ACCOUNTS_ENV",
    "APP_FOLDER",
    "ENCRYPTED",
    "ENTROPY",
    "FILE_NAME",
    "LEGACY_SECTION",
    "RESULT_KEYS",
    "SECRET_ENV",
    "SECRET_KEYS",
    "ACCOUNT_STATES",
    "Account",
    "Accounts",
    "Cipher",
    "Dpapi",
    "IniText",
    "State",
    "accounts_file",
    "env_names",
    "get",
    "location_problem",
    "remove",
    "set_account",
    "states",
]
