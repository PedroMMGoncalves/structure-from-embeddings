"""Layered project settings and credentials.

Precedence for DGT credentials
------------------------------
1. environment variables ``DGT_CDD_USERNAME`` / ``DGT_CDD_PASSWORD``;
2. project-local ``<project>/config/local/credentials.toml`` (gitignored);
3. user config ``%APPDATA%\\structure-from-embeddings\\credentials.toml`` on Windows or
   ``$XDG_CONFIG_HOME/structure-from-embeddings/credentials.toml`` elsewhere.

Settings are merged in the same way: defaults < user ``settings.toml`` <
project-local ``settings.toml``. Environment variables always win for secrets.
Commands read only the ``[paths]`` table, through `load_paths`, when they
run; `load_settings` (settings and credentials together) serves
``sfe config show``. ``sfe config set`` writes the workspace
(``paths.workspace``) and the ``[run]`` table (threads, device, disk reserve,
point-cloud retention) of the user file, keeping its other lines
(`save_run_settings`); `load_run_settings` reads them back.

No credential file is created in the repository by default. `sfe config
init` writes templates to the user or project-local config directory.

The package was called ``fuelgeofm`` before 0.3.0. When the new user
directory and environment variables are absent, the old ones
(``%APPDATA%\\fuelgeofm``, ``FUELGEOFM_*``) are still read, with a
``DeprecationWarning``, so that stored credentials keep working.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError

PROJECT_ENV = "SFE_PROJECT"
CONFIG_DIR_ENV = "SFE_CONFIG_DIR"
DGT_USER_ENV = "DGT_CDD_USERNAME"
DGT_PASS_ENV = "DGT_CDD_PASSWORD"
CONFIG_DIR_NAME = "structure-from-embeddings"
LEGACY_CONFIG_DIR_NAME = "fuelgeofm"
LEGACY_ENV_PREFIX = "FUELGEOFM_"

SETTINGS_TEMPLATE = """# structure-from-embeddings project settings.
# Copy with `sfe config init --scope local` for project-local settings.
# User settings live in %APPDATA%\\structure-from-embeddings\\settings.toml (Windows) or
# ~/.config/structure-from-embeddings/settings.toml.

[paths]
data = "data"
outputs = "outputs"
# Where parallel model fits spill their training tables (several GB at a
# time). Leave unset for the system temporary folder; set it to a large,
# unsynced disk if that folder is small, e.g. temp = "D:/sfe_tmp".
# temp = ""
"""

CREDENTIALS_TEMPLATE = """# structure-from-embeddings credentials. NEVER commit this file.
# Prefer `sfe config init` in the user profile, outside the git checkout.
# Environment variables DGT_CDD_USERNAME / DGT_CDD_PASSWORD override this file.

[dgt]
username = ""
password = ""
"""

_DEFAULT_SETTINGS: dict[str, Any] = {
    "paths": {"data": "data", "outputs": "outputs"},
}


@dataclass(frozen=True)
class LoadedCredentials:
    """Credentials plus the source that provided them."""

    username: str
    password: str = field(repr=False)
    source: str

    def redacted(self) -> dict[str, str]:
        return {"username": self.username, "password": "***", "source": self.source}


@dataclass(frozen=True)
class Settings:
    """Resolved project settings plus the credential source (if any)."""

    project_root: Path
    user_config_dir: Path
    project_config_dir: Path
    values: dict[str, Any]
    credentials: LoadedCredentials | None

    def redacted(self) -> dict[str, Any]:
        return {
            "project_root": str(self.project_root),
            "user_config_dir": str(self.user_config_dir),
            "project_config_dir": str(self.project_config_dir),
            "settings": self.values,
            "credentials": self.credentials.redacted() if self.credentials else None,
        }


@dataclass(frozen=True)
class Paths:
    """The folders a command works in, resolved against one project root."""

    project_root: Path  # SFE_PROJECT (or FUELGEOFM_PROJECT), else the working directory
    data: Path  # paths.data against the project root (default <root>/data)
    outputs: Path  # paths.outputs against the project root (default <root>/outputs)
    temp: str | None  # paths.temp as written, None when unset


def _env(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def env_value(env: Mapping[str, str], name: str) -> str | None:
    """``SFE_*`` variable, or its ``FUELGEOFM_*`` predecessor with a deprecation warning."""
    value = env.get(name)
    if value:
        return value
    legacy = LEGACY_ENV_PREFIX + name.removeprefix("SFE_")
    value = env.get(legacy)
    if value:
        warnings.warn(f"{legacy} is deprecated; set {name} instead", DeprecationWarning, stacklevel=2)
    return value or None


def resolve_project_root(environ: Mapping[str, str] | None = None) -> Path:
    """Project root: ``SFE_PROJECT`` or the current working directory."""
    raw = env_value(_env(environ), PROJECT_ENV) or os.getcwd()
    return Path(raw).expanduser().resolve()


def user_config_dir(environ: Mapping[str, str] | None = None, *, for_writing: bool = False) -> Path:
    """User-level configuration directory (outside the git checkout).

    For reading, the pre-rename directory (``fuelgeofm``) is used when it
    exists and the new one does not; new files are always written to the
    new directory.
    """
    env = _env(environ)
    override = env_value(env, CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = Path(env.get("APPDATA") or env.get("LOCALAPPDATA") or str(Path.home())).expanduser()
    else:
        xdg = env.get("XDG_CONFIG_HOME")
        base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    current, legacy = base / CONFIG_DIR_NAME, base / LEGACY_CONFIG_DIR_NAME
    if not for_writing and not current.exists() and legacy.is_dir():
        warnings.warn(f"reading settings from {legacy}; move them to {current}", DeprecationWarning, stacklevel=2)
        return legacy
    return current


def project_config_dir(root: Path) -> Path:
    """Project-local configuration directory (gitignored)."""
    return (root / "config" / "local").resolve()


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"TOML root must be a table in {path}")
    return data


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        current = out.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            out[key] = _merge(current, value)
        else:
            out[key] = value
    return out


def _file_credentials(path: Path, source: str) -> LoadedCredentials | None:
    data = _read_toml(path).get("dgt", {})
    if not isinstance(data, Mapping):
        return None
    username = data.get("username")
    password = data.get("password")
    if username and password:
        return LoadedCredentials(str(username), str(password), f"{source}:{path}")
    return None


def load_credentials(
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
    required: bool = False,
) -> LoadedCredentials | None:
    """Resolve DGT credentials (environment > project-local > user)."""
    env = _env(environ)
    username = env.get(DGT_USER_ENV)
    password = env.get(DGT_PASS_ENV)
    if username and password:
        return LoadedCredentials(str(username), str(password), "environment")

    root = project_root or resolve_project_root(env)
    candidates = (
        (
            project_config_dir(root) / "credentials.toml",
            "project-local",
        ),
        (
            user_config_dir(env) / "credentials.toml",
            "user",
        ),
    )
    for path, source in candidates:
        loaded = _file_credentials(path, source)
        if loaded is not None:
            return loaded
    if required:
        raise ConfigError(
            "DGT credentials not configured. Run `sfe config init` "
            "(user profile, recommended) or `sfe config init --scope local`, "
            "or set DGT_CDD_USERNAME and DGT_CDD_PASSWORD."
        )
    return None


# the environment variables of an old credentials table, which `load_credentials` reads before the files
LEGACY_ENVIRONMENT = {"dgt": (DGT_USER_ENV, DGT_PASS_ENV)}


def stored_credentials(
    table: str,
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> LoadedCredentials | None:
    """The ``username`` and ``password`` of ``[table]`` in the old credentials files; the environment is not read.

    The project-local file first, then the user's, as `load_credentials`
    reads them; ``source`` names the file. The accounts of the providers
    (``base.accounts``) import an entry from here once.
    """
    env = _env(environ)
    root = project_root or resolve_project_root(env)
    for path in (project_config_dir(root) / "credentials.toml", user_config_dir(env) / "credentials.toml"):
        data = _read_toml(path).get(table, {})
        if isinstance(data, Mapping) and data.get("username") and data.get("password"):
            return LoadedCredentials(str(data["username"]), str(data["password"]), str(path))
    return None


def legacy_environment(table: str, environ: Mapping[str, str] | None = None) -> LoadedCredentials | None:
    """The user and password of an old credentials table from its environment variables (``DGT_CDD_*``), if set."""
    names = LEGACY_ENVIRONMENT.get(table)
    env = _env(environ)
    if names is None or not (env.get(names[0]) and env.get(names[1])):
        return None
    return LoadedCredentials(str(env[names[0]]), str(env[names[1]]), f"environment ({names[0]})")


def _settings_values(root: Path, user_dir: Path, local_dir: Path) -> dict[str, Any]:
    """Defaults < user < project-local ``settings.toml``; ``paths.data`` and ``paths.outputs`` against ``root``."""
    values = _merge(_DEFAULT_SETTINGS, _read_toml(user_dir / "settings.toml"))
    values = _merge(values, _read_toml(local_dir / "settings.toml"))
    paths = dict(values.get("paths", {}))
    for key, default in (("data", "data"), ("outputs", "outputs")):
        raw = Path(paths.get(key, default)).expanduser()
        paths[key] = str(raw if raw.is_absolute() else (root / raw).resolve())
    values["paths"] = paths
    return values


def load_paths(
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Paths:
    """The ``[paths]`` of the settings, merged as in `load_settings`; no credential file is read."""
    env = _env(environ)
    root = project_root or resolve_project_root(env)
    paths = _settings_values(root, user_config_dir(env), project_config_dir(root))["paths"]
    temp = paths.get("temp")
    return Paths(
        project_root=root,
        data=Path(paths["data"]),
        outputs=Path(paths["outputs"]),
        temp=str(temp) if temp else None,
    )


def load_section(
    name: str,
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """One table of the settings (``[name]``), merged key by key as in `load_settings`; empty when unset.

    No credential file is read. Values come as written: a reader of paths
    resolves them against the project root. A key that is not a table is a
    ConfigError.
    """
    env = _env(environ)
    root = project_root or resolve_project_root(env)
    table = _settings_values(root, user_config_dir(env), project_config_dir(root)).get(name, {})
    if not isinstance(table, Mapping):
        raise ConfigError(f"[{name}] of the settings is not a table")
    return dict(table)


def load_settings(
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load defaults < user settings < project-local settings, plus credentials."""
    env = _env(environ)
    root = project_root or resolve_project_root(env)
    user_dir = user_config_dir(env)
    local_dir = project_config_dir(root)
    values = _settings_values(root, user_dir, local_dir)
    credentials = load_credentials(project_root=root, environ=env)
    return Settings(
        project_root=root,
        user_config_dir=user_dir,
        project_config_dir=local_dir,
        values=values,
        credentials=credentials,
    )


@dataclass(frozen=True)
class RunSettings:
    """What ``sfe config set`` keeps: the workspace (``[paths]``) and the ``[run]`` table.

    ``threads`` is None when no file sets it: the environment's own caps stay.
    """

    workspace: Path | None
    threads: int | None
    device: str
    disk_reserve_gb: float
    keep_point_clouds: bool


DEVICES = ("auto", "cpu", "cuda")
RUN_DEFAULTS: dict[str, Any] = {"device": "auto", "disk_reserve_gb": 20.0, "keep_point_clouds": False}
_TABLE_HEADER = re.compile(r"^\s*\[\s*([A-Za-z0-9_.-]+)\s*\]\s*(#.*)?$")


def load_run_settings(
    *,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> RunSettings:
    """The workspace and ``[run]`` settings, merged as in `load_settings`; a ConfigError for a wrong value."""
    env = _env(environ)
    root = project_root or resolve_project_root(env)
    values = _merge(_read_toml(user_config_dir(env) / "settings.toml"),
                    _read_toml(project_config_dir(root) / "settings.toml"))
    paths = values.get("paths", {}) if isinstance(values.get("paths"), Mapping) else {}
    run = {**RUN_DEFAULTS, **(values.get("run", {}) if isinstance(values.get("run"), Mapping) else {})}
    workspace = paths.get("workspace")
    threads = run.get("threads")
    if threads is not None and (isinstance(threads, bool) or not isinstance(threads, int) or threads < 1):
        raise ConfigError(f"run.threads must be a whole number of 1 or more, not {threads!r}")
    if run["device"] not in DEVICES:
        raise ConfigError(f"run.device must be one of {', '.join(DEVICES)}, not {run['device']!r}")
    reserve = run["disk_reserve_gb"]
    if isinstance(reserve, bool) or not isinstance(reserve, (int, float)) or reserve < 0:
        raise ConfigError(f"run.disk_reserve_gb must be a number of 0 or more, not {reserve!r}")
    if not isinstance(run["keep_point_clouds"], bool):
        raise ConfigError(f"run.keep_point_clouds must be true or false, not {run['keep_point_clouds']!r}")
    if workspace:
        folder = Path(str(workspace)).expanduser()
        workspace = folder if folder.is_absolute() else (root / folder).resolve()
    return RunSettings(workspace or None, threads, str(run["device"]), float(reserve), run["keep_point_clouds"])


def _toml_value(value: object) -> str:
    """A TOML scalar: a literal string when it can be one (Windows paths stay readable), else a basic one."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    text = str(value)
    return f"'{text}'" if "'" not in text and "\n" not in text else json.dumps(text)


def set_toml_value(text: str, table: str, key: str, value: object) -> str:
    """``text`` with ``key = value`` set in ``[table]``; the other lines, comments included, stay as they are."""
    lines = text.splitlines()
    start, end = None, len(lines)
    for index, line in enumerate(lines):
        match = _TABLE_HEADER.match(line)
        if match is None:
            continue
        if start is not None:
            end = index
            break
        if match.group(1) == table:
            start = index
    entry = f"{key} = {_toml_value(value)}"
    if start is None:
        lines += ([""] if lines and lines[-1].strip() else []) + [f"[{table}]", entry]
    else:
        pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
        found = next((i for i in range(start + 1, end) if pattern.match(lines[i])), None)
        if found is not None:
            lines[found] = entry
        else:
            last = max((i for i in range(start + 1, end)
                        if lines[i].strip() and not lines[i].lstrip().startswith("#")), default=start)
            lines.insert(last + 1, entry)
    return "\n".join(lines) + "\n"


def save_run_settings(changes: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> Path:
    """Write ``changes`` (``workspace``, ``threads``, ``device``, ``disk_reserve_gb``, ``keep_point_clouds``)
    into the user ``settings.toml``, keeping its other lines; returns the file.

    The file is checked to read back with the new values before it replaces
    the old one (through ``settings.toml.part``).
    """
    path = user_config_dir(_env(environ), for_writing=True) / "settings.toml"
    text = path.read_text(encoding="utf-8") if path.is_file() else "# structure-from-embeddings user settings\n"
    for key, value in changes.items():
        if value is None:
            continue
        table = "paths" if key == "workspace" else "run"
        text = set_toml_value(text, table, key, str(value) if isinstance(value, Path) else value)
    try:
        loaded = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"could not update {path}: {exc}") from exc
    for key, value in changes.items():
        if value is not None:
            got = loaded["paths" if key == "workspace" else "run"][key]
            if got != (str(value) if isinstance(value, Path) else value):
                raise ConfigError(f"could not update {path}: {key} reads back as {got!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def init_config(
    *,
    scope: str = "user",
    project_root: Path | None = None,
    force: bool = False,
) -> list[Path]:
    """Write settings/credentials templates; return the paths considered.

    ``scope='user'`` writes outside the repository (recommended for secrets).
    ``scope='local'`` writes ``<project>/config/local`` (gitignored).
    """
    if scope not in {"user", "local"}:
        raise ConfigError(f"scope must be 'user' or 'local', got {scope!r}")
    root = project_root or resolve_project_root()
    target = user_config_dir(for_writing=True) if scope == "user" else project_config_dir(root)
    target.mkdir(parents=True, exist_ok=True)
    paths = [target / "settings.toml", target / "credentials.toml"]
    for path, content in zip(paths, (SETTINGS_TEMPLATE, CREDENTIALS_TEMPLATE), strict=True):
        if path.exists() and not force:
            continue
        part = path.with_name(path.name + ".part")  # a template is kept once it exists: never half of one
        try:
            part.write_text(content, encoding="utf-8")
            if path.name == "credentials.toml" and os.name != "nt":
                part.chmod(0o600)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    return paths


__all__ = [
    "CONFIG_DIR_ENV",
    "CREDENTIALS_TEMPLATE",
    "DEVICES",
    "DGT_PASS_ENV",
    "DGT_USER_ENV",
    "LEGACY_ENVIRONMENT",
    "LoadedCredentials",
    "PROJECT_ENV",
    "Paths",
    "RUN_DEFAULTS",
    "RunSettings",
    "SETTINGS_TEMPLATE",
    "Settings",
    "env_value",
    "init_config",
    "legacy_environment",
    "load_credentials",
    "load_paths",
    "load_run_settings",
    "load_section",
    "load_settings",
    "project_config_dir",
    "resolve_project_root",
    "save_run_settings",
    "set_toml_value",
    "stored_credentials",
    "user_config_dir",
]
