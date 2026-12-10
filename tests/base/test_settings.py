import json
import tomllib
from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.base.settings import (
    SETTINGS_TEMPLATE,
    init_config,
    load_credentials,
    load_paths,
    load_run_settings,
    load_section,
    load_settings,
    resolve_project_root,
    save_run_settings,
    set_toml_value,
    user_config_dir,
)


def _env(user_dir: Path) -> dict[str, str]:
    return {"SFE_CONFIG_DIR": str(user_dir)}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_environment_has_highest_precedence(tmp_path: Path) -> None:
    user = tmp_path / "user"
    _write(
        user / "credentials.toml",
        '[dgt]\nusername = "file-user"\npassword = "file-pass"\n',
    )
    loaded = load_credentials(
        project_root=tmp_path,
        environ={
            **_env(user),
            "DGT_CDD_USERNAME": "env-user",
            "DGT_CDD_PASSWORD": "env-pass",
        },
    )
    assert loaded is not None
    assert loaded.username == "env-user"
    assert loaded.password == "env-pass"
    assert loaded.source == "environment"
    assert "env-pass" not in repr(loaded)


def test_project_local_overrides_user(tmp_path: Path) -> None:
    user = tmp_path / "user"
    _write(
        user / "credentials.toml",
        '[dgt]\nusername = "user"\npassword = "user-pass"\n',
    )
    _write(
        tmp_path / "config" / "local" / "credentials.toml",
        '[dgt]\nusername = "local"\npassword = "local-pass"\n',
    )
    loaded = load_credentials(project_root=tmp_path, environ=_env(user))
    assert loaded is not None
    assert loaded.source.startswith("project-local")
    assert loaded.password == "local-pass"


def test_user_file_used_when_no_local(tmp_path: Path) -> None:
    user = tmp_path / "user"
    _write(
        user / "credentials.toml",
        '[dgt]\nusername = "user"\npassword = "user-pass"\n',
    )
    loaded = load_credentials(project_root=tmp_path, environ=_env(user))
    assert loaded is not None
    assert loaded.source.startswith("user")
    assert loaded.username == "user"


def test_missing_credentials_and_required_message(tmp_path: Path) -> None:
    user = tmp_path / "user"
    assert load_credentials(project_root=tmp_path, environ=_env(user)) is None
    with pytest.raises(ConfigError, match="config init"):
        load_credentials(project_root=tmp_path, environ=_env(user), required=True)


def test_init_local_creates_templates_and_settings_merge(tmp_path: Path) -> None:
    user = tmp_path / "user"
    paths = init_config(scope="local", project_root=tmp_path)
    assert all(path.is_file() for path in paths)
    credentials = tmp_path / "config" / "local" / "credentials.toml"
    assert "[dgt]" in credentials.read_text(encoding="utf-8")

    user_settings = user / "settings.toml"
    _write(user_settings, '[paths]\ntemp = "user_temp"\n')
    local_settings = tmp_path / "config" / "local" / "settings.toml"
    _write(local_settings, '[paths]\ntemp = "local_temp"\n')
    settings = load_settings(project_root=tmp_path, environ=_env(user))
    assert settings.values["paths"]["temp"] == "local_temp"
    assert Path(settings.values["paths"]["data"]) == (tmp_path / "data").resolve()


def test_load_paths_resolves_against_the_project_root_without_reading_credentials(tmp_path: Path) -> None:
    user = tmp_path / "user"
    _write(user / "settings.toml", '[paths]\noutputs = "results"\ntemp = "spill"\n')
    _write(user / "credentials.toml", "not toml [")  # load_settings would stop on it
    elsewhere = (tmp_path / "elsewhere").resolve()
    _write(tmp_path / "config" / "local" / "settings.toml", f'[paths]\ndata = "{elsewhere.as_posix()}"\n')
    paths = load_paths(project_root=tmp_path, environ=_env(user))
    assert paths.project_root == tmp_path
    assert paths.data == elsewhere
    assert paths.outputs == (tmp_path / "results").resolve()
    assert paths.temp == "spill"  # as written, not resolved
    with pytest.raises(ConfigError):
        load_settings(project_root=tmp_path, environ=_env(user))
    bare = tmp_path / "bare"
    default = load_paths(project_root=bare, environ=_env(tmp_path / "nobody"))
    assert (default.data, default.outputs, default.temp) == ((bare / "data").resolve(), (bare / "outputs").resolve(), None)


def test_a_section_is_merged_key_by_key_and_read_as_written(tmp_path: Path) -> None:
    user = tmp_path / "user"
    _write(user / "settings.toml", '[hazard_heads]\ndata_roots = ["a", "b"]\nyearly_root = "y"\n')
    _write(user / "credentials.toml", "not toml [")  # never read
    _write(tmp_path / "config" / "local" / "settings.toml", '[hazard_heads]\nyearly_root = "z"\n')
    table = load_section("hazard_heads", project_root=tmp_path, environ=_env(user))
    assert table == {"data_roots": ["a", "b"], "yearly_root": "z"}
    assert load_section("absent", project_root=tmp_path, environ=_env(user)) == {}
    _write(tmp_path / "config" / "local" / "settings.toml", 'hazard_heads = "flat"\n')
    with pytest.raises(ConfigError, match=r"\[hazard_heads\]"):
        load_section("hazard_heads", project_root=tmp_path, environ=_env(user))


def test_project_root_comes_from_the_environment(tmp_path: Path) -> None:
    assert resolve_project_root({"SFE_PROJECT": str(tmp_path)}) == tmp_path.resolve()
    assert load_paths(environ={"SFE_PROJECT": str(tmp_path), **_env(tmp_path / "u")}).data == (
        tmp_path / "data"
    ).resolve()


def test_the_settings_template_holds_only_paths() -> None:
    import tomllib

    assert set(tomllib.loads(SETTINGS_TEMPLATE)) == {"paths"}


def test_init_does_not_overwrite_without_force(tmp_path: Path) -> None:
    init_config(scope="local", project_root=tmp_path)
    credentials = tmp_path / "config" / "local" / "credentials.toml"
    credentials.write_text("# custom\n[dgt]\nusername='x'\npassword='y'\n", encoding="utf-8")
    init_config(scope="local", project_root=tmp_path)
    assert "custom" in credentials.read_text(encoding="utf-8")
    init_config(scope="local", project_root=tmp_path, force=True)
    assert "custom" not in credentials.read_text(encoding="utf-8")


def test_redacted_settings_hide_password(tmp_path: Path) -> None:
    user = tmp_path / "user"
    _write(
        user / "credentials.toml",
        '[dgt]\nusername = "u"\npassword = "super-secret"\n',
    )
    settings = load_settings(project_root=tmp_path, environ=_env(user))
    payload = json.dumps(settings.redacted())
    assert "super-secret" not in payload
    assert settings.credentials is not None
    assert settings.credentials.redacted()["password"] == "***"


def _base_env(tmp_path: Path) -> dict[str, str]:
    """The base folder is APPDATA on Windows and XDG_CONFIG_HOME elsewhere; set both."""
    return {"APPDATA": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path)}


def test_old_config_dir_is_read_when_new_is_absent(tmp_path: Path) -> None:
    (tmp_path / "fuelgeofm").mkdir()
    with pytest.warns(DeprecationWarning, match="fuelgeofm"):
        found = user_config_dir(_base_env(tmp_path))
    assert found == tmp_path / "fuelgeofm"


def test_new_config_dir_wins_when_both_exist(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    (tmp_path / "fuelgeofm").mkdir()
    (tmp_path / "structure-from-embeddings").mkdir()
    assert user_config_dir(_base_env(tmp_path)) == tmp_path / "structure-from-embeddings"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_new_files_go_to_the_new_config_dir(tmp_path: Path) -> None:
    (tmp_path / "fuelgeofm").mkdir()
    target = user_config_dir(_base_env(tmp_path), for_writing=True)
    assert target == tmp_path / "structure-from-embeddings"


def test_old_environment_variable_is_honoured_with_warning(tmp_path: Path) -> None:
    with pytest.warns(DeprecationWarning, match="FUELGEOFM_CONFIG_DIR"):
        found = user_config_dir({"FUELGEOFM_CONFIG_DIR": str(tmp_path / "old")})
    assert found == (tmp_path / "old").resolve()


def test_old_credentials_are_found_after_the_rename(tmp_path: Path) -> None:
    _write(tmp_path / "fuelgeofm" / "credentials.toml", '[dgt]\nusername = "u"\npassword = "p"\n')
    with pytest.warns(DeprecationWarning):
        loaded = load_credentials(project_root=tmp_path / "project", environ=_base_env(tmp_path))
    assert loaded is not None
    assert loaded.username == "u"


def test_a_toml_value_is_set_and_every_other_line_stays() -> None:
    text = '# notes\n[paths]\ndata = "D:/data"  # kept\n# temp = ""\n\n[run]\nthreads = 4\n'
    once = set_toml_value(text, "run", "threads", 1)
    assert once == '# notes\n[paths]\ndata = "D:/data"  # kept\n# temp = ""\n\n[run]\nthreads = 1\n'
    added = set_toml_value(once, "paths", "workspace", "C:\\Users\\me\\sfe")
    assert added.splitlines()[3] == "workspace = 'C:\\Users\\me\\sfe'"  # after the last key, before the comment
    assert tomllib.loads(added)["paths"] == {"data": "D:/data", "workspace": "C:\\Users\\me\\sfe"}
    new_table = set_toml_value("", "run", "keep_point_clouds", True)
    assert new_table == "[run]\nkeep_point_clouds = true\n"
    quoted = set_toml_value("", "paths", "workspace", "C:/it's here")
    assert tomllib.loads(quoted)["paths"]["workspace"] == "C:/it's here"


def test_run_settings_round_trip_and_wrong_values(tmp_path: Path) -> None:
    env = {"SFE_CONFIG_DIR": str(tmp_path / "user"), "SFE_PROJECT": str(tmp_path)}
    defaults = load_run_settings(environ=env)
    assert (defaults.workspace, defaults.threads, defaults.device, defaults.disk_reserve_gb,
            defaults.keep_point_clouds) == (None, None, "auto", 20.0, False)
    path = save_run_settings({"workspace": tmp_path / "ws", "threads": 3, "device": None}, environ=env)
    saved = load_run_settings(environ=env)
    assert path == tmp_path / "user" / "settings.toml" and saved.workspace == tmp_path / "ws" and saved.threads == 3
    for wrong in ("threads = 0", "device = 'tpu'", "disk_reserve_gb = -1", "keep_point_clouds = 'yes'"):
        path.write_text(f"[run]\n{wrong}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="run\\."):
            load_run_settings(environ=env)
