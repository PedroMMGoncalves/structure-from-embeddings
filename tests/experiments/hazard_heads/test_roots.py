"""The roots of the battery: from the options, else from [hazard_heads] of the settings, else the defaults."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from structure_from_embeddings.base.errors import ConfigError, DataError
from structure_from_embeddings.data.landscapes import Landscape
from structure_from_embeddings.experiments.hazard_heads.roots import (
    base_file,
    base_folders,
    resolve_roots,
)


def _settings(tmp_path: Path, text: str) -> dict[str, str]:
    user = tmp_path / "user"
    user.mkdir(exist_ok=True)
    (user / "settings.toml").write_text(text, encoding="utf-8")
    return {"SFE_CONFIG_DIR": str(user)}


def test_roots_come_from_the_settings_and_the_options_replace_them(tmp_path: Path) -> None:
    for name in ("one", "two", "ref", "yearly", "other"):
        (tmp_path / name).mkdir()
    env = _settings(tmp_path, '[hazard_heads]\ndata_roots = ["one", "two"]\nreference_root = "ref"\n'
                              'yearly_root = "yearly"\n')
    roots = resolve_roots(project_root=tmp_path, environ=env)
    assert roots.data == ((tmp_path / "one").resolve(), (tmp_path / "two").resolve())
    assert roots.reference == (tmp_path / "ref").resolve()
    assert roots.require_yearly() == ((tmp_path / "yearly").resolve(),)
    given = resolve_roots([tmp_path / "other"], yearly=[tmp_path / "one", tmp_path / "two"], project_root=tmp_path,
                          environ=env)
    assert given.data == (tmp_path / "other",)
    assert (given.reference, given.yearly) == ((tmp_path / "ref").resolve(), (tmp_path / "one", tmp_path / "two"))
    (tmp_path / "two" / "t001").mkdir()
    assert given.yearly_folder("t001") == tmp_path / "two" / "t001"  # the first yearly root that holds it
    assert given.yearly_folder("p001") == tmp_path / "one" / "p001"


def test_several_reference_roots_are_searched_for_each_side_table(tmp_path: Path) -> None:
    for name in ("panel", "reserve", "targeted"):
        (tmp_path / name).mkdir()
    env = _settings(tmp_path, '[hazard_heads]\ndata_roots = ["panel", "reserve", "targeted"]\n'
                              'reference_root = ["panel", "reserve", "targeted"]\n')
    roots = resolve_roots(project_root=tmp_path, environ=env)
    panel, reserve, targeted = ((tmp_path / n).resolve() for n in ("panel", "reserve", "targeted"))
    assert (roots.reference, roots.more_reference) == (panel, (reserve, targeted))
    (reserve / "p001").mkdir()
    (reserve / "p001" / "burned_40m.csv").write_text("cell_id\n", encoding="utf-8")
    assert roots.side("p001", "burned_40m.csv") == reserve / "p001" / "burned_40m.csv"  # where it is
    assert roots.side("t001", "burned_40m.csv") == panel / "t001" / "burned_40m.csv"  # none: the first root
    assert roots.first(lambda r: (r / "p001").is_dir(), reference_first=True) == reserve
    with pytest.raises(ConfigError, match=r"reference root .*gone does not exist"):
        resolve_roots(project_root=tmp_path, environ=_settings(
            tmp_path, '[hazard_heads]\ndata_roots = ["panel"]\nreference_root = ["panel", "gone"]\n'))


def test_without_settings_the_data_root_is_paths_data_and_no_yearly_root(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    roots = resolve_roots(project_root=tmp_path, environ=_settings(tmp_path, ""))
    assert roots.data == ((tmp_path / "data").resolve(),)
    assert roots.reference == roots.data[0]
    assert roots.yearly == ()
    with pytest.raises(ConfigError, match="yearly_root"):
        roots.require_yearly()


def test_a_root_that_does_not_exist_is_named(tmp_path: Path) -> None:
    (tmp_path / "one").mkdir()
    env = _settings(tmp_path, '[hazard_heads]\ndata_roots = ["one", "gone"]\n')
    with pytest.raises(ConfigError, match=r"data root .*gone does not exist"):
        resolve_roots(project_root=tmp_path, environ=env)
    with pytest.raises(ConfigError, match=r"yearly root .*nowhere does not exist"):
        resolve_roots([tmp_path / "one"], yearly=[tmp_path / "nowhere"], project_root=tmp_path, environ=env)
    bad = _settings(tmp_path, "[hazard_heads]\ndata_roots = 3\n")
    with pytest.raises(ConfigError, match="data_roots"):
        resolve_roots(project_root=tmp_path, environ=bad)


def test_a_landscape_is_read_from_the_first_root_that_holds_it(tmp_path: Path) -> None:
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    (tmp_path / "two" / "alpha").mkdir()
    (tmp_path / "two" / "alpha" / "table_40m.csv").write_text("cell_id\n", encoding="utf-8")
    roots = resolve_roots([tmp_path / "one", tmp_path / "two"], project_root=tmp_path,
                          environ=_settings(tmp_path, ""))
    alpha = Landscape(name="alpha", label="Alpha", year=2020, bbox=(-8.0, 40.0, -7.9, 40.1))
    assert roots.table_root(alpha) == tmp_path / "two"
    beta = Landscape(name="beta", label="Beta", year=2020, bbox=(-8.0, 40.0, -7.9, 40.1))
    with pytest.raises(DataError, match="beta: no main table"):
        roots.table_root(beta)
    with pytest.raises(DataError, match="no 10 m table"):
        roots.fine_root(alpha)


def test_no_path_of_a_machine_in_the_battery() -> None:
    package = Path(__file__).resolve().parents[3] / "src" / "structure_from_embeddings" / "experiments" / "hazard_heads"
    drive = re.compile(r"\b[A-Za-z]:[/\\]")  # a drive letter and a slash of either kind
    files = sorted([*package.glob("*.py"), *package.glob("*.yaml")])
    assert package / "variants.yaml" in files and package / "roots.py" in files
    found = [f"{path.name}:{number}" for path in files
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if drive.search(line)]
    assert not found, found


def test_extra_folders_of_base_files_come_from_the_settings(tmp_path: Path) -> None:
    (tmp_path / "big").mkdir()
    env = _settings(tmp_path, '[hazard_heads]\nbase_folders = ["big"]\n')
    assert base_folders(project_root=tmp_path, environ=env) == ((tmp_path / "big").resolve(),)
    assert base_folders(project_root=tmp_path, environ=_settings(tmp_path, "")) == ()
    with pytest.raises(ConfigError, match="base folder .*gone does not exist"):
        base_folders(project_root=tmp_path, environ=_settings(tmp_path, '[hazard_heads]\nbase_folders = "gone"\n'))
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "big" / "c_emb.npy").write_bytes(b"x")
    assert base_file(work, "c_emb.npy", [tmp_path / "big"]) == tmp_path / "big" / "c_emb.npy"
    assert base_file(work, "c_ctx.npy", [tmp_path / "big"]) == work / "c_ctx.npy"
