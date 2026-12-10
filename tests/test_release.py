"""The release check of ``scripts/check_release.py`` on small fake distributions."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

import structure_from_embeddings

ROOT = Path(__file__).resolve().parents[1]
VERSION = structure_from_embeddings.__version__
INFO = f"structure_from_embeddings-{VERSION}.dist-info"


def _check():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts" / "check_release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dist(folder: Path, *, version: str = VERSION, wheel_extra: dict[str, bytes] | None = None,
          licences: tuple[str, ...] = ("LICENSE", "NOTICE"), sdist_extra: tuple[str, ...] = ()) -> Path:
    folder.mkdir()
    members = {"structure_from_embeddings/__init__.py": b"", f"{INFO}/METADATA": b"", **(wheel_extra or {})}
    members.update({f"{INFO}/licenses/{name}": b"text" for name in licences})
    with zipfile.ZipFile(folder / f"structure_from_embeddings-{version}-py3-none-any.whl", "w") as wheel:
        for name, data in members.items():
            wheel.writestr(name, data)
    with tarfile.open(folder / f"structure_from_embeddings-{version}.tar.gz", "w:gz") as sdist:
        for name in ("pyproject.toml", "LICENSE", "NOTICE", *sdist_extra):
            info = tarfile.TarInfo(f"structure_from_embeddings-{version}/{name}")
            info.size = 4
            sdist.addfile(info, io.BytesIO(b"text"))
    return folder


def test_a_complete_distribution_passes_with_its_tag(tmp_path: Path) -> None:
    check = _check()
    assert check.problems(_dist(tmp_path / "dist"), tag=f"v{VERSION}") == []
    assert check.problems(tmp_path / "dist", tag=None) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"tag": "v9.9.9"}, "tag v9.9.9"),
        ({"version": "9.9.9"}, "9.9.9"),
        ({"licences": ("LICENSE",)}, "NOTICE"),
        ({"wheel_extra": {"tests/test_x.py": b""}}, "tests/test_x.py"),
        ({"wheel_extra": {"structure_from_embeddings/big.bin": b"0" * (6 * 2**20)}}, "MB"),
        ({"sdist_extra": ("outputs/egu2027/poster.pptx",)}, "outputs/egu2027/poster.pptx"),
    ],
)
def test_each_fault_of_a_distribution_is_named(tmp_path: Path, change: dict, expected: str) -> None:
    check = _check()
    tag = change.pop("tag", f"v{VERSION}")
    found = check.problems(_dist(tmp_path / "dist", **change), tag=tag)
    assert found and any(expected in problem for problem in found), found


def test_a_folder_without_one_wheel_and_one_sdist_is_refused(tmp_path: Path) -> None:
    (tmp_path / "dist").mkdir()
    found = _check().problems(tmp_path / "dist", tag=None)
    assert any("one wheel" in problem for problem in found)


def test_the_citation_carries_the_package_version() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert str(citation["version"]) == VERSION
    assert {"cff-version", "message", "title", "authors", "license", "repository-code"} <= citation.keys()


def test_the_release_workflow_builds_checks_installs_and_tests_the_wheel() -> None:
    data = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    on = data.get("on", data.get(True))
    assert on["push"]["tags"] == ["v*"]
    steps = data["jobs"]["release"]["steps"]
    runs = "\n".join(str(step.get("run", "")) for step in steps)
    assert "python -m build" in runs
    assert "scripts/check_release.py" in runs and "--tag" in runs
    assert "pip install" in runs and ".whl" in runs and "-e " not in runs
    assert "sfe --help" in runs and "sfe config init" in runs
    assert 'pytest -q -m "not integration"' in runs
    assert "site-packages" in runs  # the tests import the installed package, not the source tree
    assert "gh release create" in runs
