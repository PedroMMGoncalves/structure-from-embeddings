import json
import json.decoder
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from structure_from_embeddings.base.errors import ConfigError, MissingDependencyError
from structure_from_embeddings.base.optional import require
from structure_from_embeddings.catalog import height_map, http, sentinel2, tile_index
from structure_from_embeddings.catalog.dgt_client import DgtCddClient
from structure_from_embeddings.figures import style
from structure_from_embeddings.methods import netmodel


def test_require_returns_the_module_or_submodule() -> None:
    assert require("json", extra="x", feature="y") is json
    assert require("json.decoder", extra="x", feature="y") is json.decoder


def test_require_names_the_package_and_the_extra_that_installs_it() -> None:
    with pytest.raises(MissingDependencyError) as raised:
        require("sfe_not_a_package.warp", extra="geo", feature="the thing")
    error = raised.value
    assert isinstance(error, ConfigError) and error.exit_code == 2
    assert str(error) == (
        'the thing needs the optional package sfe_not_a_package: '
        'pip install "structure-from-embeddings[geo]"'
    )
    assert isinstance(error.__cause__, ImportError)


# every optional import routed through require, with the package it needs and the extra
# that installs it; the package is made unimportable, so the test runs whether or not it is installed
SITES: list[tuple[str, str, str, Callable[[Path], Any]]] = [
    ("net model", "torch", "nn", lambda _tmp: netmodel.torch_module()),
    ("neural heads", "torch", "nn", lambda _tmp: netmodel.torch_module("the neural heads")),
    ("figures", "matplotlib", "figures", lambda _tmp: style.pyplot()),
    ("DGT session", "requests", "dgt", lambda _tmp: DgtCddClient().session),
    ("DGT AOI", "geopandas", "geo", lambda tmp: DgtCddClient().download_aoi(tmp / "aoi.gpkg", tmp)),
    ("Sentinel-2 search", "requests", "dgt",
     lambda _tmp: sentinel2.search_sentinel2((-8.1, 40.0, -8.0, 40.1), 2020)),
    ("height map", "requests", "dgt", lambda tmp: height_map.fetch_height_map_tile("N39W009", tmp)),
    ("served folders", "requests", "dgt", lambda _tmp: http.head_ok("https://example.org/a/t.laz")),
    ("tile index", "requests", "dgt", lambda _tmp: tile_index.read_index("https://example.org/i.txt")),
    ("tile download", "requests", "dgt",
     lambda tmp: tile_index.download_tiles(["https://example.org/t.laz"], tmp)),
]


@pytest.mark.parametrize(("package", "extra", "call"), [site[1:] for site in SITES],
                         ids=[site[0] for site in SITES])
def test_optional_imports_report_the_extra_that_installs_them(
    package: str, extra: str, call: Callable[[Path], Any], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, package, None)  # import of it raises ImportError
    with pytest.raises(MissingDependencyError) as raised:
        call(tmp_path)
    assert raised.value.module == package
    assert f'pip install "structure-from-embeddings[{extra}]"' in str(raised.value)
    assert raised.value.exit_code == 2
