"""The data commands, run through the CLI: the registry, the table builds and the DGT download."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.catalog.dgt_client import DownloadResult
from structure_from_embeddings.cli import app


def _registry(tmp_path: Path) -> Path:
    path = tmp_path / "landscapes.yaml"
    path.write_text(
        "landscapes:\n"
        "  north: {label: North, year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
        "  centre: {label: Centre, year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        "  south: {label: South, year: 2024, bbox: [-8.1, 38.0, -8.0, 38.1]}\n"
        "  absent: {label: Absent, year: 2024, bbox: [-7.1, 38.0, -7.0, 38.1]}\n",
        encoding="utf-8",
    )
    return path


def test_cli_lists_landscapes_and_build_state(data_root, tmp_path) -> None:
    result = CliRunner().invoke(
        app, ["data", "landscapes", "--registry", str(_registry(tmp_path)), "--data-root", str(data_root)]
    )
    assert result.exit_code == 0, result.output
    lines = {line.split()[0]: line for line in result.output.strip().splitlines()}
    assert "built" in lines["north"] and "not built" not in lines["north"]
    assert "not built" in lines["absent"]


def test_cli_build_skips_a_built_landscape(data_root, tmp_path) -> None:
    """A table whose record names the rules of the package is kept without --force."""
    import shutil

    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    (root / "north" / "targets").mkdir(exist_ok=True)
    (root / "north" / "targets" / "rules.json").write_bytes(
        json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}).encode())
    result = CliRunner().invoke(
        app, ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    )
    assert result.exit_code == 0, result.output
    assert "skipped" in result.output


def test_keep_point_clouds_keeps_the_tiles_of_every_build_and_keep_laz_runs_as_it(tmp_path, monkeypatch) -> None:
    from structure_from_embeddings.data import build as build_module

    kept: list[bool] = []
    roots: list[Path | None] = []
    forced: list[bool] = []

    def build_landscape(landscape, data_root, *, project_root, keep_laz, laz_root, force, log):
        kept.append(keep_laz)
        roots.append(laz_root)
        forced.append(force)

    monkeypatch.setattr(build_module, "build_landscape", build_landscape)
    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(tmp_path / "d")]
    for extra in ([], ["--keep-point-clouds"], ["--no-keep-point-clouds"], ["--keep-laz"]):
        result = CliRunner().invoke(app, [*options, *extra])
        assert result.exit_code == 0, result.output
        assert ("--keep-laz is deprecated; use --keep-point-clouds" in result.output) == (extra == ["--keep-laz"])
    assert kept == [False, True, False, True]
    result = CliRunner().invoke(app, [*options, "--laz-root", str(tmp_path / "laz")])
    assert result.exit_code == 0, result.output
    assert roots == [None, None, None, None, tmp_path / "laz"]  # the DGT point clouds of <laz-root>/<name>
    result = CliRunner().invoke(app, [*options, "--force"])  # review L3: --force reads the point clouds again
    assert result.exit_code == 0, result.output
    assert forced == [False, False, False, False, False, True]


def test_add_landscape_from_a_point_cloud_folder_reads_box_and_crs(tmp_path) -> None:
    laspy = pytest.importorskip("laspy")
    pytest.importorskip("rasterio")
    import pyproj
    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app
    from structure_from_embeddings.data.landscapes import load_registry
    from structure_from_embeddings.lidar.surfaces import point_cloud_extent

    folder = tmp_path / "clouds"
    folder.mkdir()
    # two tiles in UTM zone 28N coordinates; only the first records its CRS
    for name, x0, with_crs in (("a", 280_000.0, True), ("b", 281_000.0, False)):
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.scales = np.array([0.01, 0.01, 0.01])
        header.offsets = np.array([x0, 3_110_000.0, 0.0])
        if with_crs:
            header.add_crs(pyproj.CRS.from_epsg(32628))
        las = laspy.LasData(header)
        las.x = np.array([x0, x0 + 1000.0])
        las.y = np.array([3_110_000.0, 3_111_000.0])
        las.z = np.array([10.0, 20.0])
        las.write(folder / f"{name}.las")
    extent, crs = point_cloud_extent(sorted(folder.glob("*.las")))
    assert extent == (280_000.0, 3_110_000.0, 282_000.0, 3_111_000.0)
    assert crs == "EPSG:32628"

    registry = tmp_path / "landscapes.yaml"
    registry.write_text(
        "landscapes:\n  arga: {year: 2025, bbox: [-8.7, 41.7, -8.6, 41.8]}\n", encoding="utf-8"
    )
    result = CliRunner().invoke(
        app,
        ["data", "add", "gomera", "--year", "2023", "--laz-dir", str(folder), "--test-only",
         "--label", "La Gomera", "--registry", str(registry)],
    )
    assert result.exit_code == 0, result.output
    assert "registered test-only gomera" in result.output
    added = load_registry(registry)["gomera"]
    assert (added.source, added.crs, added.test_only, added.year) == (
        "local", "EPSG:32628", True, 2023,
    )
    assert Path(added.laz_dir) == folder
    west, south, east, north = added.bbox
    assert -17.4 < west < east < -17.1 and 28.0 < south < north < 28.2  # the Canary Islands

    empty = tmp_path / "empty"
    empty.mkdir()
    no_files = CliRunner().invoke(
        app,
        ["data", "add", "x", "--year", "2023", "--laz-dir", str(empty), "--registry", str(registry)],
    )
    assert no_files.exit_code == 3
    no_box = CliRunner().invoke(
        app, ["data", "add", "y", "--year", "2023", "--registry", str(registry)]
    )
    assert no_box.exit_code == 2


def test_a_missing_optional_package_stops_the_command_and_names_its_extra(
    tmp_path, monkeypatch
) -> None:
    pytest.importorskip("rasterio")
    pytest.importorskip("laspy")
    import sys

    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app

    registry = tmp_path / "landscapes.yaml"
    registry.write_text(
        "landscapes:\n  tiny: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n", encoding="utf-8"
    )
    registered = registry.read_text(encoding="utf-8")
    folder = tmp_path / "clouds"
    folder.mkdir()
    # without rasterio the box cannot be read from the files (a bare ImportError, exit 1, before)
    monkeypatch.setitem(sys.modules, "rasterio.warp", None)
    added = CliRunner().invoke(
        app,
        ["data", "add", "x", "--year", "2023", "--laz-dir", str(folder), "--registry", str(registry)],
    )
    assert added.exit_code == 2, added.output
    assert "data add --laz-dir needs the optional package rasterio" in added.output
    assert 'pip install "structure-from-embeddings[geo]"' in added.output
    assert registry.read_text(encoding="utf-8") == registered  # nothing appended

    # without requests a DGT build stops at once with exit 2 (a data error, exit 3, before)
    monkeypatch.setenv("DGT_CDD_USERNAME", "user")
    monkeypatch.setenv("DGT_CDD_PASSWORD", "secret")
    monkeypatch.setitem(sys.modules, "requests", None)
    built = CliRunner().invoke(
        app, ["data", "build", "tiny", "--registry", str(registry), "--data-root", str(tmp_path / "data")]
    )
    assert built.exit_code == 2, built.output
    assert "DGT download needs the optional package requests" in built.output
    assert 'pip install "structure-from-embeddings[dgt]"' in built.output


def test_reference_skips_grids_outside_the_cos_crs(tmp_path, monkeypatch) -> None:
    pytest.importorskip("rasterio")
    from typer.testing import CliRunner

    from structure_from_embeddings.cli import app
    from structure_from_embeddings.data import landcover
    from structure_from_embeddings.geo.rasters import write_raster

    data = tmp_path / "data"
    registry = tmp_path / "landscapes.yaml"
    registry.write_text(
        "landscapes:\n"
        "  pt: {year: 2024, bbox: [-8.1, 40.0, -8.0, 40.1]}\n"
        "  canarias: {year: 2024, bbox: [-17.3, 28.0, -17.2, 28.1], crs: 'EPSG:4083'}\n",
        encoding="utf-8",
    )
    for name, crs in (("pt", "EPSG:3763"), ("canarias", "EPSG:4083")):
        (data / name).mkdir(parents=True)
        (data / name / "table_40m.csv").write_text("cell_id,row,col\n", encoding="utf-8")
        write_raster(np.zeros((20, 20)), data / name / "mdt_2m.tif", left=0.0, top=800.0, crs=crs)
    built: list[str] = []
    monkeypatch.setattr(landcover, "build_reference", lambda directory, _cos: built.append(directory.name))
    options = ["--registry", str(registry), "--data-root", str(data)]
    runner = CliRunner()
    result = runner.invoke(app, ["data", "reference", *options])
    assert result.exit_code == 0, result.output
    assert built == ["pt"]  # the EPSG:4083 grid is skipped without names
    result = runner.invoke(app, ["data", "reference", "canarias", *options])
    assert result.exit_code == 0, result.output
    assert built == ["pt", "canarias"]  # and kept when named


def test_download_dgt_failure_writes_error_manifest(tmp_path: Path, monkeypatch) -> None:
    class FailingClient:
        def __init__(self, **kwargs):
            pass

        def authenticate(self):
            from structure_from_embeddings.base.errors import DataError

            raise DataError("no credentials")

    monkeypatch.setattr("structure_from_embeddings.catalog.dgt_client.DgtCddClient", FailingClient)
    result = CliRunner().invoke(
        app,
        [
            "data",
            "download-dgt",
            "--bbox",
            "-8.5,40.0,-8.4,40.1",
            "--output",
            str(tmp_path / "dgt"),
        ],
    )
    assert result.exit_code == 3, result.stdout  # a data error (exit 2 before the run manifests)
    manifest = json.loads((tmp_path / "dgt" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "error"
    assert manifest["outputs"] == {}
    assert manifest["extra"]["exception_type"] == "DataError"


def test_download_dgt_writes_manifest(tmp_path: Path, monkeypatch) -> None:
    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def authenticate(self):
            return True

        def download(self, bbox, collections, output, **kwargs):
            root = Path(output)
            root.mkdir(parents=True, exist_ok=True)
            (root / "_download.txt").write_text("Area: test\n", encoding="utf-8")
            (root / "tile.tif").write_bytes(b"II*\x00payload")
            return DownloadResult(planned=1, ok=1)

    monkeypatch.setattr("structure_from_embeddings.catalog.dgt_client.DgtCddClient", FakeClient)
    result = CliRunner().invoke(
        app,
        [
            "data",
            "download-dgt",
            "--bbox",
            "-8.5,40.0,-8.4,40.1",
            "--output",
            str(tmp_path / "dgt"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    manifest_path = tmp_path / "dgt" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["command"] == "data download-dgt"
    assert "tile.tif" in manifest["outputs"]
    assert manifest["status"] == "success"


def test_the_embedding_years_as_json(tmp_path: Path) -> None:
    out = tmp_path / "lists" / "years.json"
    result = CliRunner().invoke(app, ["data", "years", "--json-out", str(out)])
    assert result.exit_code == 0 and result.output.split() == [str(y) for y in range(2017, 2026)]
    listed = json.loads(out.read_text(encoding="utf-8"))
    assert listed["items"] == list(range(2017, 2026)) and listed["command"] == "data years"
    assert listed["summary"] == ["9 embedding years, 2017-2025"] and listed["status"] == "success"


def test_the_landscape_list_as_json(tmp_path: Path, data_root: Path) -> None:
    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  north: {year: 2024, bbox: [-8.1, 41.0, -8.0, 41.1]}\n"
                        "  far: {year: 2019, bbox: [-7.1, 41.0, -7.0, 41.1], test_only: true}\n", encoding="utf-8")
    out = tmp_path / "lists" / "landscapes.json"
    result = CliRunner().invoke(app, ["data", "landscapes", "--registry", str(registry), "--data-root",
                                      str(data_root), "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    listed = json.loads(out.read_text(encoding="utf-8"))
    assert [(i["name"], i["built"], i["test_only"]) for i in listed["items"]] == [("north", True, False),
                                                                                  ("far", False, True)]
    assert listed["summary"] == ["2 landscapes, 1 built"]


def test_add_reports_its_own_errors(tmp_path, monkeypatch) -> None:
    """A ValueError raised after --bbox is parsed is not reported as a bad --bbox: it keeps its traceback (exit 1)."""
    from structure_from_embeddings.data import landscapes

    def fails(*args, **kwargs):
        raise ValueError("a defect inside the registry write")

    monkeypatch.setattr(landscapes, "add_landscape", fails)
    result = CliRunner().invoke(app, ["data", "add", "new", "--year", "2024", "--bbox", "-8.1,40.0,-8.0,40.1",
                                      "--registry", str(tmp_path / "landscapes.yaml")])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, ValueError) and "--bbox" not in result.output
    bad = CliRunner().invoke(app, ["data", "add", "new", "--year", "2024", "--bbox", "-8.1,40.0,x,40.1",
                                   "--registry", str(tmp_path / "landscapes.yaml")])
    assert bad.exit_code == 2 and "--bbox is not four numbers" in bad.output


def test_build_rebuilds_a_table_of_an_earlier_rule_and_says_why(data_root, tmp_path, monkeypatch) -> None:
    """Without --force a table is kept only when its record names the rules of the package; a table
    without a record, or with other rules, is built again, and the log says so and why."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    built: list[str] = []
    monkeypatch.setattr(build_module, "build_landscape",
                        lambda landscape, data_root, **kwargs: built.append(landscape.name))
    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    result = CliRunner().invoke(app, options)
    assert result.exit_code == 0, result.output
    assert built == ["north"]
    assert "north: built under an earlier rule (no record of the rules it was built by): building it again" \
        in result.output
    record = root / "north" / "targets" / "rules.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_bytes(json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES - 1}).encode())
    result = CliRunner().invoke(app, options)
    assert built == ["north", "north"]
    assert f"heights and layers by counting rule {COUNT_RULES - 1}, now {COUNT_RULES}" in result.output
    record.write_bytes(json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}).encode())
    result = CliRunner().invoke(app, options)
    assert built == ["north", "north"] and "table exists, skipped" in result.output


def test_data_add_checks_the_clash_against_the_built_grids_of_its_data_root(tmp_path) -> None:
    """Review R8: a registered Portuguese landscape is built on whole tiles, past its box; ``data add``
    refuses a box that meets that built grid when the data root holds it."""
    pytest.importorskip("rasterio")
    from rasterio.warp import transform_bounds

    from structure_from_embeddings.geo.rasters import write_raster

    built = transform_bounds("EPSG:3763", "EPSG:4326", 1.0, 98_001.0, 2_399.0, 98_999.0)
    near = transform_bounds("EPSG:3763", "EPSG:4326", 3_001.0, 98_001.0, 4_199.0, 98_999.0)
    registry = tmp_path / "landscapes.yaml"
    registry.write_text("landscapes:\n  built: {year: 2024, bbox: [" + ", ".join(map(str, built)) + "]}\n",
                        encoding="utf-8")
    root = tmp_path / "data"
    for raster in ("mdt_2m.tif", "mds_2m.tif"):  # whole tiles: 3,000 x 2,000 m
        write_raster(np.zeros((1_000, 1_500), np.float32), root / "built" / raster, left=0.0, top=100_000.0,
                     crs="EPSG:3763")
    add = ["data", "add", "near", "--year", "2024", "--bbox", ",".join(map(str, near)), "--registry", str(registry)]
    refused = CliRunner().invoke(app, [*add, "--data-root", str(root)])
    assert refused.exit_code == 2, refused.output
    assert "overlaps or touches that of registered landscape(s) ['built']" in refused.output
    accepted = CliRunner().invoke(app, [*add, "--data-root", str(tmp_path / "elsewhere")])
    assert accepted.exit_code == 0, accepted.output  # not built there: the grids of the boxes, 600 m apart


def test_a_table_of_an_earlier_rule_is_kept_when_it_is_built_again(data_root, tmp_path, monkeypatch) -> None:
    """Safeguard: a rebuild because of an earlier rule (with or without --force) keeps the earlier table and
    its rule record beside the new one and says where; a forced rebuild of a table of the current rule keeps
    nothing (it can be built again the same)."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    table = root / "north" / "table_40m.csv"
    original = table.read_bytes()

    def rebuild(landscape, data_root, **kwargs):
        table.write_bytes(original + b"\n")  # the new table differs from the kept one
        record = landscape.directory(data_root) / "targets" / "rules.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_bytes(json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}).encode())

    monkeypatch.setattr(build_module, "build_landscape", rebuild)
    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    result = CliRunner().invoke(app, options)
    assert result.exit_code == 0, result.output
    kept = root / "north" / "table_40m_legacy.csv"
    assert kept.read_bytes() == original
    assert f"the earlier table is kept as {kept}" in result.output
    assert json.loads((root / "north" / "table_40m_legacy.rules.json").read_text(encoding="utf-8"))["record"] is None
    forced = CliRunner().invoke(app, [*options, "--force"])  # the current rule now: nothing kept
    assert forced.exit_code == 0 and not (root / "north" / "table_40m_legacy_2.csv").exists()
    record = root / "north" / "targets" / "rules.json"
    record.write_bytes(json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES - 1}).encode())
    again = CliRunner().invoke(app, [*options, "--force"])  # an earlier rule, forced: kept too
    assert again.exit_code == 0
    assert (root / "north" / "table_40m_legacy_2.csv").read_bytes() == original + b"\n"
    assert kept.read_bytes() == original  # the first copy stays


def test_build_without_providers_skips_a_table_the_provider_registry_built(data_root, tmp_path, monkeypatch) -> None:
    """Review R2-1, scenario A: a table vouched for by its build.json (written by `--from-providers`) has no
    targets/rules.json. Plain `data build` keeps it, current or of an earlier grid rule, and says it was built
    from the provider registry; with --force it builds it from its own source and keeps the replaced table
    with its build.json."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.lidar.blocks import GRID_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    shutil.rmtree(root / "north" / "targets", ignore_errors=True)
    record = {"status": "built", "grid_rule": GRID_RULE}
    (root / "north" / "build.json").write_bytes(json.dumps(record).encode())
    built: list[str] = []
    monkeypatch.setattr(build_module, "build_landscape",
                        lambda landscape, data_root, **kwargs: built.append(landscape.name))
    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    result = CliRunner().invoke(app, options)
    assert result.exit_code == 0, result.output
    assert built == [] and not (root / "north" / "table_40m_legacy.csv").exists()
    assert "north: table built from the provider registry, skipped (use --from-providers, or --force to build " \
           "it from its own source)" in result.output
    (root / "north" / "build.json").write_bytes(json.dumps({**record, "grid_rule": "mean-ground/highest-first/1"})
                                                .encode())
    earlier = CliRunner().invoke(app, options)
    assert built == []
    assert (f"north: table built from the provider registry under an earlier grid rule ('mean-ground/highest-first/1'"
            f", now {GRID_RULE!r}), skipped (use --from-providers") in earlier.output
    forced = CliRunner().invoke(app, [*options, "--force"])
    assert forced.exit_code == 0, forced.output
    assert built == ["north"]
    kept = json.loads((root / "north" / "table_40m_legacy.rules.json").read_text(encoding="utf-8"))
    assert kept == {"reason": "a table built from the provider registry, replaced with --force",
                    "record": {**record, "grid_rule": "mean-ground/highest-first/1"}}


def test_a_rebuild_sets_aside_the_side_tables_of_the_table_it_replaces(data_root, tmp_path, monkeypatch) -> None:
    """Review R2-3: the side tables of a table built again hold values of the earlier terrain and cells and
    would be skipped as built. An earlier rule sets aside those that depend on the terrain (the others are
    checked once the new table is written); a table of the provider registry replaced with --force, on another
    grid, sets aside every one. The log names them."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.lidar.blocks import GRID_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    folder = root / "north"
    for name in ("reference_40m.parquet", "baselines_40m.csv"):
        (folder / name).write_bytes(b"cell_id\nnorth:r0:c0\n")
    monkeypatch.setattr(build_module, "build_landscape", lambda landscape, data_root, **kwargs: None)
    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    result = CliRunner().invoke(app, options)  # no record of its rules: an earlier rule of the same build
    assert result.exit_code == 0, result.output
    assert not (folder / "reference_40m.parquet").exists() and (folder / "baselines_40m.csv").is_file()
    assert (folder / "reference_40m_legacy.parquet").read_bytes() == b"cell_id\nnorth:r0:c0\n"
    assert json.loads((folder / "reference_40m_legacy.rules.json").read_text(encoding="utf-8"))["reason"] == (
        "the main table is built again: no record of the rules it was built by")
    assert f"north: side tables of the earlier table set aside: {folder / 'reference_40m_legacy.parquet'}" \
        in result.output
    (folder / "build.json").write_bytes(json.dumps({"status": "built", "grid_rule": GRID_RULE}).encode())
    forced = CliRunner().invoke(app, [*options, "--force"])
    assert forced.exit_code == 0, forced.output
    assert not (folder / "baselines_40m.csv").exists() and (folder / "baselines_40m_legacy.csv").is_file()


def test_a_rebuild_that_fails_keeps_the_earlier_table_once_and_the_rerun_builds_it(data_root, tmp_path,
                                                                                    monkeypatch) -> None:
    """Review R2-11, the safeguard when the rebuild fails: the table of the earlier rule stays where it was
    (it is copied, not moved), the rerun keeps no second copy of it, and the rerun that succeeds replaces it
    while the kept copy and its record stay as they were."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    folder = root / "north"
    original = (folder / "table_40m.csv").read_bytes()
    runs: list[str] = []

    def rebuild(landscape, data_root, **kwargs):
        runs.append(landscape.name)
        if len(runs) == 1:
            raise build_module.DataError("a point cloud failed to download")
        (folder / "table_40m.csv").write_bytes(original + b"\n")
        (folder / "targets").mkdir(exist_ok=True)
        (folder / "targets" / "rules.json").write_bytes(
            json.dumps({"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}).encode())

    monkeypatch.setattr(build_module, "build_landscape", rebuild)
    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    failed = CliRunner().invoke(app, options)
    assert failed.exit_code == 3 and "a point cloud failed to download" in failed.output
    assert (folder / "table_40m.csv").read_bytes() == original  # the earlier table is still the table
    kept = folder / "table_40m_legacy.csv"
    record = (folder / "table_40m_legacy.rules.json").read_bytes()
    assert kept.read_bytes() == original
    rerun = CliRunner().invoke(app, options)
    assert rerun.exit_code == 0, rerun.output
    assert f"the earlier table is kept as {kept}" in rerun.output and runs == ["north", "north"]
    assert not (folder / "table_40m_legacy_2.csv").exists()  # the same table: kept once
    assert kept.read_bytes() == original and (folder / "table_40m_legacy.rules.json").read_bytes() == record
    assert (folder / "table_40m.csv").read_bytes() == original + b"\n"
    assert "table exists, skipped" in CliRunner().invoke(app, options).output


def test_a_table_with_the_records_of_both_builds_is_vouched_for_by_neither(data_root, tmp_path, monkeypatch) -> None:
    """Review R2-1: each build now removes the other's record, but a data root built before holds tables with
    both (scenario A left a build.json beside the rules.json of the table that replaced it). Neither can say
    which build wrote the table: a plain build builds it again, keeping it with both records, as it does a
    table without a record."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.lidar.blocks import GRID_RULE
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    folder = root / "north"
    built, rules = {"status": "built", "grid_rule": GRID_RULE}, {"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}
    (folder / "build.json").write_bytes(json.dumps(built).encode())
    (folder / "targets").mkdir(exist_ok=True)
    (folder / "targets" / "rules.json").write_bytes(json.dumps(rules).encode())
    calls: list[str] = []
    monkeypatch.setattr(build_module, "build_landscape", lambda landscape, data_root, **kwargs: calls.append("x"))
    result = CliRunner().invoke(app, ["data", "build", "north", "--registry", str(_registry(tmp_path)),
                                      "--data-root", str(root)])
    assert result.exit_code == 0, result.output
    assert calls == ["x"]
    why = "the records of both builds (build.json and targets/rules.json): neither vouches for it"
    assert f"north: built under an earlier rule ({why}): building it again" in result.output
    assert json.loads((folder / "table_40m_legacy.rules.json").read_text(encoding="utf-8")) == {
        "reason": why, "record": {"build.json": built, "rules.json": rules}}


def test_the_commands_of_40_m_cells_refuse_a_data_root_of_another_cell_size(data_root, tmp_path) -> None:
    """Issue #93: the side tables, the maps and the tests that need side tables or pairs of flights are made
    on 40 m cells only: given a data root of 10 m tables they stop with a configuration error (exit 2)."""
    from structure_from_embeddings.data.tables import mark_cell_root

    ten = tmp_path / "cells_10m"
    mark_cell_root(ten, 10, products=data_root)
    registry = str(_registry(tmp_path))
    for argv in (["data", "baselines", "north"], ["data", "reference", "north"],
                 ["map", "train", "--output", str(tmp_path / "model")]):
        result = CliRunner().invoke(app, [*argv, "--registry", registry, "--data-root", str(ten)])
        assert result.exit_code == 2, (argv, result.output)
        assert "on 40 m cells only" in result.output and "holds 10 m cells" in result.output, argv
    from structure_from_embeddings.base.errors import ConfigError
    from structure_from_embeddings.data.pairs import load_pairs

    with pytest.raises(ConfigError, match="the pairs of flights: on 40 m cells only"):
        load_pairs({}, ten, "_2017")


def test_build_at_another_cell_size_builds_at_40_m_first_then_from_the_kept_products(data_root, tmp_path,
                                                                                     monkeypatch) -> None:
    """Issue #93: `data build` builds each landscape at 40 m where needed (skipped here: its table is
    current), then makes in the same run its 20 and 10 m tables from the kept products (`--cell-sizes
    40,20,10`, the default; those named); a landscape without kept products is skipped there, with a message,
    and a table of 10 m cells already current is skipped. Another cell size than 10, 20 or 40 m, or a data
    root of 10 m tables given as the data root of the products, is a configuration error (exit 2)."""
    import shutil

    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.data import cell_tables
    from structure_from_embeddings.lidar.layers import COUNT_RULES
    from structure_from_embeddings.lidar.surfaces import SURFACE_RULE

    root = tmp_path / "data"
    shutil.copytree(data_root / "north", root / "north")
    rules = {"surface_rule": SURFACE_RULE, "count_rules": COUNT_RULES}
    (root / "north" / "targets").mkdir(exist_ok=True)
    (root / "north" / "targets" / "rules.json").write_bytes(json.dumps(rules).encode())
    calls: list[tuple[str, float]] = []
    monkeypatch.setattr(build_module, "build_landscape", lambda landscape, data_root, **kwargs: calls.append(
        (landscape.name, 40.0)))

    def make(landscape, data_root, cell_m, **kwargs):
        calls.append((landscape.name, cell_m))
        table = data_root / f"cells_{cell_m:g}m" / landscape.name / f"table_{cell_m:g}m.parquet"
        table.parent.joinpath("targets").mkdir(parents=True, exist_ok=True)
        table.write_bytes(b"cell_id\n")
        made_from = cell_tables.products_stamp(data_root / landscape.name)
        (table.parent / "targets" / "rules.json").write_bytes(json.dumps(
            {**rules, "cell_size_m": cell_m, "made_from": made_from}).encode())
        (data_root / f"cells_{cell_m:g}m" / "cell_size.json").write_bytes(json.dumps({"cell_size_m": cell_m}).encode())
        return table

    options = ["data", "build", "north", "--registry", str(_registry(tmp_path)), "--data-root", str(root)]
    plain = CliRunner().invoke(app, options)  # no kept products: the 20 and 10 m tables are skipped, said
    assert plain.exit_code == 0, plain.output
    assert ("north: no kept products (the landscape was built before they were kept): no table of 20 m cells"
            in plain.output)
    monkeypatch.setattr(cell_tables, "build_cell_table", make)
    monkeypatch.setattr(cell_tables, "products_missing", lambda folder: None)
    result = CliRunner().invoke(app, [*options, "--cell-sizes", "40,10"])
    assert result.exit_code == 0, result.output
    assert calls == [("north", 10.0)] and "north: table exists, skipped" in result.output
    again = CliRunner().invoke(app, [*options, "--cell-sizes", "10,40"])
    assert again.exit_code == 0 and calls == [("north", 10.0)]
    assert "north: table of 10 m cells exists, skipped (use --force to rebuild)" in again.output
    every = CliRunner().invoke(app, options)  # the default: 40, 20 and 10 m
    assert every.exit_code == 0 and calls == [("north", 10.0), ("north", 20.0)]
    bad = CliRunner().invoke(app, [*options, "--cell-sizes", "40,15"])
    assert bad.exit_code == 2 and "10, 20 or 40" in bad.output
    inside = CliRunner().invoke(app, ["data", "build", "north", "--registry", str(_registry(tmp_path)),
                                      "--data-root", str(root / "cells_10m")])
    assert inside.exit_code == 2 and "on 40 m cells only" in inside.output


def test_the_cell_sizes_are_made_for_the_landscapes_whose_40_m_build_did_not_fail(tmp_path, monkeypatch) -> None:
    """Review L1: a landscape whose 40 m build fails does not stop the 20 and 10 m tables of the others; the
    failure is reported after them (exit 3). A landscape without a 40 m table gets none of them."""
    from structure_from_embeddings.base.errors import DataError
    from structure_from_embeddings.data import build as build_module
    from structure_from_embeddings.data import cell_tables

    root = tmp_path / "data"

    def build_landscape(landscape, data_root, **kwargs):
        if landscape.name == "north":
            raise DataError("north: its point clouds are gone")
        table = landscape.table_path(data_root)
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text("cell_id\n", encoding="utf-8")
        return table

    made: list[tuple[str, float]] = []
    monkeypatch.setattr(build_module, "build_landscape", build_landscape)
    monkeypatch.setattr(cell_tables, "products_missing", lambda folder: None)
    monkeypatch.setattr(cell_tables, "build_cell_table", lambda landscape, data_root, cell_m, **kw: made.append(
        (landscape.name, cell_m)))
    result = CliRunner().invoke(app, ["data", "build", "north", "centre", "--registry", str(_registry(tmp_path)),
                                      "--data-root", str(root)])
    assert result.exit_code == 3 and "data build failed for: north" in result.output
    assert made == [("centre", 20.0), ("centre", 10.0)]
