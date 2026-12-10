import pathlib
from pathlib import Path

import numpy as np
import pytest

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.data.landscapes import (
    add_landscape,
    choose,
    load_registry,
    point_cloud_box,
    select,
)

ROOT = Path(__file__).resolve().parents[2]


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "landscapes.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_project_registry_is_valid_and_boxes_do_not_overlap() -> None:
    registry = load_registry(ROOT / "configs" / "landscapes.yaml")
    assert len(registry) >= 14
    assert registry["arga"].year == 2025
    boxes = [ls.bbox for ls in registry.values()]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def test_paths_are_under_the_data_root(tmp_path: Path) -> None:
    registry = load_registry(_write(tmp_path, "landscapes:\n  a: {year: 2024, bbox: [-8, 40, -7, 41]}\n"))
    landscape = registry["a"]
    assert landscape.label == "a"
    assert landscape.table_path(tmp_path) == tmp_path / "a" / "table_40m.csv"


@pytest.mark.parametrize(
    "text",
    [
        "landscapes: {}\n",
        "other: 1\n",
        "landscapes:\n  a: {year: 2024}\n",
        "landscapes:\n  a: {year: x, bbox: [-8, 40, -7, 41]}\n",
        "landscapes:\n  a: {year: 2024, bbox: [-7, 40, -8, 41]}\n",
        "landscapes:\n  a: {year: 2024, bbox: [-8, 40, -7]}\n",
        "landscapes:\n  a: {year: 2024, bbox: [-50000, 230000, -45000, 240000]}\n",
    ],
)
def test_invalid_registry_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_registry(_write(tmp_path, text))


def test_missing_registry_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_registry(tmp_path / "absent.yaml")


def test_select_returns_all_or_named_and_rejects_unknown(tmp_path: Path) -> None:
    registry = load_registry(
        _write(
            tmp_path,
            "landscapes:\n"
            "  a: {year: 2024, bbox: [-8, 40, -7, 41]}\n"
            "  b: {year: 2025, bbox: [-6, 40, -5, 41]}\n",
        )
    )
    assert [ls.name for ls in select(registry, None)] == ["a", "b"]
    assert [ls.name for ls in select(registry, ["b"])] == ["b"]
    with pytest.raises(ConfigError, match="unknown"):
        select(registry, ["c"])


def test_local_source_fields_are_read_and_validated(tmp_path: Path) -> None:
    registry = load_registry(
        _write(
            tmp_path,
            "landscapes:\n"
            "  isle: {year: 2023, bbox: [-17.3, 28.1, -17.2, 28.2], source: local,"
            " laz_dir: D:/lidar/isle, crs: 'EPSG:4083'}\n"
            "  main: {year: 2024, bbox: [-8, 40, -7, 41]}\n",
        )
    )
    isle, main = registry["isle"], registry["main"]
    assert (isle.source, isle.laz_dir, isle.crs) == ("local", "D:/lidar/isle", "EPSG:4083")
    assert (main.source, main.laz_dir, main.crs) == ("dgt", None, "EPSG:3763")
    for text in (
        "landscapes:\n  a: {year: 2023, bbox: [-8, 40, -7, 41], source: local}\n",
        "landscapes:\n  a: {year: 2023, bbox: [-8, 40, -7, 41], source: cloud}\n",
    ):
        with pytest.raises(ConfigError):
            load_registry(_write(tmp_path, text))


def test_registry_reads_index_fields_merges_files_and_rejects_duplicates(tmp_path: Path) -> None:
    spain = tmp_path / "spain.yaml"
    spain.write_text(
        "defaults: &d {source: index, laz_index: 'https://example.org/i.txt', "
        "crs: 'EPSG:25830', min_returns: 400}\n"
        "landscapes:\n"
        "  francia: {<<: *d, year: 2019, bbox: [-6.14, 40.47, -6.09, 40.515]}\n",
        encoding="utf-8",
    )
    home = tmp_path / "home.yaml"
    home.write_text("landscapes:\n  arga: {year: 2025, bbox: [-8.7, 41.7, -8.6, 41.8]}\n", encoding="utf-8")
    merged = load_registry([home, spain])
    assert list(merged) == ["arga", "francia"]
    francia = merged["francia"]
    assert (francia.source, francia.crs, francia.min_returns) == ("index", "EPSG:25830", 400)
    assert francia.laz_index == "https://example.org/i.txt"
    assert merged["arga"].min_returns == 2000
    with pytest.raises(ConfigError, match="more than one"):
        load_registry([home, home])
    bad = tmp_path / "bad.yaml"
    bad.write_text("landscapes:\n  a: {year: 2019, bbox: [-6, 40, -5, 41], source: index}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="laz_index"):
        load_registry(bad)
    bad.write_text("landscapes:\n  a: {year: 2019, bbox: [-6, 40, -5, 41], min_returns: 0}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="min_returns"):
        load_registry(bad)


def _registry(tmp_path: Path) -> Path:
    path = tmp_path / "landscapes.yaml"
    path.write_text(
        "# boxes are fixed\nlandscapes:\n  arga: {label: Serra de Arga, year: 2025, "
        "bbox: [-8.735, 41.775, -8.685, 41.820]}",
        encoding="utf-8",
    )
    return path


def test_add_landscape_appends_and_keeps_the_file(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    added = add_landscape(path, "lousa_2", (-8.245, 40.065, -8.195, 40.110), 2024, 'Serra "da" Lousã')
    assert (added.name, added.year, added.source) == ("lousa_2", 2024, "dgt")
    assert added.label == "Serra 'da' Lousã"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# boxes are fixed")
    assert list(load_registry(path)) == ["arga", "lousa_2"]


@pytest.mark.parametrize(
    ("name", "bbox", "message"),
    [
        ("arga", (-8.0, 40.0, -7.9, 40.1), "already registered"),
        ("Lousa", (-8.0, 40.0, -7.9, 40.1), "lower-case"),
        ("two words", (-8.0, 40.0, -7.9, 40.1), "lower-case"),
        ("near", (-8.70, 41.80, -8.60, 41.90), "overlaps"),
        ("flipped", (-7.9, 40.0, -8.0, 40.1), "WGS84"),
        ("metres", (-50000.0, 230000.0, -45000.0, 240000.0), "WGS84"),
    ],
)
def test_add_landscape_rejects_bad_input_and_leaves_the_file_alone(
    tmp_path: Path, name: str, bbox, message: str
) -> None:
    path = _registry(tmp_path)
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        add_landscape(path, name, bbox, 2024)
    assert path.read_text(encoding="utf-8") == before


def test_choose_keeps_the_order_and_applies_every_filter(tmp_path: Path) -> None:
    registry = load_registry(
        _write(
            tmp_path,
            "landscapes:\n"
            "  a: {year: 2024, bbox: [-8, 40, -7, 41]}\n"
            "  b: {year: 2024, bbox: [-6, 40, -5, 41], pool: true}\n"
            "  c: {year: 2024, bbox: [-4, 40, -3, 41], test_only: true}\n"
            "  d: {year: 2024, bbox: [-2, 40, -1, 41]}\n",
        )
    )
    root = tmp_path / "data"
    for name in ("a", "b", "c"):
        (root / name).mkdir(parents=True)
        (root / name / "table_40m.csv").write_text("cell_id\n", encoding="utf-8")
    (root / "a" / "covariates_40m.parquet").write_bytes(b"")

    def names(chosen) -> list[str]:
        return [ls.name for ls in chosen]

    assert names(choose(registry)) == ["a", "b", "c", "d"]
    assert names(choose(registry, ["d", "a", "d"])) == ["d", "a", "d"]  # never sorted or de-duplicated
    assert names(choose(registry, None, root, built=True)) == ["a", "b", "c"]
    assert names(choose(registry, None, root, built=False)) == ["d"]
    assert names(choose(registry, None, root, built=True, pool=False, test_only=False)) == ["a"]
    assert names(choose(registry, None, pool=True)) == ["b"]
    assert names(choose(registry, ["c", "b"], root, tables=("covariates",))) == []
    assert names(choose(registry, None, root, tables=("covariates",))) == ["a"]
    with pytest.raises(ConfigError, match="unknown"):
        choose(registry, ["x"])
    with pytest.raises(ValueError, match="data_root"):
        choose(registry, built=True)


def test_a_provider_landscape_line_round_trips_and_its_year_can_be_set(tmp_path: Path) -> None:
    from structure_from_embeddings.data.landscapes import (
        Landscape,
        append_lines,
        provider_line,
        set_registered_year,
    )

    shape = "POLYGON ((0 0, 400 0, 400 400, 0 400, 0 0))"
    piece = Landscape("Sq-1_local-x", "Sq-1_local-x", 2022, (-8.1, 39.6, -8.09, 39.61), crs="EPSG:3763",
                      source="provider", provider="local-x", survey="2017", shape=shape, year_from="survey",
                      min_returns=400, test_only=True)
    path = append_lines(tmp_path / "ws" / "landscapes.yaml", [provider_line(piece)])
    loaded = load_registry(path)["Sq-1_local-x"]
    assert loaded == piece  # every field, the survey kept as text
    assert path.read_text(encoding="utf-8").startswith("# Landscapes of this workspace")
    assert set_registered_year(path, "Sq-1_local-x", 2023) and load_registry(path)["Sq-1_local-x"].year == 2023
    assert not set_registered_year(path, "other", 2023)
    with pytest.raises(ConfigError, match="needs provider"):
        load_registry(_write(tmp_path, "landscapes:\n  a: {year: 2024, bbox: [-8, 40, -7, 41], source: provider}\n"))
    with pytest.raises(ConfigError, match="year_from must be one of"):
        load_registry(_write(tmp_path, "landscapes:\n  a: {year: 2024, bbox: [-8, 40, -7, 41], source: provider, "
                                       "provider: x, year_from: soon}\n"))


def test_add_reads_upper_case_extensions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `data add --laz-dir` lists the files as `data build` does, whatever the case of their extension
    laspy = pytest.importorskip("laspy")
    pytest.importorskip("rasterio")
    import pyproj

    from structure_from_embeddings.lidar.surfaces import point_cloud_files

    folder = tmp_path / "clouds"
    folder.mkdir()
    for name, x0 in (("A.LAS", 280_000.0), ("b.Las", 281_000.0)):
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.scales = np.array([0.01, 0.01, 0.01])
        header.offsets = np.array([x0, 3_110_000.0, 0.0])
        header.add_crs(pyproj.CRS.from_epsg(32628))
        las = laspy.LasData(header)
        las.x, las.y, las.z = np.array([x0, x0 + 1000.0]), np.array([3_110_000.0, 3_111_000.0]), np.array([1.0, 2.0])
        las.write(folder / name)
    (folder / "notes.txt").write_text("not a point cloud", encoding="utf-8")
    assert point_cloud_files(folder) == {"a.las": folder / "A.LAS", "b.las": folder / "b.Las"}

    # glob matches case-insensitively on Windows only: emulate the case-sensitive file system of Linux and macOS
    glob = pathlib.Path.glob
    monkeypatch.setattr(pathlib.Path, "glob", lambda self, pattern, **kw: glob(self, pattern, case_sensitive=True))
    logged: list[str] = []
    box, crs = point_cloud_box(folder, "", None, logged.append)
    assert crs == "EPSG:32628" and logged == ["2 file(s), EPSG:32628"]
    west, south, east, north = box
    assert -17.4 < west < east < -17.1 and 28.0 < south < north < 28.2


def test_add_landscape_rejects_a_box_that_touches(tmp_path: Path) -> None:
    # review F06: boxes that only touch snap to grids that share cells; the east neighbour of arga is refused
    pytest.importorskip("rasterio")
    path = _registry(tmp_path)
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match=r"overlaps or touches .*\['arga'\]"):
        add_landscape(path, "east", (-8.685, 41.775, -8.635, 41.820), 2024)
    assert path.read_text(encoding="utf-8") == before
    # 0.01 degrees (about 830 m) further east the grids are apart, and the box is added
    assert add_landscape(path, "east", (-8.675, 41.775, -8.625, 41.820), 2024).name == "east"


def test_grids_clash_when_they_share_an_edge_and_close_grids_measure_the_gap() -> None:
    pytest.importorskip("rasterio")
    from rasterio.warp import transform_bounds

    from structure_from_embeddings.data.landscapes import (
        Landscape,
        close_grids,
        grid_extent,
        grids_clash,
    )

    def box(left: float, right: float) -> Landscape:
        bbox = transform_bounds("EPSG:3763", "EPSG:4326", left + 1.0, 98_001.0, right - 1.0, 98_999.0)
        return Landscape(f"x{int(left)}", "x", 2024, bbox)

    west, touching, apart = box(0.0, 2_400.0), box(2_410.0, 3_600.0), box(3_210.0, 4_800.0)
    assert grid_extent(west)[2] == grid_extent(touching)[0] == 2_400.0  # one edge, no shared cell
    assert grids_clash(west, touching) and grids_clash(touching, west)
    assert not grids_clash(west, apart)
    assert close_grids([west, touching, apart]) == [("x0", "x2410", 0.0), ("x2410", "x3210", -400.0)]
    assert close_grids([west, apart]) == [] == close_grids([west, apart], buffer_m=800.0)  # 800 m apart
    assert close_grids([west, apart], buffer_m=801.0) == [("x0", "x3210", 800.0)]
    other = Landscape("other", "x", 2024, west.bbox, crs="EPSG:25829")  # another CRS: the boxes decide
    assert grids_clash(west, other) and close_grids([west, other]) == []


def test_load_registry_warns_of_grids_closer_than_the_buffer(tmp_path: Path, caplog) -> None:
    pytest.importorskip("rasterio")
    path = _write(tmp_path, "landscapes:\n"
                            "  a: {year: 2024, bbox: [-8.735, 41.775, -8.685, 41.820]}\n"
                            "  b: {year: 2024, bbox: [-8.685, 41.775, -8.635, 41.820]}\n"
                            "  c: {year: 2024, bbox: [-8.0, 40.0, -7.95, 40.05]}\n")
    with caplog.at_level("WARNING", logger="structure_from_embeddings.data.landscapes"):
        registry = load_registry(path)
    assert list(registry) == ["a", "b", "c"]
    (record,) = caplog.records
    assert record.getMessage().startswith("1 pair(s) of landscapes have grids closer than 500 m: a and b (")


def test_a_registry_with_a_crs_that_has_no_grid_still_loads(tmp_path: Path, caplog) -> None:
    # the grid check informs; a CRS that rasterio does not know is reported by the build, not by every load
    pytest.importorskip("rasterio")
    path = _write(tmp_path, "landscapes:\n"
                            "  a: {year: 2024, bbox: [-8.735, 41.775, -8.685, 41.820], crs: 'EPSG:999999'}\n"
                            "  b: {year: 2024, bbox: [-8.685, 41.775, -8.635, 41.820], crs: 'EPSG:999999'}\n")
    with caplog.at_level("WARNING", logger="structure_from_embeddings.data.landscapes"):
        assert list(load_registry(path)) == ["a", "b"]
    assert not caplog.records


def test_the_registry_warning_lists_close_pairs_in_full_and_counts_copies_of_one_ground(tmp_path: Path,
                                                                                       caplog) -> None:
    """Landscapes whose snapped grids are identical (one CRS, origin and shape) are intended copies of one
    ground, decided by the grid and never by the name: they are counted in one line. Every other pair closer
    than the buffer is listed in full."""
    pytest.importorskip("rasterio")
    from structure_from_embeddings.data.landscapes import same_grid

    rows = [f"  p{i}: {{year: 2024, bbox: [{-8.735 + 0.2 * i:.3f}, 41.775, {-8.685 + 0.2 * i:.3f}, 41.820]}}\n"
            for i in range(7)]
    neighbours = [f"  q{i}: {{year: 2024, bbox: [{-8.685 + 0.2 * i:.3f}, 41.775, {-8.635 + 0.2 * i:.3f}, 41.820]}}\n"
                  for i in range(7)]
    copies = ("  again: {year: 2017, bbox: [-8.735, 41.775, -8.685, 41.820]}\n"  # p0's ground, another name
              "  p6_pts: {year: 2024, bbox: [-8.0, 40.0, -7.95, 40.05]}\n")  # named as a copy, another ground
    path = _write(tmp_path, "landscapes:\n" + "".join(rows) + "".join(neighbours) + copies)
    with caplog.at_level("WARNING", logger="structure_from_embeddings.data.landscapes"):
        registry = load_registry(path)
    assert same_grid(registry["p0"], registry["again"]) and not same_grid(registry["p6"], registry["p6_pts"])
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    close, copied = messages
    assert close.startswith("8 pair(s) of landscapes have grids closer than 500 m: p0 and q0 (")
    for i in range(1, 7):
        assert f"p{i} and q{i} (" in close  # in full: no "and 3 more"
    assert "q0 and again (" in close and "more" not in close.split(";")[0]
    assert "p0 and again" not in close
    assert copied == "1 pair of landscapes is a copy of the same ground (identical grids)"


def test_the_grid_of_a_built_landscape_is_its_built_grid(tmp_path: Path) -> None:
    """Review R8: a Portuguese landscape is built on the mosaic of whole published tiles, larger than the grid
    of its box. With a data root that holds it, the clash check of ``data add`` and the gaps of the close-grid
    warning use that built grid; the copies of one ground are still decided by the registered grid."""
    pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.warp import transform_bounds

    from structure_from_embeddings.data.landscapes import (
        Landscape,
        add_landscape,
        close_grids,
        grid_extent,
        grids_clash,
        same_grid,
    )
    from structure_from_embeddings.geo.rasters import write_raster

    def box(name: str, left: float, right: float) -> Landscape:
        bbox = transform_bounds("EPSG:3763", "EPSG:4326", left + 1.0, 98_001.0, right - 1.0, 98_999.0)
        return Landscape(name, name, 2024, bbox)

    built, near = box("built", 0.0, 2_400.0), box("near", 3_000.0, 4_200.0)
    root = tmp_path / "data"
    tile = np.zeros((1_000, 1_500), np.float32)  # the whole tiles: 3,000 x 2,000 m from x = 0 and y = 100,000
    for raster in ("mdt_2m.tif", "mds_2m.tif"):
        write_raster(tile, root / "built" / raster, left=0.0, top=100_000.0, crs="EPSG:3763")
    assert grid_extent(built) == (0.0, 98_000.0, 2_400.0, 99_000.0)
    assert grid_extent(built, root) == (0.0, 98_000.0, 3_000.0, 100_000.0)  # the built grid
    assert grid_extent(near, root) == grid_extent(near)  # not built: the grid of its box
    assert not grids_clash(built, near) and grids_clash(built, near, root)
    assert close_grids([built, near]) == []
    assert close_grids([built, near], data_root=root) == [("built", "near", 0.0)]
    again = box("again", 0.0, 2_400.0)  # the same box: a copy of one ground, built or not
    assert same_grid(built, again) and close_grids([built, again], data_root=root)[0][2] < 0
    text = "landscapes:\n  built: {year: 2024, bbox: [" + ", ".join(map(str, built.bbox)) + "]}\n"
    for folder in ("accepted", "refused"):
        (tmp_path / folder).mkdir()
    add_landscape(_write(tmp_path / "accepted", text), "near", near.bbox, 2024)  # box grids 600 m apart
    with pytest.raises(ConfigError, match=r"overlaps or touches that of registered landscape\(s\) \['built'\]"):
        add_landscape(_write(tmp_path / "refused", text), "near", near.bbox, 2024, data_root=root)
