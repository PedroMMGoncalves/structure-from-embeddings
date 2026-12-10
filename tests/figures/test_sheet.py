"""The map sheet (T20): one A4 page with the map, classes and areas, inputs, test line, limits and sources."""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from structure_from_embeddings.base.errors import ConfigError
from structure_from_embeddings.catalog.providers import licence_text
from structure_from_embeddings.cli import app
from structure_from_embeddings.data.attribution import embedding_record
from structure_from_embeddings.maps.geotiff import write_geotiff, write_type_raster
from structure_from_embeddings.maps.limits import LIMIT_TEXTS, UNTESTED, evidence_line

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("matplotlib")

from shapely.geometry import Polygon, box  # noqa: E402

from structure_from_embeddings.figures.sheet import (  # noqa: E402
    HA_X,
    HAZARD_RULES,
    SHARE_X,
    TITLE_MAX,
    Sheet,
    compose,
    default_title,
    draw_sheet,
    sheet_content,
)
from structure_from_embeddings.figures.style import compact_style, pyplot  # noqa: E402
from structure_from_embeddings.maps.forest_hazard import forest_hazard_map  # noqa: E402

N, LEFT, TOP, CRS = 60, 0.0, 100_000.0, "EPSG:3763"
TEST = {"landscapes": 6, "rmse": {"height": {"min": 2.1, "max": 3.4}, "cover": {"min": 0.09, "max": 0.15}}}
ROWS, COLS = (a.ravel() for a in np.mgrid[0:N, 0:N])
AREA = Polygon([(0, 99_600), (2400, 99_600), (2400, 97_600), (0, 97_600)])  # the study area: rows 10-59, in CRS


def structure_product(folder: Path, *, test: dict | None = TEST, area_path: Path | None = None,
                      attributions: list[dict[str, str]] | None = None) -> Path:
    """A structure map whose first 10 rows lie outside the study area, with its sidecar and types raster."""
    cover = 0.3 + 0.6 * COLS / N
    height = 3.0 + 12.0 * ROWS / N
    cover[ROWS < 10] = np.nan
    stype = np.where(ROWS < 10, np.nan, (ROWS // 10 % 3).astype(float))
    predictions = pd.DataFrame({"cover": cover, "height": height, "shrub": 0.1, "stype": stype})
    grid = {"left": LEFT, "top": TOP, "n_rows": N, "n_cols": N, "crs": CRS}
    written = write_geotiff(predictions, ROWS, COLS, folder / "lousa_structure.tif", **grid)
    names = {0: "1: 4 m tall, 30% cover", 1: "2: 9 m tall, 60% cover", 2: "3: 14 m tall, 80% cover"}
    write_type_raster(predictions, ROWS, COLS, folder / "lousa_structure_types.tif", names, **grid)
    if area_path is None:
        area_path = folder / "aoi.gpkg"
        gpd.GeoDataFrame({"n": [1]}, geometry=[AREA], crs=CRS).to_file(area_path, layer="Lousã teste", driver="GPKG",
                                                                     engine="pyogrio")
    sidecar = {
        "area": {"path": str(area_path), "layer": "Lousã teste", "km2": 4.8, "cells_inside": 3000, "grid_crs": CRS},
        "year": 2024, "crs": CRS, "cell_size_m": 40.0, "model": "ridge", "model_file": "C:/models/ridge.joblib",
        "types_raster": "lousa_structure_types.tif", "training_landscapes": ["north", "centre", "south"],
        "cells_without_embeddings": 0, "cells_outside_area": 600,
        "embeddings": embedding_record([*(f"ae_{i:02d}" for i in range(64)), *(f"te_{i:03d}" for i in range(128))]),
        "limits": [LIMIT_TEXTS["L1"], evidence_line(test)], "test": test,
    }
    if attributions is not None:
        sidecar["attributions"] = attributions
    written.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return written


def hazard_product(folder: Path, *, declarations: str = "", **structure_options: object) -> Path:
    """A hazard map of that structure map: four stands over columns 0-49, none over columns 50-59.

    ``declarations`` (``# key: text`` lines) go at the top of its mapping table.
    """
    structure = structure_product(folder, **structure_options)
    forest = folder / "stands.gpkg"
    stands = [("P", 0, 20), ("E", 20, 30), ("M", 30, 40), ("Q", 40, 50)]
    gpd.GeoDataFrame({"kind": [k for k, _, _ in stands]},
                     geometry=[box(LEFT + a * 40, TOP - N * 40, LEFT + b * 40, TOP) for _, a, b in stands],
                     crs=CRS).to_file(forest, layer="stands", driver="GPKG", engine="pyogrio")
    table = folder / "stands.csv"
    table.write_text(declarations + "value,hazard_type\nP,maritime_pine\nE,eucalypt\nQ,deciduous_oak\n",
                     encoding="utf-8")
    output = folder / "lousa.tif"
    forest_hazard_map(structure, forest, output, layer="stands", field="kind", table=table)
    return output


# a font with ligatures (DejaVu Sans, the fallback where no other family is installed) draws fi, fl, ff, ffi and
# ffl as one glyph of another font, which the text strings of the PDF do not spell
LIGATURE = re.compile("ff[il]?|f[il]")


def readable(text: str) -> str:
    """``text`` without ligature letters, whitespace and control bytes: what any font leaves of it in a PDF."""
    return re.sub(r"[\s\x00-\x1f]", "", LIGATURE.sub("", text))


class PdfText(str):
    """The text of a PDF, whose ``in`` and ``count`` compare readable text, whatever font drew it."""

    def __contains__(self, piece: object) -> bool:
        return isinstance(piece, str) and readable(piece) in readable(self)

    def count(self, piece: str, *_args: object) -> int:  # type: ignore[override]
        return readable(self).count(readable(piece))


def pdf_text(path: Path) -> PdfText:
    """The text a PDF of matplotlib shows, one piece per text line, joined by spaces."""
    pieces = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", path.read_bytes(), re.S):
        try:
            data = zlib.decompress(match.group(1))
        except zlib.error:
            continue
        for shown in re.finditer(rb"\[(.*?)\]\s*TJ", data, re.S):
            parts = re.findall(rb"\(((?:\\.|[^\\)])*)\)", shown.group(1))
            pieces.append(b"".join(re.sub(rb"\\(.)", rb"\1", part) for part in parts).decode("latin-1"))
    return PdfText(" ".join(pieces))


def test_a_hazard_sheet_is_one_a4_page_with_every_element(tmp_path: Path) -> None:  # T20
    hazard = hazard_product(tmp_path)
    sheet = sheet_content(hazard)
    pdf, png, cut = draw_sheet(sheet, tmp_path / "lousa_sheet.pdf")
    raw = pdf.read_bytes()
    assert cut == 0  # every line of the sheet is drawn
    assert raw.startswith(b"%PDF") and len(re.findall(rb"/Type\s*/Page\b(?!s)", raw)) == 1
    box_points = [float(v) for v in re.search(rb"/MediaBox\s*\[([^\]]*)\]", raw).group(1).split()]
    assert box_points[2:] == pytest.approx([841.89, 595.28], abs=0.5)  # A4 landscape, in points
    header = png.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"  # 300 dpi: 297 x 210 mm
    assert abs(int.from_bytes(header[16:20], "big") - 3508) <= 1 and int.from_bytes(header[20:24], "big") == 2480
    assert sorted(p.name for p in tmp_path.iterdir() if "sheet" in p.name) == ["lousa_sheet.pdf", "lousa_sheet.png"]
    text = pdf_text(pdf)
    expected = ["Structural fire hazard, Lous", "Classes and area", "ha", "%", "Group 1 (lowest)", "Group 4 (highest)",
                "Not assessed", "Total with a class", "100.0", "Inputs", "Year: 2024", "Model: ridge.joblib (family ridge)",
                "Limits of this map",
                "Sources and licences", HAZARD_RULES, "AlphaEarth Foundations Satellite Embedding, Google and Google "
                "DeepMind; licence CC BY 4.0.", "TESSERA embeddings, University of Cambridge; licence CC0.",
                "LiDAR: the 3 training landscapes of the model; their providers and licences are not recorded with "
                "this model.", "Forest types: stands (stands.gpkg); attribution as its publisher requires; licence "
                "not recorded.", "Forest types: stands (kind) from stands.gpkg, through stands.csv"]
    expected += [f"{n}. {line}" for n, line in enumerate(sheet.limits, 1)]
    expected += [f"{entry.hectares:,.1f}" for entry in sheet.classes]
    expected += [f"{100.0 * entry.share:.1f}" for entry in sheet.classes]
    missing = [piece for piece in expected if piece not in text]
    assert not missing, missing
    assert len(sheet.limits) == 5 and sheet.limits[3] == evidence_line(TEST)
    # each fact once (Phase C, D5): the test line and the official-map limit are in the limits box only
    assert text.count(evidence_line(TEST)) == 1 and "Evidence recorded with the model" not in text
    assert LIMIT_TEXTS["L3"] in sheet.limits and LIMIT_TEXTS["L3"] not in sheet.subtitle
    # the ha and % columns of the page against a count of the map's own cells (0.16 ha each)
    with rasterio.open(hazard) as source:
        grid, nodata = source.read(1), source.nodata
    cells = [int((grid == value).sum()) for value in range(5)]  # not assessed and groups 1-4
    classified = int((grid != nodata).sum())
    assert classified == sum(cells) == 2500 and min(cells) > 0
    with compact_style():
        figure = compose(sheet)
        columns = {x: [text.get_text() for text in figure.texts if text.get_position()[0] == x] for x in (HA_X, SHARE_X)}
        pyplot().close(figure)
    assert columns[HA_X] == ["ha", *(f"{n * 0.16:,.1f}" for n in cells), "400.0"]
    assert columns[SHARE_X] == ["%", *(f"{100.0 * n / classified:.1f}" for n in cells), "100.0"]


def test_recorded_credits_replace_the_defaults_and_the_hazard_rules_stay(tmp_path: Path) -> None:  # T20
    lidar = {"what": "LiDAR", "name": "Provider X", "licence": "CC-BY 4.0"}
    hazard = hazard_product(tmp_path, attributions=[lidar],  # in the structure sidecar, read through the hazard's
                            declarations="# attribution: Forest Agency Y\n# licence: Open Licence 2.0\n")
    sheet = sheet_content(hazard)
    credited = ("LiDAR: Provider X; licence CC-BY 4.0.",
                "Embeddings: AlphaEarth Foundations Satellite Embedding, Google and Google DeepMind; licence CC BY 4.0.",
                "Embeddings: TESSERA embeddings, University of Cambridge; licence CC0.",
                "Forest types: stands (stands.gpkg); Forest Agency Y; licence Open Licence 2.0.", HAZARD_RULES)
    assert sheet.sources == credited
    text = pdf_text(draw_sheet(sheet, tmp_path / "credited_sheet.pdf")[0])
    missing = [line for line in credited if line not in text]
    assert not missing, missing
    assert "LiDAR: the" not in text and "publisher requires" not in text
    # a hazard record that credits every source itself: its lines replace the three defaults, the hazard rules stay
    record = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    record["attributions"] = [{"what": "Forest types", "name": "Agency Z", "licence": "CC0 1.0"},
                              {"what": "Embeddings", "name": "Embedder W"}, lidar]
    hazard.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
    assert sheet_content(hazard).sources == ("Forest types: Agency Z; licence CC0 1.0.",
                                             "Embeddings: Embedder W; licence not recorded.",
                                             "LiDAR: Provider X; licence CC-BY 4.0.", HAZARD_RULES)
    del record["attributions"], record["forest"]["path"]  # a record that does not name the forest layer's file
    hazard.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
    assert "Forest types: stands (not recorded); Forest Agency Y; licence Open Licence 2.0." in sheet_content(
        hazard).sources


def test_a_licence_still_to_be_verified_is_never_printed_as_its_mark(tmp_path: Path) -> None:
    """Closing validation: the hazard sheet read "LiDAR: Direção-Geral do Território (DGT) ...; licence [tbv]." The
    mark of a fact to be verified (the shipped entries' licence names) reads as a licence to be confirmed."""
    hazard = hazard_product(tmp_path, attributions=[
        {"what": "LiDAR", "name": "Direção-Geral do Território (DGT)", "licence": "[tbv]"},
        {"what": "LiDAR", "name": "PNOA", "licence": "CC BY 4.0 [tbv]"}],
        declarations="# attribution: Forest Agency Y\n# licence: Open Licence 2.0 [tbv]\n")
    sources = sheet_content(hazard).sources
    assert sources[:2] == ("LiDAR: Direção-Geral do Território (DGT); licence to be confirmed with the provider.",
                           "LiDAR: PNOA; licence CC BY 4.0 (to be confirmed with the provider).")
    assert ("Forest types: stands (stands.gpkg); Forest Agency Y; licence Open Licence 2.0 (to be confirmed with the "
            "provider).") in sources
    assert not [line for line in sources if "[tbv]" in line]
    assert (licence_text(None), licence_text(" CC0 1.0 "), licence_text("[tbv]")) == (
        "not recorded", "CC0 1.0", "to be confirmed with the provider")
    # the shipped entry of the DGT, as `sfe data providers show` gives it: the licence its source states
    shown = CliRunner().invoke(app, ["data", "providers", "show", "pt-dgt"])
    assert shown.exit_code == 0 and "[tbv]" not in shown.output
    assert "licence CC BY 4.0; attribution Direção-Geral do Território (DGT)" in shown.output


def map_elements(sheet: Sheet) -> tuple[list[np.ndarray], list[str], list[float], int]:
    """The lines, texts, patch widths and arrows of the map axes of the composed sheet."""
    with compact_style():
        figure = compose(sheet)
        try:
            ax = figure.axes[0]
            lines = [np.column_stack(line.get_data()) for line in ax.get_lines()]
            texts = sorted(text.get_text() for text in ax.texts)
            widths = sorted(float(patch.get_width()) for patch in ax.patches)
            arrows = sum(getattr(text, "arrow_patch", None) is not None for text in ax.texts)
        finally:
            pyplot().close(figure)
    return lines, texts, widths, arrows


def test_the_map_holds_the_study_area_outline_a_scale_bar_and_a_north_arrow(tmp_path: Path) -> None:  # T20
    sheet = sheet_content(hazard_product(tmp_path))  # its aoi.gpkg is there, in the CRS of the raster
    lines, texts, widths, arrows = map_elements(sheet)
    assert len(lines) == 1 and np.array_equal(lines[0], np.asarray(AREA.exterior.coords))
    assert texts == ["", "0", "500 m", "N"]  # the arrow (no text), the two ends of the bar, the N above the arrow
    assert widths == [250.0, 250.0] and arrows == 1  # a 500 m bar in two halves on a map 2400 m wide
    # a study area in another CRS is drawn in the CRS of the raster
    (tmp_path / "wgs84").mkdir()
    area_wgs84 = tmp_path / "aoi_wgs84.gpkg"
    gpd.GeoDataFrame({"n": [1]}, geometry=[AREA], crs=CRS).to_crs("EPSG:4326").to_file(
        area_wgs84, layer="Lousã teste", driver="GPKG", engine="pyogrio")
    structure = sheet_content(structure_product(tmp_path / "wgs84", area_path=area_wgs84))
    lines, texts, widths, arrows = map_elements(structure)
    # its edges, straight in degrees, bend by about 0.1 m on the grid: well under a 40 m cell
    assert len(lines) == 1 and Polygon(lines[0]).hausdorff_distance(AREA) < 0.5
    assert texts == ["", "0", "500 m", "N"] and widths == [250.0, 250.0] and arrows == 1
    # a study area moved since the map was made is left out; the bar and the arrow stay
    area_wgs84.rename(tmp_path / "moved.gpkg")
    lines, texts, widths, arrows = map_elements(structure)
    assert not lines and texts == ["", "0", "500 m", "N"] and widths == [250.0, 250.0] and arrows == 1


def test_the_classes_their_areas_and_the_inputs(tmp_path: Path) -> None:
    sheet = sheet_content(hazard_product(tmp_path))
    assert [entry.value for entry in sheet.classes] == [0, 1, 2, 3, 4]
    assert sheet.classes[1].label == "group 1 (lowest)" and sheet.classes[1].colour == "#f7de8a"
    with rasterio.open(tmp_path / "lousa.tif") as source:
        grid = source.read(1)
    for entry in sheet.classes:
        assert entry.cells == int((grid == entry.value).sum()) and entry.hectares == pytest.approx(entry.cells * 0.16)
    assert sum(entry.share for entry in sheet.classes) == pytest.approx(1.0)
    assert sheet.total_hectares == pytest.approx(2500 * 0.16)  # 50 rows inside x 50 columns with a stand
    assert sheet.no_data_ha == pytest.approx(500 * 0.16)  # columns 50-59 inside the area: no forest polygon
    inputs = dict(sheet.inputs)
    assert inputs["Study area"] == "Lousã teste: 4.80 km\u00b2, 3,000 cells inside; grid EPSG:3763"
    assert inputs["Typology"] == "not recorded with this model"
    assert inputs["Embeddings"].startswith("AlphaEarth Foundations Satellite Embedding (64 bands); TESSERA")
    assert inputs["Trained on"] == "3 LiDAR landscapes: north, centre, south"
    assert inputs["Thresholds"] == "closed canopy from cover 0.5; tall stands from 8 m"
    assert sheet.outline == (str(tmp_path / "aoi.gpkg"), "Lousã teste") and sheet.kind == "hazard"


def test_an_untested_model_and_a_record_without_limits(tmp_path: Path) -> None:
    hazard = hazard_product(tmp_path, test=None)
    sheet = sheet_content(hazard)
    assert sheet.test_line == UNTESTED and sheet.limits[3] == UNTESTED and sheet.limits_note is None
    record = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    del record["limits"]  # as an earlier version wrote it
    hazard.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
    older = sheet_content(hazard)
    assert older.limits == sheet.limits and "carries no limits" in older.limits_note
    with compact_style():
        figure = compose(older)
        shown = [text.get_text() for text in figure.texts]
        pyplot().close(figure)
    assert any("carries no limits" in text for text in shown) and any(UNTESTED in text for text in shown)


def _box_lines(sheet: Sheet) -> list[tuple[str, float, float]]:
    """The text, size and height of every line of the limits box of the composed sheet."""
    with compact_style():
        figure = compose(sheet)
        found = [(text.get_text(), text.get_fontsize(), text.get_position()[1]) for text in figure.texts
                 if text.get_position()[0] == pytest.approx(0.047)]
        pyplot().close(figure)
    return found


def test_six_long_limits_all_fit_in_their_box(tmp_path: Path) -> None:
    """Validation closing: the hazard map of an updated map carries six limits (B10-4), and on its sheet the end of
    the sixth fell below the limits box and was not drawn. The box now takes a smaller size when they need it."""
    from dataclasses import replace

    sheet = sheet_content(hazard_product(tmp_path))
    six = (*sheet.limits[:3],
           "Unseen-pair test: 45 landscapes flown twice; height RMSE 0.5-3.0 m (the old map unchanged: 0.4-5.3 m); "
           "cover RMSE 0.03-0.15 (unchanged: 0.05-0.19).",
           "Forest types from mca2023 (COBERTURAP) through mca2023_COBERTURAP_B11_example.csv; hazard rules derived "
           "from Portuguese forest types.",
           "Updated from the LiDAR map of 2017 to 2024 with the embeddings of both years, by a model trained on 45 "
           "landscapes flown twice (7 years apart).")
    lines = _box_lines(replace(sheet, limits=six))
    shown = " ".join(text for text, _size, _y in lines)
    missing = [f"{n}. {line}" for n, line in enumerate(six, 1) if f"{n}. {line}" not in shown]
    assert not missing, missing
    assert all(y >= 0.045 for _text, _size, y in lines)  # inside the box
    sizes = {size for text, size, _y in lines if text != "Limits of this map"}
    assert len(sizes) == 1 and sizes.pop() < 7.5  # one smaller size for every limit
    five = _box_lines(sheet)  # the five limits of a hazard map keep their size
    assert {size for text, size, _y in five if text != "Limits of this map"} == {7.5}


def _right_lines(sheet: Sheet) -> tuple[list[tuple[str, float, float]], int]:
    """The text, size and height of every line set by the right column, and the lines the sheet left out."""
    with compact_style():
        figure = compose(sheet)
        found = [(text.get_text(), text.get_fontsize(), text.get_position()[1]) for text in figure.texts
                 if text.get_position()[0] == pytest.approx(0.64)]
        cut = figure.sheet_cut
        pyplot().close(figure)
    return found, cut


def test_the_right_column_fits_every_source_or_warns_of_what_it_left_out(tmp_path: Path) -> None:
    """The right column left out the lines below its floor without a word, as the limits box did: a model trained
    on several providers, long input names or a forest layer with its own credit could push licences off the page.
    It now takes a smaller size when its text needs it; what still does not fit is counted and reported."""
    from dataclasses import replace

    sheet = sheet_content(hazard_product(tmp_path))
    plain, cut = _right_lines(sheet)
    assert cut == 0 and {size for text, size, _y in plain if text.startswith(("LiDAR: ", "Hazard rules"))} == {6.8}
    extra = tuple(f"LiDAR: Provider {n} of a model trained across several regions, credited as its entry states; "
                  "licence CC BY 4.0." for n in range(1, 11))
    lines, cut = _right_lines(replace(sheet, sources=(*extra, *sheet.sources)))
    shown = " ".join(text for text, _size, _y in lines)
    missing = [line for line in (*extra, *sheet.sources) if line not in shown]
    assert not missing, missing
    assert cut == 0 and all(y >= 0.04 for _text, _size, y in lines)  # above the floor of the column
    sizes = {size for text, size, _y in lines if text.startswith("LiDAR: Provider")}
    assert len(sizes) == 1 and sizes.pop() < 6.8  # one smaller size
    # too much text for the smallest size: the sheet is still written, and its JSON result warns
    credits = [{"what": "LiDAR", "name": f"Provider {n} of a model trained across many regions", "licence": "CC0"}
               for n in range(60)]
    hazard = hazard_product(tmp_path / "crowded", attributions=credits)
    result = tmp_path / "sheet.json"
    run = CliRunner().invoke(app, ["figures", "map-sheet", "--map", str(hazard), "--json-out", str(result)])
    assert run.exit_code == 0, run.output
    warnings = json.loads(result.read_text(encoding="utf-8"))["warnings"]
    assert len(warnings) == 1 and warnings[0].endswith("did not fit on the sheet at its smallest size and were left "
                                                       "out") and "warning: " in run.output


def test_a_structure_map_shows_its_types_and_a_moved_study_area_is_left_out(tmp_path: Path) -> None:
    structure = structure_product(tmp_path, area_path=tmp_path / "gone.gpkg")
    sheet = sheet_content(structure)
    assert sheet.kind == "structure" and sheet.title == "Vegetation structure types, Lousã teste, 2024"
    assert [entry.label for entry in sheet.classes] == ["1: 4 m tall, 30% cover", "2: 9 m tall, 60% cover",
                                                         "3: 14 m tall, 80% cover"]
    assert sum(entry.cells for entry in sheet.classes) == 3000 and sheet.no_data_ha == pytest.approx(0.0)
    assert len(sheet.limits) == 2 and "Forest types" not in dict(sheet.inputs)
    pdf, png, _cut = draw_sheet(sheet, tmp_path / "types_sheet.pdf", command="sfe test")  # the outline file is gone
    assert "3: 14 m tall, 80% cover" in pdf_text(pdf) and png.is_file()


def test_titles_and_refusals(tmp_path: Path) -> None:
    hazard = hazard_product(tmp_path)
    record = json.loads(hazard.with_suffix(".json").read_text(encoding="utf-8"))
    assert default_title(record) == "Structural fire hazard, Lousã teste, 2024"
    assert default_title({"cover_cut": 0.5}) == "Structural fire hazard"
    named = {**record, "area": {**record["area"], "layer": "Lousã_teste", "name": "Lousã teste"}}
    assert default_title(named) == "Structural fire hazard, Lousã teste, 2024"  # the area's own name first
    assert sheet_content(hazard, "  My own title ").title == "My own title"
    with pytest.raises(ConfigError, match=f"at most {TITLE_MAX}"):
        sheet_content(hazard, "x" * (TITLE_MAX + 1))
    lonely = tmp_path / "lonely.tif"
    lonely.write_bytes(hazard.read_bytes())
    with pytest.raises(ConfigError, match="lonely.tif has no sidecar: the sheet needs the product record") as caught:
        sheet_content(lonely)
    assert caught.value.exit_code == 2
    lonely.with_suffix(".json").write_text(json.dumps({"year": 2024}), encoding="utf-8")
    with pytest.raises(ConfigError, match="not the record of a hazard map"):
        sheet_content(lonely)
    with pytest.raises(ConfigError, match="not found"):
        sheet_content(tmp_path / "absent.tif")
    with pytest.raises(ConfigError, match="ending in .pdf"):
        draw_sheet(sheet_content(hazard), tmp_path / "sheet.png")


def test_a_redrawn_sheet_keeps_its_bytes(tmp_path: Path) -> None:
    sheet = sheet_content(hazard_product(tmp_path))
    first = [path.read_bytes() for path in draw_sheet(sheet, tmp_path / "a.pdf")[:2]]
    second = [path.read_bytes() for path in draw_sheet(sheet, tmp_path / "b.pdf")[:2]]
    assert first == second  # no creation date: a rerun of a tool gives the same sheet


def test_the_limits_box_fits_its_lines_and_the_map_takes_the_rest_on_the_left_margin(tmp_path: Path) -> None:
    """Phase C, D3 and D4: the limits box was 20 % of the page whatever it held (two lines of a structure sheet
    in a box for nine), and the map hung from the middle of its column. The box now fits its lines within
    bounds, the map takes the height left, and its corner is the left margin of the title and the box."""
    from dataclasses import replace

    from structure_from_embeddings.figures.sheet import LIMITS_BOX, MAP_GAP, MAP_TOP, SheetClass

    def layout(sheet) -> tuple[float, float, str]:
        with compact_style():
            figure = compose(sheet)
            (axes,) = figure.axes
            box = next(item for item in figure.artists if getattr(item, "get_y", lambda: None)() == LIMITS_BOX[0])
            found = (box.get_height(), axes.get_position(original=True).height, axes.get_anchor())
            pyplot().close(figure)
        return found

    structure = sheet_content(structure_product(tmp_path / "s"))
    hazard = sheet_content(hazard_product(tmp_path / "h"))
    small, structure_map, anchor = layout(structure)
    tall, hazard_map, _anchor = layout(hazard)
    assert anchor == "NW" and len(structure.limits) == 2 and len(hazard.limits) == 5
    assert LIMITS_BOX[1] <= small < tall <= LIMITS_BOX[2]
    assert structure_map > hazard_map and structure_map == pytest.approx(MAP_TOP - LIMITS_BOX[0] - small - MAP_GAP)
    crowded = replace(hazard, limits=tuple(f"Limit {n}: " + "a long limit of this map " * 6 for n in range(12)))
    assert layout(crowded)[0] == LIMITS_BOX[2]  # bounded: the lines take a smaller size instead
    # Phase C, D7: a class with cells below 0.05 % reads <0.1, not 0.0; a no-data line of 0 ha is not shown
    tiny = SheetClass(value=1, label="group 1", colour="#000000", cells=3, hectares=0.48, share=0.0003)
    with compact_style():
        figure = compose(replace(hazard, classes=(tiny, *hazard.classes[1:]), no_data_ha=0.0))
        texts = [text.get_text() for text in figure.texts]
        pyplot().close(figure)
    assert "<0.1" in texts and not [text for text in texts if text.startswith("No data inside")]


def test_the_test_s_landscapes_and_warnings_read_once_as_sentences(tmp_path: Path) -> None:  # Phase C, D5, D7
    """The training landscapes were listed under Inputs ("Trained on") and again as an evidence note; the test's
    notes were in lower case without a full stop ("few landscapes: wide ranges")."""
    same = {**TEST, "landscapes": ["north", "centre", "south"], "warnings": ["few landscapes: wide ranges"]}
    sheet = sheet_content(structure_product(tmp_path / "same", test=same))
    assert sheet.test_notes == ("Few landscapes: wide ranges.",)
    other = {**same, "landscapes": ["north", "east"]}
    assert sheet_content(structure_product(tmp_path / "other", test=other)).test_notes[-1] == "Landscapes: north, east."
