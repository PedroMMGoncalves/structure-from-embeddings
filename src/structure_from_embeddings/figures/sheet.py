"""The map sheet of a product: one A4 landscape page, as PDF and PNG (``sfe figures map-sheet``).

``sheet_content`` reads a product GeoTIFF and its sidecar ``<stem>.json``
(for a hazard map also the sidecar of the structure map it was made from)
and gathers what the page shows; ``compose`` lays it out and ``draw_sheet``
writes the PDF and, beside it, the PNG:

- the class map (the hazard classes, or the structure types of the
  ``_types.tif`` beside a structure map) with the study-area outline, a
  scale bar and a north arrow;
- the legend, with the area of each class in hectares and per cent;
- the inputs: year, study area, model and family, typology, embeddings,
  training landscapes, forest layer and table, thresholds;
- the model's unseen-landscape test line (L4), or that it has none;
- the limits box: the product's own limits (``maps.limits``);
- the sources and their licences, as the records state them, never guessed
  (a licence still to be verified, ``[tbv]``, reads "to be confirmed with
  the provider").

The right column and the limits box take the largest size at which all
their text fits; a line that still does not fit is counted, and the sheet
command warns of it in its result.

The keys read from the records, so that later records can fill them:
``area`` (``name`` or ``layer``, ``km2``, ``cells_inside``, ``grid_crs``, ``path``),
``bbox_wgs84``, ``year``, ``crs``, ``cell_size_m``, ``model_folder``
(``path``, ``family``, ``model_sha256``: a model folder), ``model`` (a family
id, or ``{"id", "family"}``), ``model_file``, ``typology`` (an id, or ``{"id"}``),
``embeddings`` (``data.attribution.embedding_record``),
``training_landscapes``, ``attributions`` (``[{"what", "name", "licence"}]``:
a model folder gives those of the LiDAR of its training landscapes),
``test``, ``limits``, ``forest`` or ``land_cover``, ``cover_cut``,
``height_cut``, ``cells_outside_area``. A key that is missing is shown as not
recorded. Nothing here knows a country, a provider or a land-cover map.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError
from ..base.files import atomic_path
from ..base.palette import AXIS, INK, INK2, MUTED, SURFACE, WASH, hex_colour
from ..catalog.providers import licence_text
from ..maps.limits import evidence_line, hazard_limits, structure_limits
from .style import compact_style, frame, north_arrow, pyplot, scale_bar

PAGE_INCHES = (297.0 / 25.4, 210.0 / 25.4)  # A4 landscape
SHEET_DPI = 300
TITLE_MAX = 80
MAP_PIXELS = 2400  # the class map is drawn with at most this many pixels a side; the areas count every cell
WRITER = "sfe figures map-sheet"
HAZARD_TITLE = "Structural fire hazard"
STRUCTURE_TITLE = "Vegetation structure types"
HAZARD_RULES = "Hazard rules: Fernandes (2009), Ann. For. Sci. 66, 415, doi:10.1051/forest/2009013."
NOT_RECORDED = "not recorded"
NAMES_LISTED = 6  # training landscapes named on the sheet
LABEL_CHARS = 50  # a class label longer than this goes on two lines
CHAR_EM = 0.48  # the mean width of a character in em, to wrap text to a column
LIMIT_SIZES = (7.5, 7.0, 6.5, 6.0)  # the limits box takes the largest size at which every limit fits
LIMITS_BOX = (0.04, 0.07, 0.2)  # the limits box: its bottom, its least and its greatest height (figure height)
MAP_TOP, MAP_GAP = 0.87, 0.03  # the top of the map, and the gap between the map and the limits box
RIGHT_SCALES = (1.0, 0.93, 0.87, 0.8)  # the right column's text takes the largest scale at which it all fits
GAP = 0.012  # the gap between two blocks of the right column, in figure height
CUT_WARNING = "{lines} line(s) of text did not fit on the sheet at its smallest size and were left out"
HA_X, SHARE_X = 0.93, 0.965  # the right edges of the hectare and per-cent columns, in figure width


_Item = tuple[str, float, str, str, float]  # a text of a column: text, size, weight, colour, indent


@dataclass(frozen=True)
class SheetClass:
    """One class of the map: value, label, colour and area (``share`` of the classified cells, 0-1)."""

    value: int
    label: str
    colour: str
    cells: int
    hectares: float
    share: float


@dataclass(frozen=True)
class Sheet:
    """Everything a map sheet shows, read from the product and its records."""

    title: str
    kind: str  # "hazard" or "structure"
    subtitle: str
    classes: tuple[SheetClass, ...]
    no_data_ha: float | None  # cells inside the study area without a class, when the records tell
    inputs: tuple[tuple[str, str], ...]
    test_line: str
    test_notes: tuple[str, ...]
    limits: tuple[str, ...]
    limits_note: str | None
    sources: tuple[str, ...]
    footer: str
    class_raster: str
    outline: tuple[str, str | None] | None  # the study area's file and layer

    @property
    def total_hectares(self) -> float:
        return sum(entry.hectares for entry in self.classes)


def _record(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path} is not a readable product record: {exc}") from exc
    if not isinstance(found, dict):
        raise ConfigError(f"{path} is not a product record (not a JSON object)")
    return found


def _upstream(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record of the structure map a hazard map was made from, when it is still there."""
    path = record.get("structure_sidecar")
    if not path or not Path(str(path)).is_file():
        return {}
    try:
        return _record(Path(str(path)))
    except ConfigError:
        return {}


def product_kind(record: Mapping[str, Any]) -> str | None:
    """``hazard`` for the record of a hazard map, ``structure`` for a structure map with a types raster, else None."""
    if "cover_cut" in record:
        return "hazard"
    return "structure" if record.get("types_raster") else None


def default_title(record: Mapping[str, Any]) -> str:
    """``Structural fire hazard, {area}, {year}`` (or the structure types), from the record; the parts it lacks left out."""
    head = HAZARD_TITLE if product_kind(record) == "hazard" else STRUCTURE_TITLE
    area = record.get("area")
    name = (area.get("name") or area.get("layer")) if isinstance(area, Mapping) else None
    return ", ".join(str(part) for part in (head, name, record.get("year")) if part)


def _class_raster(path: Path) -> tuple[np.ndarray, Any, str, int | None, dict[int, tuple[int, ...]], dict[int, str]]:
    """The classes of an 8-bit class raster: grid, transform, CRS, no-data value, colour table and class names."""
    import rasterio  # noqa: PLC0415
    from rasterio.errors import RasterioIOError  # noqa: PLC0415

    try:
        with rasterio.open(path) as source:
            if source.count != 1 or source.dtypes[0] != "uint8":
                raise ConfigError(f"{path} is not a class raster (one 8-bit band): the sheet draws classes")
            grid = source.read(1)
            try:
                colours = {int(k): tuple(int(c) for c in v) for k, v in source.colormap(1).items()}
            except ValueError:
                colours = {}
            tags = source.tags(1)
            names = {int(key[6:]): text for key, text in tags.items() if key.startswith("CLASS_") and key[6:].isdigit()}
            nodata = None if source.nodata is None else int(source.nodata)
            return grid, source.transform, source.crs.to_string() if source.crs else "", nodata, colours, names
    except RasterioIOError as exc:
        raise ConfigError(f"{path} is not a readable raster: {exc}") from exc


def _classes(grid: np.ndarray, cell_ha: float, nodata: int | None, colours: Mapping[int, Sequence[int]],
             names: Mapping[int, str]) -> tuple[SheetClass, ...]:
    """The named classes and any other value present (no data left out), with cells, hectares and shares."""
    counts = np.bincount(grid.ravel(), minlength=256)
    values = sorted({*names, *(int(v) for v in np.flatnonzero(counts))} - ({nodata} if nodata is not None else set()))
    classified = int(sum(counts[v] for v in values))
    return tuple(
        SheetClass(value, names.get(value, f"class {value}"), hex_colour(colours.get(value, (195, 194, 183))),
                   int(counts[value]), float(counts[value]) * cell_ha,
                   float(counts[value]) / classified if classified else 0.0)
        for value in values
    )


def _first(key: str, *records: Mapping[str, Any]) -> Any:
    return next((record[key] for record in records if record.get(key) not in (None, "", [], {})), None)


def _model_text(record: Mapping[str, Any], upstream: Mapping[str, Any]) -> str:
    """The model as its record names it: a model folder by its name, family and record sha256, else the file."""
    folder = _first("model_folder", record, upstream)
    if isinstance(folder, Mapping) and folder.get("path"):
        digest = str(folder.get("model_sha256") or "")
        return (f"{Path(str(folder['path'])).name} (family {folder.get('family') or NOT_RECORDED}"
                + (f"; record sha256 {digest[:8]})" if digest else ")"))
    model, model_file = _first("model", record, upstream), _first("model_file", record, upstream)
    if isinstance(model, Mapping):
        return f"{model.get('id') or NOT_RECORDED} (family {model.get('family') or NOT_RECORDED})"
    named = Path(str(model_file)).name if model_file else "trained for this map"
    return f"{named} (family {model or NOT_RECORDED})"


def _embeddings(record: Mapping[str, Any], upstream: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    found = _first("embeddings", record, upstream)
    return [entry for entry in found if isinstance(entry, Mapping)] if isinstance(found, list) else []


def _inputs(kind: str, record: Mapping[str, Any], upstream: Mapping[str, Any]) -> list[tuple[str, str]]:
    year = _first("year", record, upstream)
    area = _first("area", record, upstream)
    rows = [("Year", str(year) if year else NOT_RECORDED)]
    grid = _first("crs", record, upstream) or NOT_RECORDED
    if isinstance(area, Mapping):
        km2, cells = area.get("km2"), area.get("cells_inside")
        size = f"{float(km2):,.2f} km², " if km2 is not None else ""
        count = f"{int(cells):,} cells inside; " if cells is not None else ""
        named = area.get("name") or area.get("layer") or NOT_RECORDED
        rows.append(("Study area", f"{named}: {size}{count}grid {grid}"))
    elif _first("bbox_wgs84", record, upstream):
        box = ", ".join(f"{float(v):g}" for v in _first("bbox_wgs84", record, upstream))
        rows.append(("Box", f"{box} (west, south, east, north in degrees); grid {grid}"))
    rows.append(("Model", _model_text(record, upstream)))
    typology = _first("typology", record, upstream)
    typology_id = typology.get("id") if isinstance(typology, Mapping) else typology
    rows.append(("Typology", str(typology_id) if typology_id else f"{NOT_RECORDED} with this model"))
    embeddings = _embeddings(record, upstream)
    text = "; ".join(f"{entry.get('source') or 'other inputs'} ({entry.get('columns')} bands)" for entry in embeddings)
    rows.append(("Embeddings", f"{text}, year {year}" if text and year else text or NOT_RECORDED))
    training = _first("training_landscapes", record, upstream)
    if isinstance(training, list) and training:
        names = ", ".join(str(name) for name in training[:NAMES_LISTED]) + (", ..." if len(training) > NAMES_LISTED else "")
        rows.append(("Trained on", f"{len(training)} LiDAR landscapes: {names}"))
    if kind == "hazard":
        forest = record.get("forest") or record.get("land_cover") or {}
        source = Path(str(forest.get("path") or "")).name or NOT_RECORDED
        table = Path(str(forest["table"])).name if forest.get("table") else "the package's built-in rule"
        digest = f" (sha256 {str(forest['table_sha256'])[:8]})" if forest.get("table_sha256") else ""
        rows.append(("Forest types", f"{forest.get('layer') or NOT_RECORDED} ({forest.get('field') or NOT_RECORDED}) "
                                     f"from {source}, through {table}{digest}"))
        rows.append(("Thresholds", f"closed canopy from cover {float(record['cover_cut']):g}; tall stands from "
                                   f"{float(record.get('height_cut', 0.0)):g} m"))
    return rows


def _sources(kind: str, record: Mapping[str, Any], upstream: Mapping[str, Any]) -> list[str]:
    """The attribution lines: the records' own, then the embeddings, the LiDAR and the forest layer.

    A record's own line for ``embeddings``, ``lidar`` or ``forest types`` (any case) replaces the sheet's line
    of that kind; the hazard rules are cited on every hazard sheet, as they are not a source a record credits.
    """
    lines: list[str] = []
    stated = _first("attributions", record, upstream)
    entries = [entry for entry in stated if isinstance(entry, Mapping)] if isinstance(stated, list) else []
    for entry in entries:
        lines.append(f"{entry.get('what') or 'Source'}: {entry.get('name') or NOT_RECORDED}; "
                     f"licence {licence_text(entry.get('licence'), NOT_RECORDED)}.")
    said = {str(entry.get("what") or "").lower() for entry in entries}
    if "embeddings" not in said:
        embeddings = _embeddings(record, upstream)
        lines += [f"Embeddings: {e.get('source') or 'other inputs'}, {e.get('by') or NOT_RECORDED}; licence "
                  f"{licence_text(e.get('licence'), NOT_RECORDED)}." for e in embeddings] or [
                      f"Embeddings: {NOT_RECORDED}."]
    if "lidar" not in said:
        training = _first("training_landscapes", record, upstream)
        count = len(training) if isinstance(training, list) else 0
        lines.append(f"LiDAR: the {count} training landscapes of the model; their providers and licences are not "
                     "recorded with this model." if count else f"LiDAR: the training landscapes are {NOT_RECORDED}.")
    if kind == "hazard" and "forest types" not in said:
        forest = record.get("forest") or record.get("land_cover") or {}
        declares = forest.get("table_declares") or {}
        credit = declares.get("attribution") or "attribution as its publisher requires"
        source = Path(str(forest.get("path") or "")).name or NOT_RECORDED
        lines.append(f"Forest types: {forest.get('layer') or NOT_RECORDED} ({source}); "
                     f"{credit}; licence {licence_text(declares.get('licence'), NOT_RECORDED)}.")
    if kind == "hazard":
        lines.append(HAZARD_RULES)
    return lines


def _limits(kind: str, record: Mapping[str, Any], test: Mapping[str, Any] | None) -> tuple[list[str], str | None]:
    """The product's limits, or those of its kind for a record that carries none (with a note saying so)."""
    if isinstance(record.get("limits"), list) and record["limits"]:
        return [str(line) for line in record["limits"]], None
    note = "This product's record carries no limits (an earlier version made it); these are the limits of its kind."
    if kind == "structure":
        return structure_limits(test), note
    forest = record.get("forest") or record.get("land_cover") or {}
    table = Path(str(forest["table"])).name if forest.get("table") else "the package's built-in rule"
    return hazard_limits(test, layer=str(forest.get("layer") or NOT_RECORDED),
                         field=str(forest.get("field") or NOT_RECORDED), table=table), note


def _sentence(text: str) -> str:
    """A note as a sentence: a capital first and a full stop at the end ("few landscapes: wide ranges")."""
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")


def sheet_content(map_path: str | Path, title: str | None = None) -> Sheet:
    """What the sheet of a hazard or structure GeoTIFF shows; ConfigError (exit 2) when its record is missing."""
    from .. import __version__  # noqa: PLC0415

    path = Path(map_path)
    if not path.is_file():
        raise ConfigError(f"{path} not found: give a GeoTIFF written by sfe map hazard or sfe map predict")
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise ConfigError(f"{path} has no sidecar: the sheet needs the product record")
    record = _record(sidecar)
    kind = product_kind(record)
    if kind is None:
        raise ConfigError(f"{sidecar} is not the record of a hazard map or of a structure map with its types raster")
    upstream = _upstream(record) if kind == "hazard" else {}
    raster = path if kind == "hazard" else path.with_name(str(record["types_raster"]))
    if not raster.is_file():
        raise ConfigError(f"{raster} not found: the sheet of a structure map draws its types raster")
    grid, transform, _crs, nodata, colours, names = _class_raster(raster)
    cell_ha = abs(float(transform.a) * float(transform.e)) / 1e4
    classes = _classes(grid, cell_ha, nodata, colours, names)
    outside = _first("cells_outside_area", record, upstream)
    classified = sum(entry.cells for entry in classes)
    no_data_ha = max(0, grid.size - int(outside) - classified) * cell_ha if outside is not None else None
    title = (title or "").strip() or default_title(record)
    if len(title) > TITLE_MAX:
        raise ConfigError(f"the title has {len(title)} characters; at most {TITLE_MAX} fit on the sheet")
    test = _first("test", record, upstream)
    test = test if isinstance(test, Mapping) else None
    notes = [_sentence(str(text)) for text in (test or {}).get("warnings", []) or []]
    training = _first("training_landscapes", record, upstream)
    tested = [str(name) for name in test["landscapes"]] if test and isinstance(test.get("landscapes"), list) else []
    if tested and not (isinstance(training, list) and set(tested) == {str(name) for name in training}):
        notes.append("Landscapes: " + ", ".join(tested) + ".")  # only when the inputs' "Trained on" does not say it
    limits, limits_note = _limits(kind, record, test)
    cell = float(record.get("cell_size_m") or abs(float(transform.a)))
    subtitle = (f"Groups of Fernandes (2009) on {cell:g} m cells, from the predicted canopy cover and height and the "
                "forest type of each cell." if kind == "hazard" else
                f"Structure types on {cell:g} m cells, predicted from satellite embeddings by a model calibrated on "
                "airborne LiDAR.")
    area = _first("area", record, upstream)
    outline = (str(area["path"]), area.get("layer")) if isinstance(area, Mapping) and area.get("path") else None
    return Sheet(
        title=title, kind=kind, subtitle=subtitle, classes=classes, no_data_ha=no_data_ha,
        inputs=tuple(_inputs(kind, record, upstream)), test_line=evidence_line(test), test_notes=tuple(notes),
        limits=tuple(limits), limits_note=limits_note, sources=tuple(_sources(kind, record, upstream)),
        footer=f"Made by {WRITER} from {path.name}, structure-from-embeddings {__version__}.",
        class_raster=str(raster), outline=outline,
    )


class _Column:
    """Text set from the top of a column down, in figure coordinates, wrapped to the column's width.

    A line that would fall below the floor is not drawn but counted in ``cut``.
    """

    def __init__(self, fig: Any, x: float, width: float, top: float, floor: float) -> None:
        self.fig, self.x, self.width, self.y, self.floor = fig, x, width, top, floor
        self.cut = 0

    def _chars(self, size: float, indent: float) -> int:
        return max(20, int((self.width - indent) * PAGE_INCHES[0] * 72.0 / (size * CHAR_EM)))

    def text(self, text: str, *, size: float = 7.5, weight: str = "normal", colour: str = INK, indent: float = 0.0,
             gap: float = 1.32) -> None:
        step = size * gap / 72.0 / PAGE_INCHES[1]
        lines = textwrap.wrap(text, self._chars(size, indent)) or [""]
        for number, line in enumerate(lines):
            if self.y - step < self.floor:
                self.cut += len(lines) - number
                return
            self.fig.text(self.x + indent, self.y, line, fontsize=size, fontweight=weight, color=colour, va="top")
            self.y -= step

    def scale(self, items: Sequence[_Item | None], scales: Sequence[float], gap: float = 1.32) -> float:
        """The first of ``scales`` at which ``items`` (None: a gap) fit above the floor, wrapped; else the last."""
        for scale in scales:
            height = sum(GAP if item is None else len(textwrap.wrap(item[0], self._chars(item[1] * scale, item[4]))
                                                          or [""]) * item[1] * scale * gap / 72.0 / PAGE_INCHES[1]
                         for item in items)
            if self.y - height >= self.floor:
                return scale
        return scales[-1]

    def fitting(self, texts: Sequence[str], sizes: Sequence[float], gap: float = 1.32) -> float:
        """The first of ``sizes`` at which ``texts`` fit above the floor, wrapped; else the last of them."""
        for size in sizes:
            step = size * gap / 72.0 / PAGE_INCHES[1]
            lines = sum(len(textwrap.wrap(text, self._chars(size, 0.0)) or [""]) for text in texts)
            if self.y - lines * step >= self.floor:
                return size
        return sizes[-1]

    def space(self, amount: float = 0.012) -> None:
        self.y -= amount


def _right_items(sheet: Sheet) -> list[_Item | None]:
    """The right column under the classes, from the no-data line to the sources: (text, size, weight, colour,
    indent) per text, None for the gap between two blocks."""
    items: list[_Item | None] = []
    if sheet.no_data_ha:  # a zero is not shown
        items.append((f"No data inside the study area: {sheet.no_data_ha:,.1f} ha", 7.0, "normal", MUTED, 0.025))
    items += [None, ("Inputs", 9.0, "semibold", INK, 0.0)]
    items += [(f"{label}: {text}", 7.5, "normal", INK, 0.0) for label, text in sheet.inputs]
    evidence = [line for line in (sheet.test_line,) if line not in sheet.limits]  # each fact once: L4 is a limit
    if evidence or sheet.test_notes:
        items += [None, ("Evidence recorded with the model", 9.0, "semibold", INK, 0.0)]
        items += [(line, 7.5, "normal", INK, 0.0) for line in evidence]
        items += [(note, 7.0, "normal", INK2, 0.0) for note in sheet.test_notes]
    items += [None, ("Sources and licences", 9.0, "semibold", INK, 0.0)]
    items += [(line, 6.8, "normal", INK2, 0.0) for line in sheet.sources]
    return items


def _draw_map(ax: Any, sheet: Sheet) -> None:
    """The classes with their colours (no data transparent), the study-area outline, scale bar and north arrow."""
    grid, transform, crs, nodata, colours, _names = _class_raster(Path(sheet.class_raster))
    step = max(1, int(np.ceil(max(grid.shape) / MAP_PIXELS)))
    lut = np.zeros((256, 4), dtype=np.uint8)
    for value, rgba in colours.items():
        lut[value] = (*rgba[:3], 255)
    for entry in sheet.classes:
        lut[entry.value] = (*(int(entry.colour[i:i + 2], 16) for i in (1, 3, 5)), 255)
    if nodata is not None:
        lut[nodata] = (0, 0, 0, 0)
    left, top = float(transform.c), float(transform.f)
    extent = (left, left + grid.shape[1] * float(transform.a), top + grid.shape[0] * float(transform.e), top)
    ax.set_facecolor(SURFACE)
    ax.imshow(lut[grid[::step, ::step]], extent=extent, interpolation="nearest", zorder=1)
    if sheet.outline is not None:
        try:
            from ..geo.area import read_area, reproject  # noqa: PLC0415

            area = read_area(*sheet.outline)
            geometry = reproject(area.geometry, area.crs, crs)[0]
            for polygon in getattr(geometry, "geoms", [geometry]):
                for ring in (polygon.exterior, *polygon.interiors):
                    xs, ys = ring.xy
                    ax.plot(xs, ys, color=INK, linewidth=0.7, zorder=3)
        except (ConfigError, OSError, ValueError):
            pass  # the outline is a guide: a study area moved since the map was made is left out
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_anchor("NW")
    frame(ax)
    scale_bar(ax, extent)
    north_arrow(ax)


def _share_text(entry: SheetClass) -> str:
    """The per cent of a class with one decimal; a class with cells that rounds to 0.0 reads <0.1."""
    share = 100.0 * entry.share
    return "<0.1" if entry.cells and round(share, 1) == 0.0 else f"{share:.1f}"


def _limits_height(texts: Sequence[str]) -> float:
    """The height of the limits box that holds its heading and ``texts`` at the size they are set in, within
    the least and greatest heights of ``LIMITS_BOX``: a sheet with two limits gives its map the rest."""
    bottom, least, most = LIMITS_BOX
    column = _Column(None, 0.047, 0.545, bottom + most - 0.012 - _step(9.0), bottom + 0.005)
    size = column.fitting(texts, LIMIT_SIZES)
    lines = sum(len(textwrap.wrap(text, column._chars(size, 0.0)) or [""]) for text in texts)
    return min(max(0.012 + _step(9.0) + lines * _step(size) + 0.01, least), most)


def _step(size: float, gap: float = 1.32) -> float:
    """The height of one line of ``size`` points, in figure height."""
    return size * gap / 72.0 / PAGE_INCHES[1]


def compose(sheet: Sheet) -> Any:
    """The figure of a sheet, one A4 landscape page (call inside ``compact_style``)."""
    plt = pyplot()
    fig = plt.figure(figsize=PAGE_INCHES, facecolor="white")
    fig.text(0.035, 0.955, sheet.title, fontsize=15, fontweight="semibold", color=INK, va="top")
    lead = _Column(fig, 0.035, 0.6, 0.915, 0.872)
    lead.text(sheet.subtitle, size=8.5, colour=INK2)
    numbered = [f"{number}. {line}" for number, line in enumerate(sheet.limits, 1)]
    limits = [*numbered, *([sheet.limits_note] if sheet.limits_note else [])]
    box_top = LIMITS_BOX[0] + _limits_height(limits)
    ax = fig.add_axes((0.035, box_top + MAP_GAP, 0.565, MAP_TOP - box_top - MAP_GAP))
    _draw_map(ax, sheet)
    right = _Column(fig, 0.64, 0.325, 0.87, 0.04)
    right.text("Classes and area", size=9, weight="semibold")
    right.space(0.004)
    for label, x in (("ha", HA_X), ("%", SHARE_X)):
        fig.text(x, right.y, label, fontsize=7.5, color=MUTED, ha="right", va="top")
    right.space(0.022)
    for entry in sheet.classes:
        fig.add_artist(plt.Rectangle((0.64, right.y - 0.016), 0.012, 0.016, transform=fig.transFigure,
                                     facecolor=entry.colour, edgecolor=AXIS, linewidth=0.4))
        wrapped = textwrap.wrap(entry.label[:1].upper() + entry.label[1:], LABEL_CHARS) or [""]
        fig.text(0.66, right.y - 0.001, "\n".join(wrapped), fontsize=7.5, color=INK, va="top", linespacing=1.15)
        fig.text(HA_X, right.y - 0.001, f"{entry.hectares:,.1f}", fontsize=7.5, color=INK, ha="right", va="top")
        fig.text(SHARE_X, right.y - 0.001, _share_text(entry), fontsize=7.5, color=INK, ha="right", va="top")
        right.space(0.024 + 0.015 * (len(wrapped) - 1))
    for text, x, align in (("Total with a class", 0.66, "left"), (f"{sheet.total_hectares:,.1f}", HA_X, "right"),
                           ("100.0", SHARE_X, "right")):
        fig.text(x, right.y, text, fontsize=7.5, fontweight="semibold", color=INK, ha=align, va="top")
    right.space(0.02)
    items = _right_items(sheet)
    scale = right.scale(items, RIGHT_SCALES)
    for item in items:
        if item is None:
            right.space(GAP)
        else:
            text, size, weight, colour, indent = item
            right.text(text, size=size * scale, weight=weight, colour=colour, indent=indent)
    fig.add_artist(plt.Rectangle((0.035, LIMITS_BOX[0]), 0.565, box_top - LIMITS_BOX[0], transform=fig.transFigure,
                                 facecolor=WASH, edgecolor=AXIS, linewidth=0.6, zorder=0))
    box = _Column(fig, 0.047, 0.545, box_top - 0.012, LIMITS_BOX[0] + 0.005)
    box.text("Limits of this map", size=9, weight="semibold")
    size = box.fitting(limits, LIMIT_SIZES)
    for line in numbered:
        box.text(line, size=size)
    if sheet.limits_note:
        box.text(sheet.limits_note, size=min(size, 7.0), colour=MUTED)
    fig.text(0.035, 0.017, sheet.footer, fontsize=6.5, color=MUTED, va="bottom")
    fig.sheet_cut = right.cut + box.cut  # lines that did not fit even at the smallest size: draw_sheet reports them
    return fig


def _save_page(fig: Any, path: Path, title: str, command: str) -> Path:
    """One page at ``SHEET_DPI`` through ``<name>.part``, without a creation date (a redrawn sheet keeps its bytes)."""
    from .. import __version__  # noqa: PLC0415

    software = f"structure-from-embeddings {__version__}"
    fmt = path.suffix.lstrip(".").lower()
    metadata = ({"Creator": software, "Title": title, "Subject": command, "CreationDate": None} if fmt == "pdf"
                else {"Software": software, "Source": command, "Title": title})
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as part, part.open("wb") as part_file:
        fig.savefig(part_file, format=fmt, dpi=SHEET_DPI, metadata=metadata, facecolor="white")
    return path


def draw_sheet(sheet: Sheet, pdf: str | Path, *, command: str = WRITER) -> tuple[Path, Path, int]:
    """Write the sheet as ``pdf`` (one page) and as a PNG beside it; return both paths and the number of text
    lines that did not fit on the page (0: every line is drawn)."""
    pdf = Path(pdf)
    if pdf.suffix.lower() != ".pdf":
        raise ConfigError(f"the sheet is written as a PDF: give an output ending in .pdf, not {pdf.name}")
    with compact_style():
        fig = compose(sheet)
        try:
            written = (_save_page(fig, pdf, sheet.title, command),
                       _save_page(fig, pdf.with_suffix(".png"), sheet.title, command), int(fig.sheet_cut))
        finally:
            pyplot().close(fig)
    return written


__all__ = [
    "CUT_WARNING",
    "HAZARD_RULES",
    "HAZARD_TITLE",
    "MAP_PIXELS",
    "PAGE_INCHES",
    "SHEET_DPI",
    "STRUCTURE_TITLE",
    "TITLE_MAX",
    "WRITER",
    "Sheet",
    "SheetClass",
    "compose",
    "default_title",
    "draw_sheet",
    "product_kind",
    "sheet_content",
]
