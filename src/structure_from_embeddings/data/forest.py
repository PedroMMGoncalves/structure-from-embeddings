"""Forest-type mapping: any polygon layer, one of its fields, and a table from its values to types.

A mapping table is a UTF-8 CSV with the columns ``value`` and ``hazard_type`` (and
optionally ``label``), after any number of ``#`` comment lines. A comment
``# key: text`` declares something about the table: ``layer`` and ``field``
name the layer and field it was written for, which is how a ready-made table
(in ``data/mappings``, ``mappings_dir``) is found for a field. Values are compared as text; a
type is one of the types the caller allows, or ``none`` for a value that is
not a forest type. A value with an empty type is listed but not mapped yet.

``dominant_values`` lays a polygon layer in any CRS on a cell grid: the
polygons that touch the grid are read, reprojected as vectors to the grid's
CRS, and rasterised in file order at the centres of 10 m pixels aligned with
the cells; each cell takes the value that covers most of its pixels, ties
going to the first value in sorted order (the rule of the land-cover reader,
``data.landcover.dominant_classes``, for any layer and field).

``layer_stamp`` is the identity of a layer as these readers see it (CRS,
geometries, values of the field, order), for the stamps of a run folder.

``write_forest_table`` writes the table of a layer's field for a user to
fill (``sfe map forest-table``): one row per value with its hectares
(``value_areas``, on an equal-area projection centred on the polygons),
largest first, the types pre-filled from a shipped table that declares the
field, and the types already filled in an earlier copy of the table kept.

Nothing here knows a country, a land-cover map or the hazard rules: the
caller passes the types it allows.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import ConfigError, DataError
from ..base.files import atomic_path
from .landcover import class_fractions, same_crs

NOT_A_FOREST_TYPE = "none"
FOREST_PIXEL_M = 10.0
NULL_VALUE = "(no value)"  # the text of a polygon whose field is empty
STAMP_CHUNK = 50_000  # features read at a time by layer_stamp
TABLE_TITLE = "structure-from-embeddings forest-type mapping table"
TABLE_HEADER = ("value", "area_ha", "hazard_type", "label")  # the columns a written table has, in order
AREA_RULE = ("hectares of the polygons, clipped to the study area when one is given, on a Lambert azimuthal "
             "equal-area projection centred on them")
CHUNK_FEATURES = 100_000  # polygons read at a time when the areas of a table are summed
MANY_VALUES = 500  # a field with more distinct values than this gets a warning


@dataclass(frozen=True)
class ForestTable:
    """A mapping table as read: value -> type (``none`` included), labels, declarations and its sha256."""

    path: str
    sha256: str
    types: dict[str, str]
    labels: dict[str, str] = field(default_factory=dict)
    declares: dict[str, str] = field(default_factory=dict)
    unfilled: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return Path(self.path).name


def _split_comments(text: str) -> tuple[dict[str, str], str]:
    """The ``# key: text`` declarations of the leading comment lines, and the CSV after them."""
    declares: dict[str, str] = {}
    lines = text.splitlines()
    first = 0
    while first < len(lines) and (lines[first].lstrip().startswith("#") or not lines[first].strip()):
        comment = lines[first].lstrip().lstrip("#").strip()
        key, colon, value = comment.partition(":")
        if colon and key.strip() and " " not in key.strip():
            declares[key.strip().lower()] = value.strip()
        first += 1
    return declares, "\n".join(lines[first:])


def _table_text(path: Path, raw: bytes) -> str:
    """The text of a mapping table, UTF-8 with or without a byte-order mark; ConfigError (exit 2) otherwise.

    No other encoding is guessed: a code page read as another one would turn
    values into others without notice, and which code page a spreadsheet
    used depends on the computer that saved it.
    """
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        line = raw[: exc.start].count(b"\n") + 1
        raise ConfigError(
            f"the mapping table {path} is not UTF-8 text (line {line}): save it as 'CSV UTF-8 (comma "
            "delimited)' in a spreadsheet, or with the encoding UTF-8 in a text editor"
        ) from exc


def table_declarations(path: str | Path) -> dict[str, str]:
    """The declarations of a mapping table (``layer``, ``field``, ...), without reading its rows."""
    path = Path(path)
    declares, _body = _split_comments(_table_text(path, path.read_bytes()))
    return declares


def read_table(path: str | Path, allowed: Collection[str]) -> ForestTable:
    """Read and check a mapping table; ConfigError (exit 2) for a missing column or an unknown type.

    ``allowed`` holds the types the caller knows; ``none`` is always allowed.
    Types are compared in lower case. A comma or a semicolon separates the
    columns (spreadsheets in some locales write semicolons). The text is
    UTF-8, with or without a byte-order mark; a table in another encoding is
    refused with the way to save it as UTF-8.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"mapping table not found: {path}")
    raw = path.read_bytes()
    declares, body = _split_comments(_table_text(path, raw))
    header = body.splitlines()[0] if body.strip() else ""
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(io.StringIO(body), delimiter=delimiter)
    columns = [name.strip().lower() for name in reader.fieldnames or []]
    if "value" not in columns or "hazard_type" not in columns:
        raise ConfigError(f"the mapping table {path} needs the columns value and hazard_type "
                          f"(it has: {', '.join(columns) or 'none'})")
    known = {name.lower() for name in allowed} | {NOT_A_FOREST_TYPE}
    types: dict[str, str] = {}
    labels: dict[str, str] = {}
    unfilled: list[str] = []
    unknown: set[str] = set()
    for row in reader:
        cells = {name.strip().lower(): (text or "").strip() for name, text in row.items() if name is not None}
        value, kind = cells.get("value", ""), cells.get("hazard_type", "").lower()
        if not value:
            continue
        if cells.get("label"):
            labels[value] = cells["label"]
        if not kind:
            unfilled.append(value)
            continue
        if kind not in known:
            unknown.add(kind)
            continue
        if types.get(value, kind) != kind:
            raise ConfigError(f"the mapping table {path} gives {value!r} two types: {types[value]} and {kind}")
        types[value] = kind
    if unknown:
        raise ConfigError(f"The mapping table has unknown hazard types: {', '.join(sorted(unknown))}; "
                          f"allowed: {', '.join(sorted(known - {NOT_A_FOREST_TYPE}))}, {NOT_A_FOREST_TYPE}")
    return ForestTable(str(path), hashlib.sha256(raw).hexdigest(), types, labels, declares,
                       tuple(v for v in unfilled if v not in types))


def mappings_dir() -> Path:
    """The folder of the mapping tables shipped with the package (``data/mappings``).

    A function, not a constant: the folder depends on where the package is installed.
    """
    return Path(__file__).resolve().parent / "mappings"


def ready_made_tables() -> list[Path]:
    """The mapping tables shipped with the package, in name order."""
    return sorted(mappings_dir().glob("*.csv"))


def ready_made_for(field_name: str) -> Path | None:
    """The first shipped table that declares ``field_name``, or None."""
    for path in ready_made_tables():
        if table_declarations(path).get("field") == field_name:
            return path
    return None


def layer_fields(path: str | Path, layer: str | None = None) -> tuple[str, str | None, list[str]]:
    """The layer name (the first when None), its CRS (None when it has none) and its fields."""
    import pyogrio  # noqa: PLC0415
    from pyogrio.errors import DataLayerError, DataSourceError  # noqa: PLC0415

    path = Path(path)
    if not path.exists():
        raise ConfigError(f"forest layer not found: {path}")
    try:
        name = layer if layer is not None else str(pyogrio.list_layers(path)[0][0])
        info = pyogrio.read_info(path, layer=name)
    except (DataSourceError, DataLayerError, IndexError) as exc:
        raise ConfigError(f"{path} is not a readable polygon layer: {exc}") from exc
    crs = info.get("crs")
    return name, (str(crs) if crs else None), [str(f) for f in info["fields"]]


def resolve_mapping(
    path: str | Path, layer: str | None, field_name: str | None, table: str | Path | None
) -> tuple[str, str, Path, bool]:
    """Layer, field and table of a forest layer, the gaps filled from the shipped tables.

    Without ``field_name`` the field is the first one a shipped table declares;
    without ``table`` it is the shipped table that declares the field. The last
    item says whether the table is a shipped one. ConfigError when a gap
    cannot be filled or the field is not in the layer.
    """
    name, crs, fields = layer_fields(path, layer)
    if crs is None:
        raise ConfigError(f"{path} ({name}) has no coordinate system: define one, then run again")
    if field_name is None:
        declared = [table_declarations(p).get("field") for p in ready_made_tables()]
        found = [f for f in declared if f in fields]
        if not found:
            raise ConfigError(f"give --forest-field: no shipped mapping table declares a field of {name} "
                              f"(its fields: {', '.join(fields)})")
        field_name = str(found[0])
    if field_name not in fields:
        raise ConfigError(f"Field {field_name} not found in {name} (its fields: {', '.join(fields)})")
    if table is not None:
        return name, field_name, Path(table), False
    shipped = ready_made_for(field_name)
    if shipped is None:
        raise ConfigError(f"give --forest-table: no shipped mapping table declares the field {field_name}")
    return name, field_name, shipped, True


def _as_text(values: Any) -> list[str]:
    """Field values as the text a table compares them with: integers without a decimal point, nulls named."""
    import pandas as pd  # noqa: PLC0415

    series = pd.Series(values)
    if pd.api.types.is_integer_dtype(series):
        return [str(int(v)) for v in series]
    out = []
    for value in series:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            out.append(NULL_VALUE)
        elif isinstance(value, (float, np.floating)) and float(value).is_integer():
            out.append(str(int(value)))
        else:
            text = str(value).strip()
            out.append(text if text else NULL_VALUE)
    return out


def layer_stamp(path: str | Path, layer: str, field_name: str) -> str:
    """The identity of what a layer gives a forest mapping: its CRS and each feature's geometry and value, in order.

    Read through the features, not the file's bytes: a GeoPackage written
    again from the same features (an export of a layer at each run) records
    another creation time and has other bytes, but the same stamp. Another
    geometry, value of ``field_name`` (as the text a table compares), feature
    order (polygons are drawn in file order) or CRS gives another stamp. The
    layer is read in chunks of ``STAMP_CHUNK`` features.
    """
    import pyogrio  # noqa: PLC0415

    name, crs, fields = layer_fields(path, layer)
    if field_name not in fields:
        raise ConfigError(f"Field {field_name} not found in {name} (its fields: {', '.join(fields)})")
    digest = hashlib.sha256(f"crs {crs}\n".encode())
    skip = 0
    while True:
        _meta, _fids, geometries, columns = pyogrio.raw.read(
            path, layer=name, columns=[field_name], skip_features=skip, max_features=STAMP_CHUNK)
        for geometry, text in zip(geometries, _as_text(columns[0]), strict=True):
            shape = b"" if geometry is None else bytes(geometry)
            value = text.encode("utf-8")
            digest.update(len(shape).to_bytes(8, "little") + shape + len(value).to_bytes(8, "little") + value)
        if len(geometries) < STAMP_CHUNK:
            return "features:" + digest.hexdigest()
        skip += len(geometries)


def dominant_values(
    path: str | Path,
    *,
    layer: str,
    field_name: str,
    left: float,
    top: float,
    n_rows: int,
    n_cols: int,
    cell_m: float,
    crs: str,
) -> np.ndarray:
    """The dominant value of ``field_name`` in each cell of a grid in ``crs``; ``""`` where no polygon lies.

    DataError (exit 3) when no polygon of the layer touches the grid.
    """
    import pyogrio  # noqa: PLC0415
    from rasterio.features import rasterize  # noqa: PLC0415
    from rasterio.transform import Affine  # noqa: PLC0415
    from rasterio.warp import transform_bounds  # noqa: PLC0415

    name, layer_crs, fields = layer_fields(path, layer)
    if layer_crs is None:
        raise ConfigError(f"{path} ({name}) has no coordinate system: define one, then run again")
    if field_name not in fields:
        raise ConfigError(f"Field {field_name} not found in {name} (its fields: {', '.join(fields)})")
    bounds = (left, top - n_rows * cell_m, left + n_cols * cell_m, top)
    same = same_crs(crs, layer_crs)
    box = bounds if same else transform_bounds(crs, layer_crs, *bounds, densify_pts=21)
    polygons = pyogrio.read_dataframe(path, layer=name, bbox=box, columns=[field_name])
    polygons = polygons[polygons.geometry.notna() & ~polygons.geometry.is_empty]
    if polygons.empty:
        raise DataError(f"No forest polygon intersects the study area ({name} in {path})")
    if not same:
        polygons = polygons.to_crs(crs)
    values = _as_text(polygons[field_name].to_numpy())
    codes = sorted(set(values))
    index = {code: i + 1 for i, code in enumerate(codes)}
    factor = round(cell_m / FOREST_PIXEL_M)
    if factor < 1 or abs(factor * FOREST_PIXEL_M - cell_m) > 1e-6:
        raise ConfigError(f"cells of {cell_m} m are not a whole multiple of the {FOREST_PIXEL_M:g} m pixel")
    grid = rasterize(
        ((geometry, index[value]) for geometry, value in zip(polygons.geometry, values, strict=True)),
        out_shape=(n_rows * factor, n_cols * factor),
        transform=Affine(FOREST_PIXEL_M, 0.0, left, 0.0, -FOREST_PIXEL_M, top),
        fill=0,
        dtype="int32",
    )
    fractions = class_fractions(grid, len(codes), factor)
    names = np.array(codes, dtype=object)
    return np.where(fractions.max(axis=2) > 0, names[fractions.argmax(axis=2)], "").astype(object)


def _equal_area(lon: float, lat: float) -> str:
    """A Lambert azimuthal equal-area projection centred on ``lon``, ``lat`` (PROJ text)."""
    return f"+proj=laea +lat_0={lat:.6f} +lon_0={lon:.6f} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


def value_areas(
    path: str | Path, *, layer: str, field_name: str, within: Any = None, within_crs: str | None = None
) -> dict[str, float]:
    """Hectares of each value of ``field_name``: of every polygon, or of their parts inside ``within``.

    ``within`` is a polygon in ``within_crs`` (a study area). The areas are
    measured on a Lambert azimuthal equal-area projection centred on the
    polygons read (on ``within`` when it is given), so they hold for a layer
    in any CRS, anywhere. Polygons are read ``CHUNK_FEATURES`` at a time and
    repaired when invalid; values are text, as ``dominant_values`` gives
    them. A value without area (a polygon that only touches ``within``) is
    left out.
    """
    import pandas as pd  # noqa: PLC0415
    import pyogrio  # noqa: PLC0415
    import shapely  # noqa: PLC0415
    from pyproj import CRS, Transformer  # noqa: PLC0415

    from ..geo.area import reproject  # noqa: PLC0415

    name, layer_crs, fields = layer_fields(path, layer)
    if layer_crs is None:
        raise ConfigError(f"{path} ({name}) has no coordinate system: define one, then run again")
    if field_name not in fields:
        raise ConfigError(f"Field {field_name} not found in {name} (its fields: {', '.join(fields)})")
    source = CRS.from_user_input(layer_crs)
    bbox: tuple[float, ...] | None = None
    if within is not None and within_crs is None:
        raise ConfigError("the study area of a mapping table needs its coordinate system")
    if within is not None and within_crs is not None:
        clip = reproject(within, within_crs, layer_crs)[0]
        bbox = tuple(float(v) for v in clip.bounds)
        x, y = clip.centroid.x, clip.centroid.y
    else:
        bounds = [float(v) for v in pyogrio.read_info(path, layer=name, force_total_bounds=True)["total_bounds"]]
        if not all(np.isfinite(bounds)):
            return {}  # a layer without features
        x, y = (bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0
    lon, lat = Transformer.from_crs(source, source.geodetic_crs, always_xy=True).transform(x, y)
    target = _equal_area(float(lon), float(lat))
    to_target = Transformer.from_crs(source, target, always_xy=True)
    inside = reproject(within, within_crs, target)[0] if within is not None and within_crs is not None else None
    if inside is not None:
        shapely.prepare(inside)
    totals: dict[str, float] = {}
    skip = 0
    while True:
        frame = pyogrio.read_dataframe(path, layer=name, columns=[field_name], bbox=bbox, skip_features=skip,
                                       max_features=CHUNK_FEATURES)
        skip += len(frame)
        geometries = shapely.force_2d(np.asarray(frame.geometry.to_numpy(), dtype=object))
        present = ~shapely.is_missing(geometries)
        if present.any():
            values = np.asarray(_as_text(frame[field_name].to_numpy()), dtype=object)[present]
            shapes = shapely.transform(geometries[present], lambda xy: np.column_stack(
                to_target.transform(xy[:, 0], xy[:, 1])))
            broken = ~shapely.is_valid(shapes)
            shapes[broken] = shapely.make_valid(shapes[broken])
            if inside is not None:
                shapes = shapely.intersection(shapes, inside)
            areas = np.nan_to_num(shapely.area(shapes)) / 1e4
            for value, hectares in pd.Series(areas).groupby(values).sum().items():
                totals[str(value)] = totals.get(str(value), 0.0) + float(hectares)
        if len(frame) < CHUNK_FEATURES:
            break
    return {value: hectares for value, hectares in totals.items() if hectares > 0.0}


def _filled(path: Path) -> dict[str, tuple[str, str]]:
    """The types and labels already filled in an existing mapping table: value -> (type as written, label)."""
    _declares, body = _split_comments(_table_text(path, path.read_bytes()))
    header = body.splitlines()[0] if body.strip() else ""
    reader = csv.DictReader(io.StringIO(body), delimiter=";" if header.count(";") > header.count(",") else ",")
    found: dict[str, tuple[str, str]] = {}
    for row in reader:
        cells = {name.strip().lower(): (text or "").strip() for name, text in row.items() if name is not None}
        kind, label = cells.get("hazard_type", "").lower(), cells.get("label", "")
        if cells.get("value") and (kind or label):
            found[cells["value"]] = (kind, label)
    return found


def write_forest_table(
    forest: str | Path,
    output: str | Path,
    *,
    layer: str | None,
    field_name: str,
    allowed: Collection[str],
    within: Any = None,
    within_crs: str | None = None,
    within_name: str | None = None,
) -> dict[str, Any]:
    """Write the mapping table of a field for a user to fill, and return its record.

    One row per value (``TABLE_HEADER``), with its hectares inside ``within``
    or in the whole layer (``value_areas``), largest first. ``hazard_type``
    and ``label`` come from the types and labels already filled in an
    existing ``output`` (a rerun never loses them), else from the shipped
    table that declares the field (``ready_made_for``), else stay empty. The
    comments before the header declare the layer and the field and list the
    allowed types (``allowed`` and ``none``). The file is UTF-8 with a
    byte-order mark, so that a spreadsheet opens it as UTF-8. DataError
    (exit 3) when no polygon has an area there.
    """
    forest, output = Path(forest), Path(output)
    name, _crs, _fields = layer_fields(forest, layer)
    areas = value_areas(forest, layer=name, field_name=field_name, within=within, within_crs=within_crs)
    if not areas:
        if within is not None:
            raise DataError(f"No forest polygon intersects the study area ({name} in {forest})")
        raise DataError(f"{forest} ({name}) has no polygon with an area")
    known = sorted(kind.lower() for kind in allowed)
    shipped = ready_made_for(field_name)
    ready = read_table(shipped, known) if shipped is not None else None
    kept = _filled(output) if output.is_file() else {}
    rows: list[tuple[str, float, str, str]] = []
    counts = {"kept": 0, "prefilled": 0}
    for value, hectares in sorted(areas.items(), key=lambda pair: (-pair[1], pair[0])):
        own_kind, own_label = kept.get(value, ("", ""))
        kind = own_kind or (ready.types.get(value, "") if ready is not None else "")
        label = own_label or (ready.labels.get(value, "") if ready is not None else "")
        counts["kept" if own_kind else "prefilled"] += bool(kind)
        rows.append((value, hectares, kind, label))
    unknown = sorted({kind for _v, _h, kind, _l in rows if kind and kind not in {*known, NOT_A_FOREST_TYPE}})
    allowed_text = ", ".join([*known, NOT_A_FOREST_TYPE])
    warnings = []
    if len(rows) > MANY_VALUES:
        warnings.append(f"The field {field_name} has {len(rows):,} values: a table this long is slow to fill; a "
                        "coarser field may serve better")
    if unknown:
        warnings.append(f"The table already held unknown hazard types, kept as written: {', '.join(unknown)}; "
                        f"allowed: {allowed_text}")
    comments = [
        TABLE_TITLE, f"layer: {name}", f"field: {field_name}", f"from: {forest.name}",
        f"study area: {within_name or 'given'}" if within is not None else "study area: none, the whole layer",
        f"area_ha: {AREA_RULE}", f"hazard_types: {allowed_text}",
        *([f"pre-filled from: {shipped.name}"] if shipped is not None else []),
        "Fill hazard_type for each value with one of the hazard types above, or none for a value that is not a "
        "forest type.",
        "A value left empty is not mapped: its cells are class 0 (not assessed) and the hazard map lists them.",
        "Save the table as CSV UTF-8; area_ha is not read.",
    ]
    body = io.StringIO()
    writer = csv.writer(body, lineterminator="\n")
    writer.writerow(TABLE_HEADER)
    writer.writerows((value, f"{hectares:.2f}", kind, label) for value, hectares, kind, label in rows)
    text = "".join(f"# {line}\n" for line in comments) + body.getvalue()
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output) as part:
        part.write_bytes(text.encode("utf-8-sig"))
    return {
        "table": str(output), "forest": str(forest), "layer": name, "field": field_name,
        "study_area": within_name if within is not None else None, "values": len(rows),
        "area_ha": round(sum(hectares for _v, hectares, _k, _l in rows), 2),
        "prefilled_from": shipped.name if shipped is not None else None, "prefilled": counts["prefilled"],
        "kept": counts["kept"], "to_fill": sum(1 for row in rows if not row[2]), "hazard_types": allowed_text,
        "area_rule": AREA_RULE, "warnings": warnings,
    }


__all__ = [
    "AREA_RULE",
    "CHUNK_FEATURES",
    "FOREST_PIXEL_M",
    "MANY_VALUES",
    "NOT_A_FOREST_TYPE",
    "NULL_VALUE",
    "STAMP_CHUNK",
    "TABLE_HEADER",
    "TABLE_TITLE",
    "ForestTable",
    "dominant_values",
    "layer_fields",
    "layer_stamp",
    "mappings_dir",
    "read_table",
    "ready_made_for",
    "ready_made_tables",
    "resolve_mapping",
    "table_declarations",
    "value_areas",
    "write_forest_table",
]
