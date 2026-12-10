"""Write the coverage file of a LiDAR provider entry: one polygon in EPSG:4326, simplified to 500 m.

    python scripts/provider_coverage.py polygons LAYER --output OUT.geojson
        [--layer L] [--where SQL] [--pixel-m 100] [--exact OUTLINE.geojson]
    python scripts/provider_coverage.py tiles LIST [LIST ...] --tile-km KM --crs EPSG:n --output OUT.geojson
        [--minus OUTLINE.geojson]

``polygons`` takes the outline of the polygons of a layer that cover a
survey's territory (``--where`` selects them; they are rasterised at
``--pixel-m``, so that a layer of a million polygons needs little memory, and
holes are filled); ``tiles`` takes the union of the tiles of
published tile lists (one URL per line, the tile corner in the file name, as
``catalog.tile_index`` reads them). Either outline is buffered outward by
500 m and then simplified by 500 m, so that the coverage holds the whole
territory and overshoots it by 1 km at most. ``--exact`` also writes the
outline before that step (simplified by one pixel), and ``--minus`` removes
such an outline from a coverage: a regional survey's tiles that overhang a
border then leave the neighbour's territory to the neighbour's provider.

The coverage only decides who serves a place; the tiles of the index decide
which cells have point clouds. Nothing here names a region: the inputs do.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SIMPLIFY_M = 500.0
SEGMENT_M = 1000.0  # vertex spacing before the reprojection to degrees
DECIMALS = 5  # about 1 m in EPSG:4326


def _write(geometry, crs: str, output: Path, source: str, simplified_m: float) -> None:
    import numpy as np
    import shapely
    from pyproj import Transformer
    from shapely.geometry import mapping

    to_degrees = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    moved = shapely.transform(shapely.segmentize(geometry, SEGMENT_M),
                              lambda xy: np.column_stack(to_degrees.transform(xy[:, 0], xy[:, 1])))
    moved = shapely.make_valid(shapely.set_precision(moved, 10.0 ** -DECIMALS))
    feature = {"type": "Feature", "properties": {"source": source, "simplified_m": simplified_m},
               "geometry": mapping(moved)}
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"type": "FeatureCollection", "features": [feature]}, separators=(",", ":"))
    output.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"{output}: {shapely.get_num_coordinates(moved)} vertices, {geometry.area / 1e6:,.0f} km2 in {crs}")


def _without_holes(geometry):
    """Each polygon of ``geometry`` with its holes filled: lakes and reservoirs belong to the coverage."""
    import shapely

    return shapely.union_all([shapely.Polygon(part.exterior) for part in shapely.get_parts(geometry)
                              if part.geom_type == "Polygon"])


def _coverage(outline):
    """The outline buffered outward by 500 m, its holes filled, then simplified by 500 m: it holds the outline."""
    grown = _without_holes(outline.buffer(SIMPLIFY_M, quad_segs=2))
    return grown.simplify(SIMPLIFY_M, preserve_topology=True)


def _read_exact(path: Path, crs: str):
    """An outline written by ``--exact``, in ``crs``; its vertices are close enough to need no densifying."""
    import numpy as np
    import shapely
    from pyproj import Transformer
    from shapely.geometry import shape

    loaded = json.loads(path.read_text(encoding="utf-8"))
    geometry = shapely.union_all([shape(feature["geometry"]) for feature in loaded["features"]])
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return shapely.transform(geometry, lambda xy: np.column_stack(to_crs.transform(xy[:, 0], xy[:, 1])))


def polygons(arguments: argparse.Namespace) -> None:
    """The outline of every polygon of a layer, read in batches and rasterised at ``--pixel-m``."""
    import numpy as np
    import pyogrio
    import shapely
    from rasterio import features
    from rasterio.transform import from_origin

    layer = arguments.layer or str(pyogrio.list_layers(arguments.source)[0][0])
    info = pyogrio.read_info(arguments.source, layer=layer)
    crs = str(info["crs"])
    pixel = float(arguments.pixel_m)
    left, bottom, right, top = (float(v) for v in info["total_bounds"])
    left, top = np.floor(left / pixel) * pixel - pixel, np.ceil(top / pixel) * pixel + pixel
    cols, rows = int(np.ceil((right - left) / pixel)) + 2, int(np.ceil((top - bottom) / pixel)) + 2
    transform = from_origin(left, top, pixel, pixel)
    covered = np.zeros((rows, cols), dtype=np.uint8)
    done = 0
    with pyogrio.open_arrow(arguments.source, layer=layer, columns=[], where=arguments.where, batch_size=20000,
                            use_pyarrow=True) as (meta, reader):
        name = meta.get("geometry_name") or "wkb_geometry"
        for batch in reader:
            column = batch.column(batch.schema.get_field_index(name)) if name in batch.schema.names \
                else batch.column(batch.num_columns - 1)
            shapes = [g for g in shapely.from_wkb(np.asarray(column.to_pylist(), dtype=object)) if g is not None]
            features.rasterize(((g, 1) for g in shapes), out=covered, transform=transform, all_touched=True)
            done += len(shapes)
            print(f"{done:,} of {info['features']:,} polygons", flush=True)
    pieces = [shapely.geometry.shape(g) for g, value in features.shapes(covered, mask=covered > 0,
                                                                         transform=transform) if value]
    outline = _without_holes(shapely.union_all(pieces)).simplify(pixel, preserve_topology=True)
    if arguments.exact:
        _write(outline, crs, Path(arguments.exact), f"{Path(arguments.source).name} ({layer}), outline", pixel)
    _write(_coverage(outline), crs, Path(arguments.output), f"{Path(arguments.source).name} ({layer})", SIMPLIFY_M)


def tiles(arguments: argparse.Namespace) -> None:
    """The union of the tiles of tile lists, less an outline given with ``--minus``."""
    import shapely
    from shapely.geometry import box

    from structure_from_embeddings.catalog.tile_index import tile_bounds

    boxes = []
    for source in arguments.lists:
        for line in Path(source).read_text(encoding="utf-8").splitlines():
            bounds = tile_bounds(line.strip(), float(arguments.tile_km)) if line.strip() else None
            if bounds is not None:
                boxes.append(box(*bounds))
    if not boxes:
        raise SystemExit("no tile recognised in the lists")
    print(f"{len(boxes):,} tiles")
    coverage = _coverage(shapely.union_all(boxes))
    for path in arguments.minus or []:
        coverage = coverage.difference(_read_exact(Path(path), arguments.crs))
    names = ", ".join(Path(source).name for source in arguments.lists)
    _write(coverage, arguments.crs, Path(arguments.output), f"tile lists {names}", SIMPLIFY_M)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="mode", required=True)
    one = commands.add_parser("polygons", help="the outline of the polygons of a layer")
    one.add_argument("source")
    one.add_argument("--layer")
    one.add_argument("--where", help="an SQL filter of the polygons, e.g. to leave the sea out of a land-cover map")
    one.add_argument("--pixel-m", type=float, default=100.0)
    one.add_argument("--exact", help="also write the outline before the 500 m buffer and simplification")
    one.add_argument("--output", required=True)
    two = commands.add_parser("tiles", help="the union of the tiles of tile lists")
    two.add_argument("lists", nargs="+")
    two.add_argument("--tile-km", type=float, required=True)
    two.add_argument("--crs", required=True, help="the projected CRS of the tile names, e.g. EPSG:25830")
    two.add_argument("--minus", action="append", help="an outline (EPSG:4326 GeoJSON) to remove")
    two.add_argument("--output", required=True)
    arguments = parser.parse_args(argv)
    (polygons if arguments.mode == "polygons" else tiles)(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
