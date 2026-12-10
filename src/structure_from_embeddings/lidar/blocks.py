"""Targets from point clouds, one 1 km block at a time: the one gridding rule (SPEC_v1 5.4).

A landscape's grid is cut into blocks of 1 km at multiples of 1000 m in the
grid CRS (25 x 25 cells of 40 m; a block at the edge of the grid holds fewer
cells). Each block is gridded alone, from the points of every file it
touches within a 20 m buffer, so memory is bounded by the block:

- **Filter:** withheld points (when the entry drops them), points flagged as
  overlap (the LAS 1.4 bit of a second flight line) and the excluded classes
  are dropped; the classes kept are the entry's ground classes and
  its vegetation classes, the ASPRS 3, 4 and 5 unless the entry names others
  (`ClassRule`). The returns read are counted per class, so that a build can
  tell when it kept no vegetation return;
- **Terrain, 2 m:** the mean elevation of the ground returns of each pixel,
  the gaps filled as `lidar.surfaces.fill_gaps` fills them;
- **Surface, 2 m:** the terrain plus the highest first return of each pixel
  above the terrain (`lidar.surfaces.lift_surface`), none where the pixel has
  no first return; terrain and surface have no value off the support of the
  data (pixels with a kept return or next to one);
- **40 m targets:** canopy height and cover by `lidar.layers.canopy_height_cells`
  and the return counts per height layer by `lidar.layers.count_heights`,
  unchanged, the returns of the ground classes in the lowest layer. Heights
  are above the terrain interpolated bilinearly between the pixel centres
  (`lidar.layers.terrain_at`), on the terrain of the block and its buffer.

A file's chunks are read by seeking to the ones that meet the block: the
boxes of its chunks are learned once, by a pass over the x and y of its
points (`PointFile`), so a tile is decoded about once for its own block and
in part for the buffers of its neighbours. A COPC file is read the same way.
The points' GPS time (adjusted standard only) gives the months of the
flight. Published terrain or surface rasters are never read.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..base.errors import DataError, SFEError
from ..base.optional import require
from ..geo.grid import CELL_SIZE_M, PIXEL_M, cell_ids
from .extract import (
    Extraction,
    PixelProducts,
    add_height_points,
    add_kept_points,
    add_pixels,
    chunk_attributes,
    extra_dimensions,
    flags_of,
    group_of,
    subset,
)
from .headers import ADJUSTED_GPS_OFFSET_S, GPS_EPOCH_UNIX_S
from .layers import (
    COUNT_RULES,
    LAYER_NAMES,
    MAX_HEIGHT_M,
    MIN_HEIGHT_M,
    SUBCELLS,
    canopy_height_cells,
    cell_index,
    count_heights,
    dropped_first_returns,
    later_returns,
    overlap_flags,
    terrain_at,
)
from .surfaces import SURFACE_RULE, empty_surfaces, finish, lift_surface


def grid_rule(surface_rule: str, count_rules: int) -> str:
    """The grid rule of a surface rule (``lidar.surfaces.SURFACE_RULE``) and a counting rule
    (``lidar.layers.COUNT_RULES``): a change of either is a new grid rule."""
    return f"{surface_rule}/count-{count_rules}"


# the rule of SPEC_v1 5.4, recorded in every build.json and in the stamp of every block: that of the terrain
# and surface and that of the counts, so a block or a table gridded by another rule of either is gridded again
GRID_RULE = grid_rule(SURFACE_RULE, COUNT_RULES)
BLOCK_SIDE_M = 1000.0  # blocks are squares at multiples of this in the grid CRS (25 x 25 cells of 40 m)
BUFFER_M = 20.0  # points this far around a block are read, so that its terrain gaps fill as in one pass
VEGETATION_CLASSES = (3, 4, 5)  # ASPRS low, medium and high vegetation: the default of classification.vegetation
INDEX_CHUNK = 50_000  # points per chunk of a file whose header names no LAZ chunk size
COUNT_SLICE = 2_000_000  # points counted at a time, so that the temporary arrays stay small
FRACTION = 65536  # a kept point keeps its place in its pixel to 1/FRACTION of a pixel (uint16)
CELL_COLUMNS = ("row", "col", "height_p95", "cover_chm_2m", "valid_fraction", "first_return_fraction",
                *(f"n_all_{layer}" for layer in LAYER_NAMES), *(f"n_first_{layer}" for layer in LAYER_NAMES))


class CloudReadError(DataError):
    """A point-cloud file could not be decoded part way (a corrupt chunk): fetch it again, or fail it."""

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{path.name} could not be decoded: {problem}")
        self.path = path


@dataclass(frozen=True)
class ClassRule:
    """Which points a block keeps and which are ground, from the ``classification`` of a provider entry."""

    ground: tuple[int, ...]
    exclude: tuple[int, ...] = ()
    withheld: str = "drop"
    vegetation: tuple[int, ...] = VEGETATION_CLASSES

    @classmethod
    def from_entry(cls, classification: Mapping[str, Any]) -> ClassRule:
        return cls(tuple(int(c) for c in classification["ground"]),
                   tuple(int(c) for c in classification.get("exclude", ())),
                   str(classification.get("withheld", "drop")),
                   tuple(int(c) for c in classification.get("vegetation", VEGETATION_CLASSES)))

    @property
    def kept(self) -> tuple[int, ...]:
        """The classes gridded: the ground classes and the vegetation classes, less the excluded ones."""
        return tuple(sorted((set(self.ground) | set(self.vegetation)) - set(self.exclude)))

    @property
    def canopy(self) -> tuple[int, ...]:
        """The kept classes that are not ground: the only returns that can stand above the terrain."""
        return tuple(c for c in self.kept if c not in self.ground)

    def record(self) -> dict[str, Any]:
        return {"ground": list(self.ground), "vegetation": list(self.vegetation), "exclude": list(self.exclude),
                "withheld": self.withheld, "kept": list(self.kept)}


@dataclass(frozen=True)
class Block:
    """The cells ``row0 .. row0 + rows`` and ``col0 .. col0 + cols`` of a landscape grid, at (left, top)."""

    row0: int
    col0: int
    rows: int
    cols: int
    left: float
    top: float
    cell_m: float = CELL_SIZE_M

    @property
    def key(self) -> str:
        return f"r{self.row0:04d}-c{self.col0:04d}"

    def bounds(self, buffer_m: float = 0.0) -> tuple[float, float, float, float]:
        """West, south, east and north in the grid CRS, widened by ``buffer_m``."""
        return (self.left - buffer_m, self.top - self.rows * self.cell_m - buffer_m,
                self.left + self.cols * self.cell_m + buffer_m, self.top + buffer_m)


def landscape_blocks(left: float, top: float, n_rows: int, n_cols: int, *, cell_m: float = CELL_SIZE_M,
                     block_m: float = BLOCK_SIDE_M, mask: np.ndarray | None = None) -> list[Block]:
    """The blocks of a grid, cut at multiples of ``block_m``; a block with no cell in ``mask`` is left out."""
    if abs(block_m / cell_m - round(block_m / cell_m)) > 1e-9:
        raise DataError(f"a block of {block_m:g} m is not a whole number of {cell_m:g} m cells")

    def cuts(start: float, count: int, step: float, sign: int) -> list[tuple[int, int]]:
        found, index = [], 0
        while index < count:
            edge = start + sign * index * cell_m  # the left or top of the cell `index`
            line = (math.floor(edge / block_m + 1e-9) + 1) * block_m if sign > 0 else \
                (math.ceil(edge / block_m - 1e-9) - 1) * block_m
            size = max(round(abs(line - edge) / cell_m), 1)
            size = min(size, count - index)
            found.append((index, size))
            index += size
        return found

    blocks = []
    for row0, rows in cuts(top, n_rows, cell_m, -1):
        for col0, cols in cuts(left, n_cols, cell_m, 1):
            if mask is not None and not mask[row0:row0 + rows, col0:col0 + cols].any():
                continue
            blocks.append(Block(row0, col0, rows, cols, left + col0 * cell_m, top - row0 * cell_m, cell_m))
    return blocks


def _meets(a: Sequence[float], b: Sequence[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class PointFile:
    """A LAS/LAZ/COPC file read for blocks: its header bounds, and the boxes of its chunks once learned."""

    def __init__(self, path: str | Path) -> None:
        laspy = require("laspy", extra="lidar", feature="gridding point clouds")
        self.path = Path(path)
        try:
            with laspy.open(self.path) as reader:
                header = reader.header
                self.bounds = (float(header.mins[0]), float(header.mins[1]), float(header.maxs[0]),
                               float(header.maxs[1]))
                self.points = int(header.point_count)
                names = set(header.point_format.dimension_names)
                self.adjusted_time = "gps_time" in names and bool(header.global_encoding.gps_time_type)
                self.chunk = _laz_chunk(header) or INDEX_CHUNK
                self.attributes = tuple(extra_dimensions(header.point_format))
                self.survey = {"file": self.path.name, "point_format": int(header.point_format.id),
                               "version": str(header.version), "points": self.points,
                               "gps_time": ("adjusted standard" if header.global_encoding.gps_time_type
                                            else "week seconds") if "gps_time" in names else None,
                               "attributes": list(self.attributes)}
        except Exception as exc:  # noqa: BLE001 - any reading failure of a header is the same refusal
            raise DataError(f"{self.path} is not a readable LAS/LAZ file: {exc}") from exc
        self.boxes: np.ndarray | None = None  # (chunk, west south east north), learned by the first read

    def meets(self, bounds: Sequence[float]) -> bool:
        return _meets(self.bounds, bounds)

    def _learn(self, laspy: Any) -> None:
        boxes = []
        with laspy.open(self.path, decompression_selection=laspy.DecompressionSelection.xy_returns_channel()
                        ) as reader:
            for chunk in reader.chunk_iterator(self.chunk):
                x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                boxes.append((x.min(), y.min(), x.max(), y.max()) if len(x) else (np.inf, np.inf, -np.inf, -np.inf))
        self.boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)

    def chunks(self, bounds: Sequence[float], check: Callable[[], None] | None = None) -> Iterator[Any]:
        """The chunks of points whose box meets ``bounds`` (CloudReadError when decoding fails part way)."""
        laspy = require("laspy", extra="lidar", feature="gridding point clouds")
        selection = laspy.DecompressionSelection.all()  # every attribute: the kept products read them all
        try:
            if self.boxes is None:
                self._learn(laspy)
            assert self.boxes is not None
            boxes = self.boxes
            wanted = np.nonzero((boxes[:, 0] < bounds[2]) & (bounds[0] < boxes[:, 2])
                                & (boxes[:, 1] < bounds[3]) & (bounds[1] < boxes[:, 3]))[0]
            with laspy.open(self.path, decompression_selection=selection) as reader:
                for number in wanted:
                    if check is not None:
                        check()
                    reader.seek(int(number) * self.chunk)
                    yield reader.read_points(self.chunk)
        except SFEError:
            raise  # a cancel, or an optional package missing
        except Exception as exc:  # noqa: BLE001 - lazrs and laspy raise several kinds for a corrupt file
            raise CloudReadError(self.path, f"{type(exc).__name__}: {exc}") from exc


def _laz_chunk(header: Any) -> int | None:
    """The fixed chunk size of a LAZ file's LasZip record, or None (a LAS file, or variable chunks)."""
    import struct  # noqa: PLC0415

    for vlr in header.vlrs:
        if getattr(vlr, "record_id", None) == 22204 and getattr(vlr, "user_id", "") == "laszip encoded":
            raw = vlr.record_data_bytes() if callable(getattr(vlr, "record_data_bytes", None)) else vlr.record_data
            if raw is not None and len(raw) >= 16:
                size = struct.unpack("<I", bytes(raw)[12:16])[0]
                return size if 0 < size < 0xFFFFFFFF else None
    return None


@dataclass
class BlockResult:
    """The cells of one block (rows and columns of the landscape grid), its 2 m rasters, the counts of its 10 m
    sub-cells and what it read.

    ``classes`` counts the returns read by class, withheld ones left out when
    the rule drops them. ``lost`` bounds, by the class of the dropped first
    return, the kept returns of the block's own cells whose first return was
    dropped (``lidar.layers.dropped_first_returns``), against
    ``points["kept_own"]``.
    """

    cells: dict[str, np.ndarray]
    terrain: np.ndarray | None = None
    surface: np.ndarray | None = None
    extraction: Extraction | None = None  # of the block's 10 m cells (lidar.extract)
    pixels: PixelProducts | None = None  # of its 2 m pixels
    points: dict[str, int] = field(default_factory=dict)
    months: Counter[str] = field(default_factory=Counter)
    classes: Counter[int] = field(default_factory=Counter)
    lost: Counter[int] = field(default_factory=Counter)

    @property
    def n_cells(self) -> int:
        return int(len(self.cells["row"]))


def _months(gps_time: np.ndarray) -> Counter[str]:
    """Points per month ("2024-07") of adjusted standard GPS times."""
    seconds = np.round(np.asarray(gps_time, float) + ADJUSTED_GPS_OFFSET_S + GPS_EPOCH_UNIX_S).astype("int64")
    months, counts = np.unique(seconds.astype("datetime64[s]").astype("datetime64[M]"), return_counts=True)
    return Counter({str(month): int(count) for month, count in zip(months, counts, strict=True)})


def empty_cells() -> dict[str, np.ndarray]:
    return {name: np.zeros(0, dtype=np.int64 if name in ("row", "col") or name.startswith("n_") else float)
            for name in CELL_COLUMNS}


def grid_block(files: Sequence[PointFile], block: Block, rule: ClassRule, *, pixel_m: float = PIXEL_M,
               buffer_m: float = BUFFER_M, check: Callable[[], None] | None = None,
               keep_rasters: bool = False, attributes: tuple[str, ...] = ()) -> BlockResult:
    """Grid one block from the files that meet it (with its buffer): its cells, counts, months and points, and
    the products of its own cells and pixels (``lidar.extract``; ``attributes``: the point attributes summed)."""
    west, south, east, north = block.bounds(buffer_m)
    pad = round(buffer_m / pixel_m)
    rows_px, cols_px = round((north - south) / pixel_m), round((east - west) / pixel_m)
    inner_rows, inner_cols = block.rows * round(block.cell_m / pixel_m), block.cols * round(block.cell_m / pixel_m)
    ground_sum, ground_count, surface_max = empty_surfaces(rows_px, cols_px)
    flat_sum, flat_count = ground_sum.reshape(-1), ground_count.reshape(-1)
    seen = np.zeros(rows_px * cols_px, dtype=bool)  # pixels with a kept return: the support (surfaces.finish)
    kept_rows: list[np.ndarray] = []
    kept_cols: list[np.ndarray] = []
    kept_fx: list[np.ndarray] = []
    kept_fy: list[np.ndarray] = []
    kept_z: list[np.ndarray] = []
    kept_first: list[np.ndarray] = []
    kept_ground: list[np.ndarray] = []
    kept_flags: list[np.ndarray] = []
    kept_group: list[np.ndarray] = []
    kept_intensity: list[np.ndarray] = []
    extraction = Extraction(block.rows * SUBCELLS, block.cols * SUBCELLS, attributes)
    pixels = PixelProducts(inner_rows, inner_cols)
    points = {"read": 0, "withheld": 0, "overlap": 0, "excluded": 0, "kept": 0, "ground": 0, "kept_own": 0,
              "later_own": 0, "owned_own": 0, "return_numbers": 0}
    lost: Counter[int] = Counter()
    south_own, east_own = block.top - block.rows * block.cell_m, block.left + block.cols * block.cell_m
    months: Counter[str] = Counter()
    by_class = np.zeros(256, dtype=np.int64)
    kept_classes = np.asarray(rule.kept)
    ground_classes = np.asarray(rule.ground)
    for item in files:
        if not item.meets((west, south, east, north)):
            continue
        for chunk in item.chunks((west, south, east, north), check):
            x, y = np.asarray(chunk.x, float), np.asarray(chunk.y, float)
            inside = (x >= west) & (x < east) & (y > south) & (y <= north)
            if not inside.any():
                continue
            classification = np.asarray(chunk.classification)[inside]
            points["read"] += int(inside.sum())
            keep = np.ones(classification.size, dtype=bool)
            if rule.withheld == "drop":
                withheld = np.asarray(chunk.withheld, dtype=bool)[inside]
                points["withheld"] += int(withheld.sum())
                keep &= ~withheld
            flagged = overlap_flags(chunk)[inside]  # a second flight line (LAS 1.4 overlap bit): dropped (#86)
            points["overlap"] += int((keep & flagged).sum())
            keep &= ~flagged
            by_class += np.bincount(classification[keep].astype(np.int64), minlength=256)[:256]
            in_class = np.isin(classification, kept_classes)
            points["excluded"] += int((keep & ~in_class).sum())
            keep &= in_class
            xs, ys = x[inside], y[inside]
            own = (xs >= block.left) & (xs < east_own) & (ys > south_own) & (ys <= block.top) & ~flagged
            numbers = np.asarray(chunk.number_of_returns)[inside]
            number = numbers[own]
            points["kept_own"] += int((keep & own).sum())
            # over every point read, flagged or not, as count_laz_returns; any block of a landscape gives them
            points["return_numbers"] = max(points["return_numbers"], int((numbers > 0).any()))
            lost.update(dropped_first_returns(keep[own], classification[own],
                                              np.asarray(chunk.return_number)[inside][own], number))
            read = subset(chunk_attributes(chunk, attributes, week_time=not item.adjusted_time), inside)
            fine_row, fine_col, own_cell = cell_index(xs, ys, left=block.left, top=block.top, n_rows=block.rows,
                                                      n_cols=block.cols, cell_m=block.cell_m, subcells=SUBCELLS)
            cell = fine_row * extraction.cols + fine_col
            add_kept_points(extraction, cell, read, keep & own_cell)
            extraction.add_dropped(cell[own_cell], classification[own_cell],
                                   withheld=None if read["withheld"] is None else read["withheld"][own_cell],
                                   overlap=flagged[own_cell], dropped=~in_class[own_cell])
            later, owned = later_returns(keep[own], np.asarray(chunk.return_number)[inside][own], number)
            points["later_own"] += later
            points["owned_own"] += owned
            if not keep.any():
                continue
            x, y = x[inside][keep], y[inside][keep]
            z = np.asarray(chunk.z, float)[inside][keep]
            flags = flags_of(read["return_number"], read["number_of_returns"])[keep]
            intensity = read["intensity"][keep]
            classification = classification[keep]
            first = np.asarray(chunk.return_number)[inside][keep] == 1
            row = np.floor((north - y) / pixel_m).astype(np.int64)
            col = np.floor((x - west) / pixel_m).astype(np.int64)
            row, col = np.clip(row, 0, rows_px - 1), np.clip(col, 0, cols_px - 1)
            flat = row * cols_px + col
            ground = np.isin(classification, ground_classes)
            flat_sum += np.bincount(flat[ground], weights=z[ground], minlength=flat_sum.size)
            flat_count += np.bincount(flat[ground], minlength=flat_count.size)
            np.maximum.at(surface_max, (row[first], col[first]), z[first])
            seen[flat] = True
            points["kept"] += int(keep.sum())
            points["ground"] += int(ground.sum())
            inner = (row >= pad) & (row < pad + inner_rows) & (col >= pad) & (col < pad + inner_cols)
            kept_rows.append((row[inner] - pad).astype(np.int16))
            kept_cols.append((col[inner] - pad).astype(np.int16))
            kept_fx.append(_fraction((x[inner] - west) / pixel_m - col[inner]))
            kept_fy.append(_fraction((north - y[inner]) / pixel_m - row[inner]))
            kept_z.append(z[inner].astype(np.float32))
            kept_first.append(first[inner])
            kept_ground.append(ground[inner])
            kept_flags.append(flags[inner])
            kept_group.append(group_of(classification, ground)[inner].astype(np.uint8))
            kept_intensity.append(intensity[inner].astype(np.uint16))
            if item.adjusted_time:
                months.update(_months(np.asarray(chunk.gps_time)[inside][keep][inner]))
    classes = Counter({int(c): int(by_class[c]) for c in np.nonzero(by_class)[0]})
    result = BlockResult(empty_cells(), points=points, months=months, classes=classes, lost=lost)
    result.extraction, result.pixels = extraction, pixels
    if not (ground_count > 0).any():
        extraction.finish()
        return result  # no ground return in the block and its buffer: no cell can be scored
    terrain, surface = finish(ground_sum, ground_count, surface_max, seen.reshape(rows_px, cols_px))
    kept = (kept_rows, kept_cols, kept_fx, kept_fy, kept_z, kept_first, kept_ground, kept_flags, kept_group,
            kept_intensity)
    sub_all, sub_first, height_max = _counts(kept, terrain, block, (west, north), pixel_m, extraction, pixels)
    extraction.finish()
    all_counts, first_counts = (counts.reshape(block.rows, SUBCELLS, block.cols, SUBCELLS, -1).sum(axis=(1, 3))
                                .reshape(block.rows * block.cols, -1) for counts in (sub_all, sub_first))
    dtm = terrain[pad:pad + inner_rows, pad:pad + inner_cols]
    dsm = lift_surface(dtm, surface[pad:pad + inner_rows, pad:pad + inner_cols], height_max)
    if keep_rasters:
        result.terrain, result.surface = dtm.copy(), dsm.copy()
    cells = canopy_height_cells("block", dtm, dsm, left=block.left, top=block.top, pixel_m=pixel_m,
                                cell_m=block.cell_m)
    local = cells["row"].to_numpy() * block.cols + cells["col"].to_numpy()
    found: dict[str, np.ndarray] = {
        "row": cells["row"].to_numpy().astype(np.int64) + block.row0,
        "col": cells["col"].to_numpy().astype(np.int64) + block.col0,
        "height_p95": cells["height_p95"].to_numpy(float),
        "cover_chm_2m": cells["cover_chm_2m"].to_numpy(float),
        "valid_fraction": cells["valid_fraction"].to_numpy(float),
        "first_return_fraction": cells["first_return_fraction"].to_numpy(float),
    }
    for i, layer in enumerate(LAYER_NAMES):
        found[f"n_all_{layer}"] = all_counts[local, i].astype(np.int64)
    for i, layer in enumerate(LAYER_NAMES):
        found[f"n_first_{layer}"] = first_counts[local, i].astype(np.int64)
    result.cells = found
    return result


def _fraction(offset: np.ndarray) -> np.ndarray:
    """A point's place in its pixel along one axis, 0 to 1, in 1/FRACTION steps."""
    return np.asarray(np.clip(np.floor(offset * FRACTION), 0, FRACTION - 1), dtype=np.uint16)


def _counts(kept: tuple[list[np.ndarray], ...], terrain: np.ndarray, block: Block, corner: tuple[float, float],
            pixel_m: float, extraction: Extraction, pixels: PixelProducts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The return counts of the block's points on its 10 m sub-cells (``SUBCELLS``), and the highest first
    return of each pixel above the terrain.

    ``kept`` holds, per chunk, the points' rows and columns in the block's
    pixels, their places in them, their elevation and whether they are first
    and ground returns. A point is put back at its place in its pixel (to
    1/FRACTION of a pixel) and measured against ``terrain``, the terrain of
    the block and its buffer (top-left ``corner``), interpolated bilinearly:
    a point near the edge of the block has the neighbours one pass over the
    landscape gives it. Counted by `lidar.layers.count_heights` a slice at a
    time, the returns of the ground classes in the lowest layer.
    """
    factor = round(block.cell_m / pixel_m)
    all_counts = np.zeros((block.rows * block.cols * SUBCELLS * SUBCELLS, len(LAYER_NAMES)), dtype=np.int64)
    first_counts = np.zeros_like(all_counts)
    height_max = np.full((block.rows * factor, block.cols * factor), -np.inf)
    empty = (np.int16, np.int16, np.uint16, np.uint16, np.float32, bool, bool, np.uint8, np.uint8, np.uint16)
    rows, cols, fx, fy, z, first, ground, flags, group, intensity = (
        np.concatenate(parts) if parts else np.zeros(0, dtype) for parts, dtype in zip(kept, empty, strict=True))
    for parts in kept:
        parts.clear()  # the lists held the same points as the arrays
    for start in range(0, z.size, COUNT_SLICE):
        part = slice(start, start + COUNT_SLICE)
        row, col = rows[part].astype(np.int64), cols[part].astype(np.int64)
        x = block.left + (col + (fx[part] + 0.5) / FRACTION) * pixel_m
        y = block.top - (row + (fy[part] + 0.5) / FRACTION) * pixel_m
        height = z[part].astype(float) - terrain_at(terrain, x, y, left=corner[0], top=corner[1], pixel_m=pixel_m)
        a, f = count_heights(x, y, height, first[part], left=block.left, top=block.top, n_rows=block.rows,
                             n_cols=block.cols, cell_m=block.cell_m, is_ground=ground[part], subcells=SUBCELLS)
        all_counts += a
        first_counts += f
        fine_row, fine_col, inside = cell_index(x, y, left=block.left, top=block.top, n_rows=block.rows,
                                                n_cols=block.cols, cell_m=block.cell_m, subcells=SUBCELLS)
        good = inside & np.isfinite(height) & (height >= MIN_HEIGHT_M) & (height <= MAX_HEIGHT_M)
        add_height_points(extraction, (fine_row * extraction.cols + fine_col)[good], height[good],
                          flags[part][good], group[part][good], intensity[part][good])
        add_pixels(pixels, x[good], y[good], height[good], first[part][good], ground[part][good],
                   intensity[part][good], left=block.left, top=block.top, pixel_m=pixel_m, origin=(0, 0))
        lead = first[part]
        np.maximum.at(height_max, (row[lead], col[lead]), height[lead])
    return all_counts, first_counts, height_max


def cell_frame(name: str, cells: Mapping[str, np.ndarray], *, left: float, top: float,
               cell_m: float = CELL_SIZE_M) -> Any:
    """The cells of a landscape as the columns of ``table_40m.csv`` before the embeddings."""
    import pandas as pd  # noqa: PLC0415

    row, col = np.asarray(cells["row"], np.int64), np.asarray(cells["col"], np.int64)
    frame = pd.DataFrame({
        "cell_id": cell_ids(name, row, col), "landscape": name, "row": row, "col": col,
        "x_center": left + (col + 0.5) * cell_m, "y_center": top - (row + 0.5) * cell_m,
        "height_p95": cells["height_p95"], "cover_chm_2m": cells["cover_chm_2m"],
        "valid_fraction": cells["valid_fraction"], "first_return_fraction": cells["first_return_fraction"],
    })
    for prefix in ("n_all_", "n_first_"):
        for layer in LAYER_NAMES:
            frame[f"{prefix}{layer}"] = np.asarray(cells[f"{prefix}{layer}"], np.int64)
    return frame


__all__ = [
    "BLOCK_SIDE_M",
    "BUFFER_M",
    "CELL_COLUMNS",
    "GRID_RULE",
    "INDEX_CHUNK",
    "VEGETATION_CLASSES",
    "Block",
    "BlockResult",
    "ClassRule",
    "CloudReadError",
    "PointFile",
    "cell_frame",
    "empty_cells",
    "grid_block",
    "grid_rule",
    "landscape_blocks",
]
