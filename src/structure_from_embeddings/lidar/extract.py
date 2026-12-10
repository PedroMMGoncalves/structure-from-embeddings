"""What a build keeps of the returns of every 10 m cell, so that later work needs no point cloud (issue #93).

The landscapes are read once and their point clouds released: what is not
kept here is gone. ``Extraction`` accumulates, on a grid of 10 m cells (the
sub-cells of the 40 m cells, ``layers.SUBCELLS``), from the returns a build
keeps (the kept classes, not flagged as overlap, and not withheld where the
rule drops them):

- height histograms: the returns within -2 to 60 m above the bilinear
  terrain (those the counts use) by height bin (``HEIGHT_EDGES_M``: one bin
  below 0 m, 0.1 m bins to 4 m, 0.5 m bins to 60 m and one for 60 m itself;
  every edge of the layers and of the fuel strata is an edge), by kind
  (``KINDS``: all returns, first (return number 1), last (the number of
  returns of the pulse) and single returns (both); stored as the parts
  ``STORED_KINDS``, which hold every return of a malformed pulse too) and by group
  (``RETURN_GROUPS``: the ground classes, classes 3, 4 and 5, and the other kept
  classes), sparse. The layer counts of the tables are their sums exactly
  (``layers``), and so are the fuel strata of ``lidar.fuelstrata`` but for
  returns at exactly 4 m (``first_canopy`` counts above 4 m) and the highest
  return, known to its bin;
- the intensity of those returns: its sum and sum of squares by stratum
  (``STRATA``: ground, then the six layers of the other returns), for all and
  for first returns; the counts are those of the histograms;
- of every kept return of the cell whatever its height: the returns by
  return number and by number of returns of the pulse (1 to 4, and 5 or more),
  the sum and the maximum of the absolute scan angle (degrees), the point
  source ids (flight lines), the first and last GPS time, and the sums of the
  other point attributes the survey provides (red, green, blue, near
  infrared and its extra dimensions), for all and for first returns;
- of the returns not kept: their counts by class, and the withheld and the
  overlap-flagged points, whatever their class;
- of the ground returns, over the whole grid: their heights in 1 cm bins from
  -1 to +1 m (the terrain check of the fuel strata).

``PixelProducts`` (``lidar.pixels``) keeps, on the 2 m pixels, the counts of
first, of all and of ground returns and the sum of the intensity of the
first returns, and on 1 m pixels the highest first return above the terrain.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..base.errors import DataError
from .layers import (
    LAYER_EDGES_M,
    LAYER_NAMES,
    MAX_HEIGHT_M,
    MIN_HEIGHT_M,
    cell_index,
    overlap_flags,
)
from .pixels import (  # the 2 m and 1 m pixel products, kept beside the extraction
    PixelProducts,
    add_pixels,
)

HEIGHT_EDGES_M = tuple([k / 10 for k in range(41)] + [4.0 + k / 2 for k in range(1, 113)])
HEIGHT_BINS = len(HEIGHT_EDGES_M) + 1  # 154: below 0 m (to -2 m), 0.1 m to 4 m, 0.5 m to 60 m, and 60 m itself
KINDS = ("all", "first", "last", "single")
STORED_KINDS = ("single", "first_of_several", "last_of_several", "intermediate")  # on disk: each return in one
RETURN_GROUPS = ("ground", "class_3", "class_4", "class_5", "other")
NUMBERS = 5  # returns by return number 1 to 4 and 5 or more; by number of returns of the pulse the same
STRATA = ("ground", *LAYER_NAMES)  # of the intensity: the ground returns, then the other returns by layer
GROUND_HEIGHTS_M = (-1.0, 1.0)  # the ground-return heights of the landscape: 1 cm bins from -1 to +1 m
GROUND_HEIGHT_BIN_M = 0.01
GROUND_HEIGHT_BINS = round((GROUND_HEIGHTS_M[1] - GROUND_HEIGHTS_M[0]) / GROUND_HEIGHT_BIN_M)
ATTRIBUTES = ("red", "green", "blue", "nir")  # point attributes summed when the format has them
SKIPPED_DIMENSIONS = frozenset({
    "X", "Y", "Z", "intensity", "return_number", "number_of_returns", "synthetic", "key_point", "withheld",
    "overlap", "scanner_channel", "scan_direction_flag", "edge_of_flight_line", "classification", "user_data",
    "scan_angle", "scan_angle_rank", "point_source_id", "gps_time", "red", "green", "blue", "nir",
    "classification_flags", "bit_fields", "raw_classification", "wavepacket_index", "wavepacket_offset",
    "wavepacket_size", "return_point_wave_location", "x_t", "y_t", "z_t",
})
SCAN_ANGLE_UNIT = 0.006  # degrees per unit of the scan angle of point formats 6 to 10 (formats 0 to 5: degrees)

_EDGES = np.asarray(HEIGHT_EDGES_M)
# the layer of every bin: that of its lower edge (the layer edges are bin edges)
BIN_LAYER = np.r_[0, np.searchsorted(np.asarray(LAYER_EDGES_M), _EDGES, side="right")].astype(np.int64)


def height_bins(height: np.ndarray) -> np.ndarray:
    """The bin of each height (``HEIGHT_EDGES_M``), with the semantics of the layers: an edge opens its bin."""
    return np.searchsorted(_EDGES, height, side="right")


def recombined(keys: np.ndarray, counts: np.ndarray, *, to_parts: bool) -> tuple[np.ndarray, np.ndarray]:
    """Sparse histograms of ``KINDS`` as those of ``STORED_KINDS``, the parts the kinds are made of (single
    returns, first and last of several, intermediate: each return in one, so fewer and smaller counts), or
    back (``to_parts`` false); the sorted keys and their counts."""
    slot = len(RETURN_GROUPS) * HEIGHT_BINS  # the group and bin of a key, within its cell and kind
    kind, place = (keys // slot) % len(KINDS), keys // (slot * len(KINDS)) * slot + keys % slot
    places, where = np.unique(place, return_inverse=True)
    table = np.zeros((places.size, len(KINDS)), np.int64)
    table[where, kind] = counts
    a, b, c, d = table.T  # all, first, last, single; or single, first and last of several, intermediate
    out = np.stack([d, b - d, c - d, a - b - c + d] if to_parts else [a + b + c + d, a + b, a + c, a], axis=1)
    if (out < 0).any():
        raise DataError("histograms whose kinds are not made of parts (a negative count of a part): a single "
                        "return that is not first and last, or a first or last return not among all")
    row, part = np.nonzero(out)
    found = (places[row] // slot * len(KINDS) + part) * slot + places[row] % slot
    order = np.argsort(found, kind="stable")
    return found[order], out[row, part][order]


def extra_dimensions(point_format: Any) -> list[str]:
    """The numeric point attributes of a point format that are summed: red, green, blue, near infrared and the
    extra dimensions of one value (LAS 1.4), not an undescribed block of extra bytes."""
    scalar = [d.name for d in point_format.dimensions if d.num_elements == 1]
    return [n for n in ATTRIBUTES if n in scalar] + [n for n in scalar if n not in SKIPPED_DIMENSIONS]


def scan_degrees(points: Any) -> np.ndarray | None:
    """The scan angle of a chunk of points in degrees, whatever the encoding of its point format; None without."""
    names = set(points.point_format.dimension_names)
    if "scan_angle" in names:
        return np.asarray(points.scan_angle, dtype=np.float64) * SCAN_ANGLE_UNIT
    if "scan_angle_rank" in names:
        return np.asarray(points.scan_angle_rank, dtype=np.float64)
    return None


class Extraction:
    """The products of ``rows`` x ``cols`` 10 m cells (module docstring), accumulated chunk by chunk."""

    def __init__(self, rows: int, cols: int, attributes: tuple[str, ...] = ()) -> None:
        n = rows * cols
        self.rows, self.cols, self.attributes = rows, cols, tuple(attributes)
        self._parts: list[tuple[np.ndarray, np.ndarray]] = []
        self.keys = np.zeros(0, np.int64)
        self.counts = np.zeros(0, np.int64)
        self.kept = np.zeros((n, 2), np.int64)  # all and first kept returns, whatever their height
        self.return_number = np.zeros((n, NUMBERS), np.int64)
        self.pulse_returns = np.zeros((n, NUMBERS), np.int64)
        self.scan_sum = np.zeros(n, np.float64)
        self.scan_max = np.full(n, -np.inf, np.float64)
        self.gps_min = np.full(n, np.inf, np.float64)
        self.gps_max = np.full(n, -np.inf, np.float64)
        self.gps_week_min = np.full(n, np.inf, np.float64)  # of files of GPS week seconds (no date): apart
        self.gps_week_max = np.full(n, -np.inf, np.float64)
        self._sources: list[np.ndarray] = []
        self.sources = np.zeros(0, np.int64)
        self.intensity_sum = np.zeros((n, 2, len(STRATA)), np.int64)
        self.intensity_sq = np.zeros((n, 2, len(STRATA)), np.int64)
        self.attribute_sum = np.zeros((n, 2, len(self.attributes)), np.float64)
        # the kept returns (all, first) of the cell from files without the attribute: its sum is over the others
        self.attribute_missing = np.zeros((n, 2, len(self.attributes)), np.int64)
        self.dropped: dict[int, np.ndarray] = {}
        self.withheld = np.zeros(n, np.int64)
        self.overlap = np.zeros(n, np.int64)
        self.ground_heights = np.zeros(GROUND_HEIGHT_BINS, np.int64)
        self.seen: dict[str, Any] = {"intensity": [None, None], "scan_degrees": [None, None], "gps": [None, None],
                                     "gps_week": [None, None]}

    @property
    def size(self) -> int:
        return self.rows * self.cols

    # ------------------------------------------------------------------ accumulating

    def add_heights(self, cell: np.ndarray, height: np.ndarray, *, first: np.ndarray, last: np.ndarray,
                    single: np.ndarray, group: np.ndarray, intensity: np.ndarray) -> None:
        """The kept returns within -2 to 60 m of the terrain: histograms and intensity by stratum."""
        cell, height = np.asarray(cell, np.int64), np.asarray(height, np.float64)
        bins = height_bins(height)
        group = np.asarray(group, np.int64)
        base = cell * len(KINDS)
        keys = [(base * len(RETURN_GROUPS) + group) * HEIGHT_BINS + bins]
        for kind, mask in ((1, first), (2, last), (3, single)):
            chosen = np.asarray(mask, bool)
            keys.append(((base[chosen] + kind) * len(RETURN_GROUPS) + group[chosen]) * HEIGHT_BINS + bins[chosen])
        joined = np.concatenate(keys)
        if joined.size:
            self._parts.append(np.unique(joined, return_counts=True))
            if len(self._parts) > 32:
                self._merge()
        ground = group == 0
        stratum = np.where(ground, 0, 1 + BIN_LAYER[bins])
        value = np.asarray(intensity, np.int64)
        for kind, mask in ((0, np.ones(cell.size, bool)), (1, np.asarray(first, bool))):
            index = cell[mask] * len(STRATA) + stratum[mask]
            size = self.size * len(STRATA)
            self.intensity_sum[:, kind] += np.bincount(index, weights=value[mask], minlength=size).astype(
                np.int64).reshape(self.size, len(STRATA))
            self.intensity_sq[:, kind] += np.bincount(index, weights=value[mask].astype(np.float64) ** 2,
                                                      minlength=size).astype(np.int64).reshape(self.size, len(STRATA))
        if value.size:
            self._seen("intensity", value)
        ground_bins = np.floor((height[ground] - GROUND_HEIGHTS_M[0]) / GROUND_HEIGHT_BIN_M)
        self.ground_heights += np.bincount(np.clip(ground_bins, 0, GROUND_HEIGHT_BINS - 1).astype(np.int64),
                                           minlength=GROUND_HEIGHT_BINS)

    def add_kept(self, cell: np.ndarray, *, first: np.ndarray, return_number: np.ndarray,
                 number_of_returns: np.ndarray, scan: np.ndarray | None, source: np.ndarray | None,
                 gps: np.ndarray | None, attributes: dict[str, np.ndarray], gps_week: bool = False) -> None:
        """Every kept return of the cell, whatever its height; ``gps_week``: its GPS time is in week seconds,
        kept apart from adjusted standard GPS time."""
        cell = np.asarray(cell, np.int64)
        first = np.asarray(first, bool)
        n = self.size
        self.kept[:, 0] += np.bincount(cell, minlength=n)
        self.kept[:, 1] += np.bincount(cell[first], minlength=n)
        number = np.clip(np.asarray(return_number, np.int64), 1, NUMBERS) - 1
        pulse = np.clip(np.asarray(number_of_returns, np.int64), 1, NUMBERS) - 1
        known = np.asarray(return_number) > 0  # a format or file without return numbers gives 0
        self.return_number += np.bincount(cell[known] * NUMBERS + number[known], minlength=n * NUMBERS).reshape(
            n, NUMBERS)
        known = np.asarray(number_of_returns) > 0
        self.pulse_returns += np.bincount(cell[known] * NUMBERS + pulse[known], minlength=n * NUMBERS).reshape(
            n, NUMBERS)
        if scan is not None and cell.size:
            angle = np.abs(np.asarray(scan, np.float64))
            self.scan_sum += np.bincount(cell, weights=angle, minlength=n)
            np.maximum.at(self.scan_max, cell, angle)
            self._seen("scan_degrees", np.asarray(scan, np.float64))
        if source is not None and cell.size:
            self._sources.append(np.unique(cell * 65536 + np.asarray(source, np.int64)))
            if len(self._sources) > 32:
                self._sources = [np.unique(np.concatenate(self._sources))]
        if gps is not None and cell.size:
            time = np.asarray(gps, np.float64)
            np.minimum.at(self.gps_week_min if gps_week else self.gps_min, cell, time)
            np.maximum.at(self.gps_week_max if gps_week else self.gps_max, cell, time)
            self._seen("gps_week" if gps_week else "gps", time)
        for j, name in enumerate(self.attributes):
            values = attributes.get(name)
            if values is None:
                self.attribute_missing[:, 0, j] += np.bincount(cell, minlength=n)
                self.attribute_missing[:, 1, j] += np.bincount(cell[first], minlength=n)
                continue
            values = np.asarray(values, np.float64)
            self.attribute_sum[:, 0, j] += np.bincount(cell, weights=values, minlength=n)
            self.attribute_sum[:, 1, j] += np.bincount(cell[first], weights=values[first], minlength=n)

    def add_dropped(self, cell: np.ndarray, classification: np.ndarray, *, withheld: np.ndarray | None,
                    overlap: np.ndarray, dropped: np.ndarray) -> None:
        """Every point of the cell: the counts by class of those not kept, the withheld and the overlap points."""
        cell, classification = np.asarray(cell, np.int64), np.asarray(classification, np.int64)
        n = self.size
        if withheld is not None:
            self.withheld += np.bincount(cell[np.asarray(withheld, bool)], minlength=n)
        self.overlap += np.bincount(cell[np.asarray(overlap, bool)], minlength=n)
        dropped = np.asarray(dropped, bool)
        for value in np.unique(classification[dropped]):
            mask = dropped & (classification == value)
            counts = self.dropped.setdefault(int(value), np.zeros(n, np.int64))
            counts += np.bincount(cell[mask], minlength=n)

    def _seen(self, name: str, values: np.ndarray) -> None:
        low, high = self.seen[name]
        self.seen[name] = [float(values.min()) if low is None else min(low, float(values.min())),
                           float(values.max()) if high is None else max(high, float(values.max()))]

    def ensure_attributes(self, names: tuple[str, ...]) -> None:
        """Make room for the sums of point attributes this extraction did not have yet (another file's)."""
        new = tuple(name for name in names if name not in self.attributes)
        if new:
            self.attributes = (*self.attributes, *new)
            extra = np.zeros((self.size, 2, len(new)), np.float64)
            self.attribute_sum = np.concatenate([self.attribute_sum, extra], axis=2)
            lacking = np.repeat(self.kept[:, :, None], len(new), axis=2)  # every return so far was without them
            self.attribute_missing = np.concatenate([self.attribute_missing, lacking], axis=2)

    # ------------------------------------------------------------------ putting together

    def _merge(self) -> None:
        parts = [(self.keys, self.counts), *self._parts] if self.keys.size else list(self._parts)
        self._parts = []
        if not parts:
            return
        keys = np.concatenate([k for k, _ in parts])
        counts = np.concatenate([c for _, c in parts])
        unique, inverse = np.unique(keys, return_inverse=True)
        self.keys, self.counts = unique, np.bincount(inverse, weights=counts).astype(np.int64)

    def finish(self) -> Extraction:
        """Merge what was accumulated (the histograms and the point sources); return the extraction."""
        self._merge()
        if self._sources:
            self.sources = np.unique(np.concatenate([self.sources, *self._sources]))
            self._sources = []
        return self

    def paste(self, other: Extraction, row0: int, col0: int) -> None:
        """Add ``other``, the extraction of the cells ``row0`` .. and ``col0`` .. of this grid, into it."""
        other.finish()
        rows, cols = slice(row0, row0 + other.rows), slice(col0, col0 + other.cols)

        def place(mine: np.ndarray, theirs: np.ndarray, how: str = "add") -> None:
            view = mine.reshape(self.rows, self.cols, *mine.shape[1:])[rows, cols]
            block = theirs.reshape(other.rows, other.cols, *theirs.shape[1:])
            if how == "add":
                view += block
            elif how == "max":
                np.maximum(view, block, out=view)
            else:
                np.minimum(view, block, out=view)

        def moved(cell: np.ndarray) -> np.ndarray:
            r, c = np.divmod(cell, other.cols)
            return (r + row0) * self.cols + c + col0

        self.ensure_attributes(other.attributes)  # before the kept returns of other are placed
        lacking = self.attribute_missing.reshape(self.rows, self.cols, 2, -1)  # a view: the array is contiguous
        for k, name in enumerate(self.attributes):
            lacking[rows, cols, :, k] += (
                other.attribute_missing.reshape(other.rows, other.cols, 2, -1)[:, :, :, other.attributes.index(name)]
                if name in other.attributes else other.kept.reshape(other.rows, other.cols, 2))
        for name in ("kept", "return_number", "pulse_returns", "scan_sum", "intensity_sum", "intensity_sq",
                     "withheld", "overlap"):
            place(getattr(self, name), getattr(other, name))
        place(self.scan_max, other.scan_max, "max")
        place(self.gps_max, other.gps_max, "max")
        place(self.gps_min, other.gps_min, "min")
        place(self.gps_week_max, other.gps_week_max, "max")
        place(self.gps_week_min, other.gps_week_min, "min")
        mine = self.attribute_sum.reshape(self.rows, self.cols, 2, -1)  # a view: the array is contiguous
        theirs = other.attribute_sum.reshape(other.rows, other.cols, 2, -1)
        for k, name in enumerate(other.attributes):
            mine[rows, cols, :, self.attributes.index(name)] += theirs[:, :, :, k]
        for value, counts in other.dropped.items():
            place(self.dropped.setdefault(value, np.zeros(self.size, np.int64)), counts)
        self.ground_heights += other.ground_heights
        if other.keys.size:
            bins = other.keys % HEIGHT_BINS
            rest = other.keys // HEIGHT_BINS
            group, rest = rest % len(RETURN_GROUPS), rest // len(RETURN_GROUPS)
            kind, cell = rest % len(KINDS), rest // len(KINDS)
            keys = ((moved(cell) * len(KINDS) + kind) * len(RETURN_GROUPS) + group) * HEIGHT_BINS + bins
            self._parts.append((keys, other.counts))
        if other.sources.size:
            cell, source = np.divmod(other.sources, 65536)
            self._sources.append(moved(cell) * 65536 + source)
        for name in self.seen:
            for value in other.seen[name]:
                if value is not None:
                    self._seen(name, np.array([value]))

    # ------------------------------------------------------------------ reading

    def histogram(self, kind: str, groups: tuple[str, ...] = RETURN_GROUPS) -> np.ndarray:
        """The ``(cells, HEIGHT_BINS)`` histogram of one kind, summed over ``groups``."""
        self.finish()
        bins = self.keys % HEIGHT_BINS
        rest = self.keys // HEIGHT_BINS
        group, rest = rest % len(RETURN_GROUPS), rest // len(RETURN_GROUPS)
        wanted = (rest % len(KINDS) == KINDS.index(kind)) & np.isin(group, [RETURN_GROUPS.index(g) for g in groups])
        cell = rest[wanted] // len(KINDS)
        return np.bincount(cell * HEIGHT_BINS + bins[wanted], weights=self.counts[wanted],
                           minlength=self.size * HEIGHT_BINS).astype(np.int64).reshape(self.size, HEIGHT_BINS)

    def layers(self, kind: str) -> np.ndarray:
        """The ``(cells, layers)`` counts of ``lidar.layers`` (``all`` or ``first`` returns), exactly: the other
        returns by the layer of their bin, the ground returns in the lowest layer."""
        self.finish()
        bins = self.keys % HEIGHT_BINS
        rest = self.keys // HEIGHT_BINS
        group, rest = rest % len(RETURN_GROUPS), rest // len(RETURN_GROUPS)
        wanted = rest % len(KINDS) == KINDS.index(kind)
        cell = rest[wanted] // len(KINDS)
        layer = np.where(group[wanted] == 0, 0, BIN_LAYER[bins[wanted]])
        return np.bincount(cell * len(LAYER_NAMES) + layer, weights=self.counts[wanted],
                           minlength=self.size * len(LAYER_NAMES)).astype(np.int64).reshape(self.size, -1)

    def source_counts(self) -> np.ndarray:
        """The number of distinct point source ids (flight lines) of every cell."""
        self.finish()
        return np.bincount(self.sources // 65536, minlength=self.size).astype(np.int64)

    # ------------------------------------------------------------------ storing

    def arrays(self) -> dict[str, np.ndarray]:
        """The arrays of the extraction as kept on disk (``data.products``): dense per cell, the histograms of
        ``STORED_KINDS`` as sorted keys stored by their differences, with their counts."""
        self.finish()
        shape = (self.rows, self.cols)
        keys, counts = recombined(self.keys, self.counts, to_parts=True)
        out: dict[str, np.ndarray] = {
            "hist_key_step": np.diff(keys, prepend=0).astype(np.int64),
            "hist_count": counts.astype(np.uint32),
            "kept": self.kept.reshape(*shape, 2).astype(np.uint32),
            "return_number": self.return_number.reshape(*shape, NUMBERS).astype(np.uint32),
            "pulse_returns": self.pulse_returns.reshape(*shape, NUMBERS).astype(np.uint32),
            "scan_sum": self.scan_sum.reshape(shape),
            "scan_max": np.where(np.isfinite(self.scan_max), self.scan_max, np.nan).astype(np.float32).reshape(shape),
            "gps_min": np.where(np.isfinite(self.gps_min), self.gps_min, np.nan).reshape(shape),
            "gps_max": np.where(np.isfinite(self.gps_max), self.gps_max, np.nan).reshape(shape),
            "gps_week_min": np.where(np.isfinite(self.gps_week_min), self.gps_week_min, np.nan).reshape(shape),
            "gps_week_max": np.where(np.isfinite(self.gps_week_max), self.gps_week_max, np.nan).reshape(shape),
            "sources": self.source_counts().astype(np.uint16).reshape(shape),
            "source_pairs": self.sources.astype(np.int64),
            "intensity_sum": self.intensity_sum.reshape(*shape, 2, len(STRATA)).astype(np.uint64),
            "intensity_sq": self.intensity_sq.reshape(*shape, 2, len(STRATA)).astype(np.uint64),
            "attribute_sum": self.attribute_sum.reshape(*shape, 2, len(self.attributes)),
            "attribute_missing": self.attribute_missing.reshape(*shape, 2, len(self.attributes)).astype(np.uint32),
            "attribute_names": np.array(self.attributes, dtype=str) if self.attributes else np.zeros(0, dtype="<U1"),
            "dropped_classes": np.array(sorted(self.dropped), dtype=np.int64),
            "dropped": (np.stack([self.dropped[c] for c in sorted(self.dropped)], axis=-1)
                        if self.dropped else np.zeros((self.size, 0), np.int64)).reshape(*shape, -1).astype(np.uint32),
            "withheld": self.withheld.reshape(shape).astype(np.uint32),
            "overlap": self.overlap.reshape(shape).astype(np.uint32),
            "ground_heights": self.ground_heights.astype(np.uint64),
            "height_edges": _EDGES.copy(),
            "seen": np.array([json.dumps(self.seen)]),  # the ranges of the attributes, for the record
        }
        return out

    @classmethod
    def from_arrays(cls, arrays: Any) -> Extraction:
        """The extraction kept by ``arrays`` (``Extraction.arrays``)."""
        rows, cols = arrays["kept"].shape[:2]
        names = tuple(str(n) for n in arrays["attribute_names"])
        found = cls(rows, cols, names)
        n = rows * cols
        found.keys, found.counts = recombined(np.cumsum(arrays["hist_key_step"].astype(np.int64)),
                                              arrays["hist_count"].astype(np.int64), to_parts=False)
        found.kept = arrays["kept"].reshape(n, 2).astype(np.int64)
        found.return_number = arrays["return_number"].reshape(n, NUMBERS).astype(np.int64)
        found.pulse_returns = arrays["pulse_returns"].reshape(n, NUMBERS).astype(np.int64)
        found.scan_sum = arrays["scan_sum"].reshape(n).astype(np.float64)
        found.scan_max = np.nan_to_num(arrays["scan_max"].reshape(n).astype(np.float64), nan=-np.inf)
        found.gps_min = np.nan_to_num(arrays["gps_min"].reshape(n), nan=np.inf)
        found.gps_max = np.nan_to_num(arrays["gps_max"].reshape(n), nan=-np.inf)
        if "gps_week_min" in arrays:  # else written before files of week seconds were kept apart
            found.gps_week_min = np.nan_to_num(arrays["gps_week_min"].reshape(n), nan=np.inf)
            found.gps_week_max = np.nan_to_num(arrays["gps_week_max"].reshape(n), nan=-np.inf)
        found.sources = arrays["source_pairs"].astype(np.int64)
        found.intensity_sum = arrays["intensity_sum"].reshape(n, 2, len(STRATA)).astype(np.int64)
        found.intensity_sq = arrays["intensity_sq"].reshape(n, 2, len(STRATA)).astype(np.int64)
        found.attribute_sum = arrays["attribute_sum"].reshape(n, 2, len(names)).astype(np.float64)
        if "attribute_missing" in arrays:  # else written before it was kept: every file had every attribute
            found.attribute_missing = arrays["attribute_missing"].reshape(n, 2, len(names)).astype(np.int64)
        dropped = arrays["dropped"].reshape(n, -1)
        found.dropped = {int(c): dropped[:, j].astype(np.int64) for j, c in enumerate(arrays["dropped_classes"])}
        found.withheld = arrays["withheld"].reshape(n).astype(np.int64)
        found.overlap = arrays["overlap"].reshape(n).astype(np.int64)
        found.ground_heights = arrays["ground_heights"].astype(np.int64)
        if "seen" in arrays:
            found.seen.update(json.loads(str(np.asarray(arrays["seen"]).ravel()[0])))
        return found


def group_of(classification: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """The group of every return (``RETURN_GROUPS``): ground, class 3, 4 or 5, or another kept class."""
    cls = np.asarray(classification)
    return np.select([np.asarray(ground, bool), cls == 3, cls == 4, cls == 5], [0, 1, 2, 3], 4).astype(np.int64)


def chunk_attributes(chunk: Any, attributes: tuple[str, ...], *, week_time: bool = False) -> dict[str, Any]:
    """The point attributes of a chunk that the extraction reads, None for those its format lacks;
    ``week_time``: the GPS time of its file is in week seconds."""
    names = set(chunk.point_format.dimension_names)
    return {
        "return_number": np.asarray(chunk.return_number),
        "number_of_returns": np.asarray(chunk.number_of_returns),
        "intensity": np.asarray(chunk.intensity) if "intensity" in names else np.zeros(len(chunk), np.uint16),
        "scan": scan_degrees(chunk),
        "source": np.asarray(chunk.point_source_id) if "point_source_id" in names else None,
        "gps": np.asarray(chunk.gps_time) if "gps_time" in names else None,
        "gps_week": week_time,
        "withheld": np.asarray(chunk.withheld, bool) if "withheld" in names else None,
        "values": {name: np.asarray(chunk[name]) for name in attributes if name in names},
    }


def subset(found: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """The attributes of ``chunk_attributes`` of the points of ``mask`` only."""
    return {key: ({name: values[mask] for name, values in value.items()} if key == "values"
                  else value if value is None or isinstance(value, bool) else value[mask])
            for key, value in found.items()}


def add_kept_points(extraction: Extraction, cell: np.ndarray, found: dict[str, Any], kept: np.ndarray) -> None:
    """The height-free products of the kept points ``kept`` of a chunk (``chunk_attributes``) at ``cell``."""
    number = found["return_number"][kept]

    def picked(values: np.ndarray | None) -> np.ndarray | None:
        return None if values is None else values[kept]

    extraction.add_kept(cell[kept], first=number == 1, return_number=number,
                        number_of_returns=found["number_of_returns"][kept], scan=picked(found["scan"]),
                        source=picked(found["source"]), gps=picked(found["gps"]),
                        attributes={name: values[kept] for name, values in found["values"].items()},
                        gps_week=bool(found.get("gps_week")))


def flags_of(return_number: np.ndarray, number_of_returns: np.ndarray) -> np.ndarray:
    """First (1), last (2) and single (4) returns, as bits of one byte: first is return number 1 (as the counts
    of the tables), last the number of returns of a pulse that has some, single both, so that every pair of a
    malformed pulse too (number 0, above the returns of its pulse, a pulse of 0 returns) falls in one part of
    ``STORED_KINDS``."""
    number, total = np.asarray(return_number), np.asarray(number_of_returns)
    first, last = number == 1, (number == total) & (total > 0)
    flags: np.ndarray = (first.astype(np.uint8) | last.astype(np.uint8) << 1 | (first & last).astype(np.uint8) << 2)
    return flags


def add_height_points(extraction: Extraction, cell: np.ndarray, height: np.ndarray, flags: np.ndarray,
                      group: np.ndarray, intensity: np.ndarray) -> None:
    """The products of points with their height (within -2 to 60 m: ``good`` of the callers)."""
    flags = np.asarray(flags, np.uint8)
    extraction.add_heights(cell, height, first=(flags & 1) > 0, last=(flags & 2) > 0, single=(flags & 4) > 0,
                           group=group, intensity=intensity)


def extract_chunk(extraction: Extraction, pixels: PixelProducts | None, chunk: Any, *, keep: np.ndarray,
                  height: np.ndarray, ground: np.ndarray, kept_classes: Any, grid: dict[str, Any],
                  window: tuple[int, int], week_time: bool = False) -> None:
    """Add a chunk of the plain path (``layers.count_laz_returns``) to the products: ``keep`` marks its kept
    points, ``height`` their heights above the terrain, ``grid`` the cell grid and ``window`` the first
    sub-cell (row, column) of ``extraction`` on it."""
    x, y = np.asarray(chunk.x, float), np.asarray(chunk.y, float)
    fine_row, fine_col, inside = cell_index(x, y, left=grid["left"], top=grid["top"], n_rows=grid["n_rows"],
                                            n_cols=grid["n_cols"], cell_m=grid["cell_m"], subcells=grid["subcells"])
    fine_row, fine_col = fine_row - window[0], fine_col - window[1]
    inside &= (fine_row >= 0) & (fine_row < extraction.rows) & (fine_col >= 0) & (fine_col < extraction.cols)
    cell = fine_row * extraction.cols + fine_col
    found = chunk_attributes(chunk, extraction.attributes, week_time=week_time)
    classification = np.asarray(chunk.classification)
    add_kept_points(extraction, cell, found, keep & inside)
    extraction.add_dropped(cell[inside], classification[inside],
                           withheld=None if found["withheld"] is None else found["withheld"][inside],
                           overlap=overlap_flags(chunk)[inside],
                           dropped=~np.isin(classification[inside], kept_classes))
    heights = np.full(x.size, np.nan)
    heights[keep] = height
    good = keep & inside & np.isfinite(heights) & (heights >= MIN_HEIGHT_M) & (heights <= MAX_HEIGHT_M)
    flags = flags_of(found["return_number"], found["number_of_returns"])
    group = group_of(classification, ground)
    add_height_points(extraction, cell[good], heights[good], flags[good], group[good], found["intensity"][good])
    if pixels is not None:
        add_pixels(pixels, x[good], y[good], heights[good], (flags[good] & 1) > 0, np.asarray(ground)[good],
                   found["intensity"][good], left=grid["left"], top=grid["top"], pixel_m=grid["pixel_m"],
                   origin=(window[0] * round(grid["cell_m"] / grid["subcells"] / grid["pixel_m"]),
                           window[1] * round(grid["cell_m"] / grid["subcells"] / grid["pixel_m"])))


__all__ = [
    "ATTRIBUTES",
    "BIN_LAYER",
    "GROUND_HEIGHTS_M",
    "GROUND_HEIGHT_BINS",
    "GROUND_HEIGHT_BIN_M",
    "RETURN_GROUPS",
    "HEIGHT_BINS",
    "HEIGHT_EDGES_M",
    "KINDS",
    "NUMBERS",
    "SCAN_ANGLE_UNIT",
    "STRATA",
    "Extraction",
    "PixelProducts",
    "add_height_points",
    "add_kept_points",
    "add_pixels",
    "chunk_attributes",
    "extra_dimensions",
    "extract_chunk",
    "flags_of",
    "group_of",
    "height_bins",
    "scan_degrees",
    "subset",
]
