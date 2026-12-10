"""The pixel products a build keeps beside the extraction of the 10 m cells (issue #93, ``lidar.extract``).

``PixelProducts``: on the 2 m pixels of a grid, the counts of first, of all
and of ground returns and the sum of the intensity of the first returns; on
its 1 m pixels, the highest first return above the terrain.
"""

from __future__ import annotations

import numpy as np


def add_pixels(pixels: PixelProducts, x: np.ndarray, y: np.ndarray, height: np.ndarray, first: np.ndarray,
               ground: np.ndarray, intensity: np.ndarray, *, left: float, top: float, pixel_m: float,
               origin: tuple[int, int]) -> None:
    """Points at their 2 m and 1 m pixels of ``pixels``, whose first 2 m pixel is ``origin`` of the grid at
    (``left``, ``top``)."""
    row = np.clip(np.floor((top - y) / pixel_m).astype(np.int64) - origin[0], 0, pixels.rows - 1)
    col = np.clip(np.floor((x - left) / pixel_m).astype(np.int64) - origin[1], 0, pixels.cols - 1)
    half = pixel_m / 2.0
    fine_row = np.clip(np.floor((top - y) / half).astype(np.int64) - origin[0] * 2, 0, pixels.rows * 2 - 1)
    fine_col = np.clip(np.floor((x - left) / half).astype(np.int64) - origin[1] * 2, 0, pixels.cols * 2 - 1)
    pixels.add(row, col, fine_row, fine_col, first=first, ground=ground, intensity=intensity, height=height)


class PixelProducts:
    """The 2 m pixel counts of first, all and ground returns, the intensity sum of the first returns, and the
    highest first return above the terrain on 1 m pixels, of a grid of ``rows`` x ``cols`` 2 m pixels."""

    def __init__(self, rows: int, cols: int) -> None:
        self.rows, self.cols = rows, cols
        self.first = np.zeros(rows * cols, np.int32)
        self.returns = np.zeros(rows * cols, np.int32)
        self.ground = np.zeros(rows * cols, np.int32)
        self.intensity = np.zeros(rows * cols, np.int64)
        self.height_1m = np.full(rows * cols * 4, -np.inf, np.float32)

    def add(self, pixel_row: np.ndarray, pixel_col: np.ndarray, fine_row: np.ndarray, fine_col: np.ndarray, *,
            first: np.ndarray, ground: np.ndarray, intensity: np.ndarray, height: np.ndarray) -> None:
        """Returns at their 2 m pixel (``pixel_row``, ``pixel_col``) and 1 m pixel (``fine_row``, ``fine_col``)."""
        pixel = np.asarray(pixel_row, np.int64) * self.cols + np.asarray(pixel_col, np.int64)
        first, ground = np.asarray(first, bool), np.asarray(ground, bool)
        size = self.rows * self.cols
        self.returns += np.bincount(pixel, minlength=size)
        self.first += np.bincount(pixel[first], minlength=size)
        self.ground += np.bincount(pixel[ground], minlength=size)
        self.intensity += np.bincount(pixel[first], weights=np.asarray(intensity, np.float64)[first],
                                      minlength=size).astype(np.int64)
        fine = np.asarray(fine_row, np.int64)[first] * (self.cols * 2) + np.asarray(fine_col, np.int64)[first]
        np.maximum.at(self.height_1m, fine, np.asarray(height, np.float64)[first])

    def paste(self, other: PixelProducts, row0: int, col0: int) -> None:
        """Put ``other``, the pixels ``row0`` .. and ``col0`` .. of this grid, in place (the blocks do not overlap)."""
        for name in ("first", "returns", "ground", "intensity"):
            view = getattr(self, name).reshape(self.rows, self.cols)
            view[row0:row0 + other.rows, col0:col0 + other.cols] += getattr(other, name).reshape(other.rows,
                                                                                                 other.cols)
        view = self.height_1m.reshape(self.rows * 2, self.cols * 2)
        block = other.height_1m.reshape(other.rows * 2, other.cols * 2)
        target = view[row0 * 2:(row0 + other.rows) * 2, col0 * 2:(col0 + other.cols) * 2]
        np.maximum(target, block, out=target)


__all__ = ["PixelProducts", "add_pixels"]
