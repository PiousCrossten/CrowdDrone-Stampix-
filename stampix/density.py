"""Grid-based crowd density: occupancy counts, normalization, hotspots, smoothing."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hotspot:
    gx: int  # column
    gy: int  # row
    count: int


class DensityGrid:
    """Maps pixel positions to a ``rows x cols`` occupancy grid.

    ``Grid cell = floor(x / cell_px), floor(y / cell_px)``. Points outside the
    frame are clamped to the border cells so nothing is silently dropped.
    """

    def __init__(self, width: int, height: int, cell_px: int = 40):
        if width <= 0 or height <= 0 or cell_px <= 0:
            raise ValueError("width, height and cell_px must be positive")
        self.width, self.height, self.cell_px = int(width), int(height), int(cell_px)
        self.cols = -(-self.width // self.cell_px)  # ceil division
        self.rows = -(-self.height // self.cell_px)

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """Return ``(gx, gy)`` for a pixel coordinate."""
        gx = min(max(int(x // self.cell_px), 0), self.cols - 1)
        gy = min(max(int(y // self.cell_px), 0), self.rows - 1)
        return gx, gy

    def accumulate(self, points: Iterable[Sequence[float]]) -> np.ndarray:
        """Count points per cell. Returns an ``int`` array of shape ``(rows, cols)``."""
        counts = np.zeros(self.shape, dtype=np.int32)
        for x, y in points:
            gx, gy = self.cell_of(x, y)
            counts[gy, gx] += 1
        return counts

    def cell_center(self, gx: int, gy: int) -> tuple[int, int]:
        half = self.cell_px // 2
        return gx * self.cell_px + half, gy * self.cell_px + half


def normalize(grid: np.ndarray) -> np.ndarray:
    """Min-max scale to ``[0, 1]``: ``(v - min) / (max - min)``. A flat grid maps to 0."""
    grid = np.asarray(grid, dtype=np.float32)
    if grid.size == 0:
        return grid
    lo, hi = float(grid.min()), float(grid.max())
    if hi - lo < 1e-9:
        return np.zeros_like(grid)
    return (grid - lo) / (hi - lo)


def capacity_density(counts: np.ndarray, capacity_per_cell: float) -> np.ndarray:
    """Absolute density in ``[0, 1]``: share of a cell's safe capacity in use.

    Unlike :func:`normalize`, this does not rescale per frame, so a uniformly
    packed crowd still reads as dangerous.
    """
    if capacity_per_cell <= 0:
        raise ValueError("capacity_per_cell must be positive")
    return np.clip(np.asarray(counts, dtype=np.float32) / capacity_per_cell, 0.0, 1.0)


def persons_per_m2(count: int, area_m2: float) -> float:
    """``Density = Number of persons / Area monitored``."""
    return 0.0 if area_m2 <= 0 else count / area_m2


def hotspots(counts: np.ndarray, min_count: int = 1, top_k: int | None = None) -> list[Hotspot]:
    """Cells with at least ``min_count`` people, densest first."""
    rows, cols = np.nonzero(counts >= min_count)
    spots = [Hotspot(int(c), int(r), int(counts[r, c])) for r, c in zip(rows, cols)]
    spots.sort(key=lambda h: (-h.count, h.gy, h.gx))
    return spots[:top_k] if top_k else spots


class MovingAverage:
    """Sliding-window mean over the last ``window`` values (scalars or arrays)."""

    def __init__(self, window: int = 15):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._buf: deque = deque(maxlen=window)

    def update(self, value):
        self._buf.append(np.asarray(value, dtype=np.float32))
        return self.value

    @property
    def value(self):
        if not self._buf:
            return None
        first = self._buf[0]
        if any(v.shape != first.shape for v in self._buf):
            # Grid shape changed (e.g. new source resolution): restart the window.
            last = self._buf[-1]
            self._buf.clear()
            self._buf.append(last)
            return last if last.ndim else float(last)
        mean = np.mean(np.stack(self._buf), axis=0)
        return mean if mean.ndim else float(mean)

    def __len__(self) -> int:
        return len(self._buf)

    def reset(self) -> None:
        self._buf.clear()
