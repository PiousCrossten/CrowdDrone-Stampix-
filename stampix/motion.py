"""Motion features from track trajectories.

``Velocity = change in position / time``. From per-person velocities we compute
per-cell crowd-flow indicators that precede crushes:

* **direction variance**: circular variance ``1 - |mean unit vector|``; 0 = everyone
  moves the same way, 1 = turbulent / chaotic flow.
* **counter-flow ratio**: share of movers heading > 120 deg away from the cell's
  dominant direction (people pushing against the flow).
* **acceleration spikes**: share of movers whose speed changed faster than a threshold
  (sudden surges or panic).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

COUNTERFLOW_COS = math.cos(math.radians(120))


@dataclass(frozen=True)
class TrackMotion:
    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    accel: float  # magnitude of change in speed, px/s^2

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


def track_motion(track_id: int, history: Sequence[tuple[float, float, float]], span: int = 5) -> TrackMotion | None:
    """Estimate velocity/acceleration from the last ``span`` ``(t, x, y)`` samples."""
    if len(history) < 2:
        return None
    pts = list(history)[-max(span, 2):]
    t0, x0, y0 = pts[0]
    t1, x1, y1 = pts[-1]
    dt = t1 - t0
    if dt <= 0:
        return None
    vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
    accel = 0.0
    if len(pts) >= 3:
        mid = len(pts) // 2
        tm, xm, ym = pts[mid]
        d1, d2 = tm - t0, t1 - tm
        if d1 > 0 and d2 > 0:
            s1 = math.hypot(xm - x0, ym - y0) / d1
            s2 = math.hypot(x1 - xm, y1 - ym) / d2
            accel = abs(s2 - s1) / ((d1 + d2) / 2)
    return TrackMotion(track_id, x1, y1, vx, vy, accel)


@dataclass
class FlowField:
    mean_speed: np.ndarray
    direction_variance: np.ndarray
    counterflow: np.ndarray
    accel_spikes: np.ndarray
    movers: np.ndarray

    def instability(self) -> np.ndarray:
        """Single ``[0, 1]`` motion-instability score per cell."""
        score = 0.5 * self.direction_variance + 0.3 * self.counterflow + 0.2 * self.accel_spikes
        return np.clip(score, 0.0, 1.0).astype(np.float32)


def flow_field(
    motions: Iterable[TrackMotion],
    shape: tuple[int, int],
    cell_px: int,
    min_speed: float = 5.0,
    accel_threshold: float = 150.0,
) -> FlowField:
    """Aggregate per-track motion into per-cell flow statistics.

    Tracks slower than ``min_speed`` px/s are treated as standing still: they add
    to nothing here (density already counts them) and do not dilute direction.
    """
    rows, cols = shape
    sum_ux = np.zeros(shape, np.float32)
    sum_uy = np.zeros(shape, np.float32)
    sum_speed = np.zeros(shape, np.float32)
    n = np.zeros(shape, np.int32)
    spikes = np.zeros(shape, np.int32)
    by_cell: dict[tuple[int, int], list[tuple[float, float]]] = {}

    for m in motions:
        speed = m.speed
        if speed < min_speed:
            continue
        r = min(max(int(m.y // cell_px), 0), rows - 1)
        c = min(max(int(m.x // cell_px), 0), cols - 1)
        ux, uy = m.vx / speed, m.vy / speed
        sum_ux[r, c] += ux
        sum_uy[r, c] += uy
        sum_speed[r, c] += speed
        n[r, c] += 1
        if m.accel >= accel_threshold:
            spikes[r, c] += 1
        by_cell.setdefault((r, c), []).append((ux, uy))

    with np.errstate(invalid="ignore", divide="ignore"):
        safe_n = np.maximum(n, 1)
        resultant = np.hypot(sum_ux, sum_uy) / safe_n
        dir_var = np.where(n >= 2, 1.0 - resultant, 0.0)
        mean_speed = np.where(n > 0, sum_speed / safe_n, 0.0)
        accel_ratio = np.where(n > 0, spikes / safe_n, 0.0)

    counter = np.zeros(shape, np.float32)
    for (r, c), units in by_cell.items():
        if len(units) < 2:
            continue
        mx, my = sum_ux[r, c], sum_uy[r, c]
        norm = math.hypot(mx, my)
        if norm < 1e-6:
            # Perfectly opposed streams: half the crowd is counter-flowing.
            counter[r, c] = 0.5
            continue
        mx, my = mx / norm, my / norm
        against = sum(1 for ux, uy in units if ux * mx + uy * my < COUNTERFLOW_COS)
        counter[r, c] = against / len(units)

    return FlowField(
        mean_speed.astype(np.float32),
        np.clip(dir_var, 0, 1).astype(np.float32),
        counter,
        accel_ratio.astype(np.float32),
        n,
    )
