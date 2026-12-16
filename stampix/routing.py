"""Density-aware evacuation routing with Dijkstra's algorithm on the crowd grid.

Each cell's traversal cost grows with its crowd density, so the shortest path is
the *safest reasonable* path rather than the geometrically shortest one.

* ``fast`` mode:    cost = 1 + 2 * d          (prefers short routes, mild avoidance)
* ``comfort`` mode: cost = 1 + 12 * d ** 2    (strongly avoids dense areas)

Cells at or above ``block_at`` density are impassable (except start and goal).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

Cell = tuple[int, int]  # (row, col)

_STEPS_4 = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
_STEPS_8 = _STEPS_4 + [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


@dataclass
class Route:
    path: list[Cell]
    cost: float
    goal: Cell

    @property
    def length(self) -> int:
        return len(self.path)


def density_cost(density: np.ndarray, mode: str = "fast", block_at: float | None = 0.95) -> np.ndarray:
    d = np.clip(np.asarray(density, dtype=np.float64), 0.0, 1.0)
    if mode == "fast":
        cost = 1.0 + 2.0 * d
    elif mode == "comfort":
        cost = 1.0 + 12.0 * d**2
    else:
        raise ValueError(f"unknown mode '{mode}' (use 'fast' or 'comfort')")
    if block_at is not None:
        cost[d >= block_at] = np.inf
    return cost


def dijkstra(cost: np.ndarray, start: Cell, goals: Iterable[Cell], diagonal: bool = True) -> Route | None:
    """Cheapest path from ``start`` to the nearest (by cost) of ``goals``.

    Entering a cell costs ``step_length * cost[cell]``. ``np.inf`` cells are walls,
    but the start and goal cells are always enterable (a person standing in a dense
    cell must still be routed out of it). Returns ``None`` if no goal is reachable.
    """
    cost = np.asarray(cost, dtype=np.float64)
    rows, cols = cost.shape
    goal_set = {tuple(g) for g in goals}
    if not goal_set:
        raise ValueError("at least one goal is required")
    for r, c in [start, *goal_set]:
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"cell {(r, c)} outside grid {cost.shape}")

    steps = _STEPS_8 if diagonal else _STEPS_4
    dist = np.full(cost.shape, np.inf)
    prev: dict[Cell, Cell] = {}
    dist[start] = 0.0
    heap: list[tuple[float, Cell]] = [(0.0, tuple(start))]
    while heap:
        d, cell = heapq.heappop(heap)
        if d > dist[cell]:
            continue
        if cell in goal_set:
            path = [cell]
            while path[-1] != tuple(start):
                path.append(prev[path[-1]])
            return Route(path[::-1], float(d), cell)
        r, c = cell
        for dr, dc, length in steps:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            step = cost[nr, nc]
            if not np.isfinite(step):
                if (nr, nc) not in goal_set:
                    continue
                step = 1.0
            if diagonal and dr and dc and not (np.isfinite(cost[r, nc]) or np.isfinite(cost[nr, c])):
                continue  # do not cut a corner between two walls
            nd = d + length * step
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                prev[(nr, nc)] = cell
                heapq.heappush(heap, (nd, (nr, nc)))
    return None


def plan_evacuation(
    density: np.ndarray,
    start: Cell,
    exits: Sequence[Cell],
    mode: str = "fast",
    block_at: float | None = 0.95,
) -> Route | None:
    """Convenience wrapper: density grid in, best exit route out."""
    return dijkstra(density_cost(density, mode, block_at), start, exits)
