"""Stampede-risk scoring: ``Risk = f(Density, Motion instability, Temporal variation)``.

Per cell::

    score = w_d * density + w_m * instability * presence + w_t * |density - smoothed_density|

``density`` is occupancy relative to safe capacity (not per-frame min-max, so a
uniformly packed crowd still scores high). ``presence`` damps motion signals in
nearly empty cells so one person running cannot raise an alert. When no motion
information exists (a still image), the motion weight is folded into density. The global level
uses hysteresis so the status does not flicker around a threshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

import numpy as np

from .config import RiskConfig
from .density import MovingAverage, capacity_density


class RiskLevel(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return {"NORMAL": 0, "WARNING": 1, "CRITICAL": 2}[self.value]


@dataclass
class CellRisk:
    gx: int
    gy: int
    score: float
    level: RiskLevel


@dataclass
class RiskReport:
    score: float
    level: RiskLevel
    hot_cells: list[CellRisk] = field(default_factory=list)
    mean_density: float = 0.0
    score_grid: np.ndarray | None = None

    def to_dict(self, top_k: int = 10) -> dict:
        return {
            "score": round(self.score, 4),
            "level": self.level.value,
            "mean_density": round(self.mean_density, 4),
            "hot_cells": [
                {**asdict(c), "score": round(c.score, 4), "level": c.level.value} for c in self.hot_cells[:top_k]
            ],
        }


class RiskAssessor:
    def __init__(self, cfg: RiskConfig | None = None):
        self.cfg = cfg or RiskConfig()
        self._density_avg = MovingAverage(self.cfg.smoothing_window)
        self.level = RiskLevel.NORMAL

    def classify(self, score: float) -> RiskLevel:
        if score >= self.cfg.critical:
            return RiskLevel.CRITICAL
        if score >= self.cfg.warning:
            return RiskLevel.WARNING
        return RiskLevel.NORMAL

    def _with_hysteresis(self, score: float) -> RiskLevel:
        raw = self.classify(score)
        if raw.rank >= self.level.rank:
            self.level = raw
            return raw
        # Only step down once the score is clearly below the current level's threshold.
        h = self.cfg.hysteresis
        threshold = self.cfg.critical if self.level is RiskLevel.CRITICAL else self.cfg.warning
        if score < threshold - h:
            self.level = raw
        return self.level

    def assess(self, counts: np.ndarray, instability: np.ndarray | None = None) -> RiskReport:
        cfg = self.cfg
        density = capacity_density(counts, cfg.capacity_per_cell)
        w_density, w_motion = cfg.w_density, cfg.w_motion
        if instability is None or instability.shape != density.shape:
            instability = np.zeros_like(density)
            w_density, w_motion = w_density + w_motion, 0.0

        previous = self._density_avg.value
        if previous is None or np.shape(previous) != density.shape:
            temporal = np.zeros_like(density)
        else:
            temporal = np.abs(density - previous)
        self._density_avg.update(density)

        presence = np.clip(density * 2.0, 0.0, 1.0)
        grid = w_density * density + w_motion * instability * presence + cfg.w_temporal * temporal
        grid = np.clip(grid, 0.0, 1.0).astype(np.float32)

        score = float(grid.max(initial=0.0))
        level = self._with_hysteresis(score)

        rows, cols = np.nonzero(grid >= cfg.warning)
        hot = [
            CellRisk(int(c), int(r), float(grid[r, c]), self.classify(float(grid[r, c])))
            for r, c in zip(rows, cols)
        ]
        hot.sort(key=lambda c: -c.score)
        occupied = density[counts > 0]
        mean_density = float(occupied.mean()) if occupied.size else 0.0
        return RiskReport(score, level, hot, mean_density, grid)

    def reset(self) -> None:
        self._density_avg.reset()
        self.level = RiskLevel.NORMAL
