import numpy as np

from stampix.config import RiskConfig
from stampix.risk import RiskAssessor, RiskLevel


def test_empty_is_normal():
    r = RiskAssessor().assess(np.zeros((4, 4), int))
    assert r.level is RiskLevel.NORMAL and r.score == 0


def test_packed_cell_is_critical():
    counts = np.zeros((4, 4), int)
    counts[1, 2] = 6
    instability = np.zeros((4, 4), np.float32)
    instability[1, 2] = 1.0
    r = RiskAssessor().assess(counts, instability)
    assert r.level is RiskLevel.CRITICAL
    assert (r.hot_cells[0].gx, r.hot_cells[0].gy) == (2, 1)


def test_motion_needs_presence():
    counts = np.zeros((2, 2), int)
    counts[0, 0] = 1
    instability = np.ones((2, 2), np.float32)
    r = RiskAssessor().assess(counts, instability)
    assert r.level is RiskLevel.NORMAL  # one person running is not a stampede


def test_hysteresis_prevents_flicker():
    cfg = RiskConfig(w_density=1.0, w_motion=0, w_temporal=0, warning=0.5, critical=0.9, hysteresis=0.1)
    ra = RiskAssessor(cfg)
    cell = lambda n: np.array([[n]])  # noqa: E731
    assert ra.assess(cell(3.3)).level is RiskLevel.WARNING  # 0.55
    assert ra.assess(cell(2.9)).level is RiskLevel.WARNING  # 0.48: inside hysteresis band
    assert ra.assess(cell(2.0)).level is RiskLevel.NORMAL  # 0.33: clearly below


def test_surge_raises_temporal_term():
    cfg = RiskConfig(w_density=0, w_motion=0, w_temporal=1.0, warning=0.4, critical=0.9)
    ra = RiskAssessor(cfg)
    for _ in range(5):
        ra.assess(np.array([[0]]))
    assert ra.assess(np.array([[6]])).score > 0.9
