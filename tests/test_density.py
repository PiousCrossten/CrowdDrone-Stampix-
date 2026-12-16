import numpy as np
import pytest

from stampix.density import DensityGrid, MovingAverage, capacity_density, hotspots, normalize, persons_per_m2


def test_grid_shape_uses_ceil():
    g = DensityGrid(100, 50, 40)
    assert g.shape == (2, 3)


def test_accumulate_counts_and_clamps():
    g = DensityGrid(120, 80, 40)
    counts = g.accumulate([(10, 10), (15, 20), (119, 79), (500, -5)])
    assert counts[0, 0] == 2
    assert counts[1, 2] == 1
    assert counts[0, 2] == 1  # (500, -5) clamped to top-right cell
    assert counts.sum() == 4


def test_normalize_range_and_flat():
    assert normalize(np.array([[2, 4], [6, 2]])).max() == pytest.approx(1.0)
    assert normalize(np.array([[2, 4], [6, 2]])).min() == pytest.approx(0.0)
    assert not normalize(np.full((3, 3), 5)).any()


def test_capacity_density_is_absolute():
    d = capacity_density(np.full((2, 2), 6), capacity_per_cell=6)
    assert np.allclose(d, 1.0)  # uniformly packed crowd still reads as full
    assert capacity_density(np.array([[12]]), 6)[0, 0] == 1.0


def test_hotspots_sorted():
    counts = np.array([[0, 3], [5, 1]])
    spots = hotspots(counts, min_count=2)
    assert [(h.gx, h.gy, h.count) for h in spots] == [(0, 1, 5), (1, 0, 3)]


def test_persons_per_m2():
    assert persons_per_m2(20, 10) == 2.0
    assert persons_per_m2(5, 0) == 0.0


def test_moving_average_scalar_and_array():
    m = MovingAverage(3)
    for v in [1, 2, 3, 4]:
        m.update(v)
    assert m.value == pytest.approx(3.0)
    a = MovingAverage(2)
    a.update(np.zeros((2, 2)))
    a.update(np.ones((2, 2)))
    assert np.allclose(a.value, 0.5)
    a.update(np.ones((3, 3)))  # shape change restarts the window
    assert a.value.shape == (3, 3)
