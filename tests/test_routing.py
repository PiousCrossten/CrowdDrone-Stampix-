import numpy as np
import pytest

from stampix.routing import density_cost, dijkstra, plan_evacuation


def test_straight_line_on_empty_grid():
    r = plan_evacuation(np.zeros((5, 5)), (2, 0), [(2, 4)])
    assert r.path[0] == (2, 0) and r.path[-1] == (2, 4)
    assert r.length == 5
    assert r.cost == pytest.approx(4.0)


def test_picks_nearest_exit():
    r = plan_evacuation(np.zeros((5, 5)), (0, 0), [(4, 4), (0, 2)])
    assert r.goal == (0, 2)


def test_avoids_dense_wall():
    d = np.zeros((5, 5))
    d[0:4, 2] = 1.0  # crowd wall with a gap at the bottom
    r = plan_evacuation(d, (0, 0), [(0, 4)])
    assert all(d[c] < 0.95 for c in r.path)
    assert (4, 2) in r.path


def test_comfort_mode_takes_detour():
    d = np.zeros((5, 7))
    d[1:4, 1:6] = 0.25  # moderately crowded block on the direct line, free lanes at top/bottom
    fast = plan_evacuation(d, (2, 0), [(2, 6)], mode="fast")
    comfort = plan_evacuation(d, (2, 0), [(2, 6)], mode="comfort")
    assert all(r == 2 for r, _ in fast.path)  # fast cuts straight through
    assert sum(d[c] for c in comfort.path) < sum(d[c] for c in fast.path)


def test_unreachable_returns_none():
    d = np.zeros((3, 3))
    d[:, 1] = 1.0
    assert plan_evacuation(d, (0, 0), [(0, 2)]) is None


def test_start_inside_dense_cell_still_routes():
    d = np.zeros((3, 3))
    d[1, 1] = 1.0
    assert plan_evacuation(d, (1, 1), [(0, 0)]) is not None


def test_bad_input():
    with pytest.raises(ValueError):
        density_cost(np.zeros((2, 2)), mode="teleport")
    with pytest.raises(ValueError):
        dijkstra(np.ones((2, 2)), (0, 0), [(5, 5)])
