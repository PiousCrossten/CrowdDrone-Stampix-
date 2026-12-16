import pytest

from stampix.motion import TrackMotion, flow_field, track_motion


def test_velocity_from_history():
    m = track_motion(1, [(0.0, 0, 0), (1.0, 10, 0), (2.0, 20, 0)])
    assert m.vx == pytest.approx(10)
    assert m.vy == pytest.approx(0)
    assert m.accel == pytest.approx(0)


def test_acceleration_detected():
    m = track_motion(1, [(0.0, 0, 0), (1.0, 5, 0), (2.0, 50, 0)])
    assert m.accel > 30


def test_needs_two_points():
    assert track_motion(1, [(0.0, 0, 0)]) is None


def _m(x, y, vx, vy, accel=0.0):
    return TrackMotion(0, x, y, vx, vy, accel)


def test_aligned_flow_is_stable():
    f = flow_field([_m(10, 10, 20, 0), _m(15, 12, 22, 1), _m(20, 20, 18, -1)], (2, 2), 40)
    assert f.direction_variance[0, 0] < 0.05
    assert f.counterflow[0, 0] == 0
    assert f.instability()[0, 0] < 0.05


def test_counterflow_and_turbulence():
    f = flow_field([_m(10, 10, 20, 0), _m(12, 10, 20, 0), _m(14, 10, 20, 0), _m(16, 10, -20, 0)], (1, 1), 40)
    assert f.counterflow[0, 0] == pytest.approx(0.25)
    assert f.direction_variance[0, 0] > 0.4


def test_slow_movers_ignored():
    f = flow_field([_m(10, 10, 1, 0), _m(10, 10, -1, 0)], (1, 1), 40)
    assert f.movers[0, 0] == 0
