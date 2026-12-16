import numpy as np

from stampix.alerts import AlertManager
from stampix.risk import CellRisk, RiskLevel, RiskReport


def report(level, score=0.8):
    return RiskReport(score, level, [CellRisk(3, 4, score, level)])


def test_normal_never_alerts():
    assert AlertManager().evaluate(report(RiskLevel.NORMAL, 0.1), now=0) is None


def test_cooldown_and_escalation():
    am = AlertManager(cooldown_s=10)
    a = am.evaluate(report(RiskLevel.WARNING, 0.5), now=0)
    assert a and a.cell == (3, 4)
    assert am.evaluate(report(RiskLevel.WARNING, 0.5), now=5) is None  # cooldown
    assert am.evaluate(report(RiskLevel.CRITICAL), now=6).level == "CRITICAL"  # escalation bypasses it
    assert am.evaluate(report(RiskLevel.CRITICAL), now=20) is not None
    assert [x["id"] for x in am.recent()] == [3, 2, 1]


def test_subscriber_errors_are_contained():
    am = AlertManager()
    got = []
    am.subscribe(lambda a: 1 / 0)
    am.subscribe(got.append)
    am.evaluate(report(RiskLevel.CRITICAL), now=0)
    assert len(got) == 1


def test_report_dict():
    d = report(RiskLevel.WARNING, 0.5).to_dict()
    assert d["level"] == "WARNING" and d["hot_cells"][0]["gx"] == 3
    assert np.isfinite(d["score"])
