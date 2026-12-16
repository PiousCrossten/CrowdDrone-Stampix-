"""Event-driven alerting: raise an alert when ``Risk Score > threshold``.

Alerts are de-duplicated with a cooldown, but an *escalation* (WARNING ->
CRITICAL) is always raised immediately. Optional webhook delivery runs in a
background thread so a slow endpoint never stalls the video loop.
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .risk import RiskLevel, RiskReport

log = logging.getLogger(__name__)


@dataclass
class Alert:
    id: int
    level: str
    score: float
    message: str
    cell: tuple[int, int] | None
    timestamp: float

    def to_dict(self) -> dict:
        return asdict(self)


class AlertManager:
    def __init__(self, cooldown_s: float = 10.0, webhook_url: str | None = None, history: int = 200):
        self.cooldown_s = cooldown_s
        self.webhook_url = webhook_url
        self.history: deque[Alert] = deque(maxlen=history)
        self._ids = itertools.count(1)
        self._last_time = -float("inf")
        self._last_level = RiskLevel.NORMAL
        self._subscribers: list[Callable[[Alert], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, fn: Callable[[Alert], None]) -> None:
        self._subscribers.append(fn)

    def evaluate(self, report: RiskReport, now: float | None = None) -> Alert | None:
        now = time.time() if now is None else now
        level = report.level
        escalated = level.rank > self._last_level.rank
        self._last_level = level
        if level is RiskLevel.NORMAL:
            return None
        if not escalated and now - self._last_time < self.cooldown_s:
            return None

        cell = (report.hot_cells[0].gx, report.hot_cells[0].gy) if report.hot_cells else None
        where = f" at grid cell {cell}" if cell else ""
        verb = "Critical crowd pressure" if level is RiskLevel.CRITICAL else "Rising crowd density"
        alert = Alert(next(self._ids), level.value, round(report.score, 3), f"{verb}{where}", cell, now)
        with self._lock:
            self.history.append(alert)
        self._last_time = now
        for fn in self._subscribers:
            try:
                fn(alert)
            except Exception:  # a broken subscriber must not break the pipeline
                log.exception("alert subscriber failed")
        if self.webhook_url:
            threading.Thread(target=self._post, args=(alert,), daemon=True).start()
        return alert

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            return [a.to_dict() for a in list(self.history)[-limit:]][::-1]

    def _post(self, alert: Alert) -> None:
        try:
            req = urllib.request.Request(
                self.webhook_url,  # type: ignore[arg-type]
                data=json.dumps(alert.to_dict()).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5).close()
        except Exception as exc:
            log.warning("webhook delivery failed: %s", exc)
