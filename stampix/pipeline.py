"""End-to-end processing: frame -> detections -> tracks -> density/motion -> risk -> alerts.

:class:`CrowdAnalyzer` is the synchronous core (one call per frame, easy to test).
:class:`StreamProcessor` runs it on a video source in a background thread and keeps
the latest rendered frames and statistics for the web server.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .alerts import Alert, AlertManager
from .config import Settings
from .density import DensityGrid, MovingAverage, capacity_density, hotspots, persons_per_m2
from .detector import Detection, Detector, PersonDetector
from .motion import flow_field, track_motion
from .render import GridRenderer, draw_detections, encode_jpeg, heatmap_overlay
from .risk import RiskAssessor, RiskReport
from .tracking import TrackRegistry

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    detections: list[Detection]
    counts: np.ndarray
    report: RiskReport
    stats: dict
    alert: Alert | None = None
    instability: np.ndarray | None = None


class CrowdAnalyzer:
    """Stateful per-stream analysis. Create one per video source."""

    def __init__(self, width: int, height: int, settings: Settings | None = None):
        self.settings = settings or Settings()
        s = self.settings
        self.grid = DensityGrid(width, height, s.grid.cell_px)
        self.registry = TrackRegistry(s.tracking.min_hits, s.tracking.trail_length, s.tracking.max_age_frames)
        self.risk = RiskAssessor(s.risk)
        self.alerts = AlertManager(s.alerts.cooldown_s, s.alerts.webhook_url)
        self.count_avg = MovingAverage(s.risk.smoothing_window)

    def process(self, detections: list[Detection], t: float) -> FrameResult:
        centers = [d.center for d in detections]
        counts = self.grid.accumulate(centers)

        tracked = [d for d in detections if d.track_id is not None]
        self.registry.update(t, [d.track_id for d in tracked], [d.center for d in tracked])
        motions = [m for tr in self.registry.active_tracks() if (m := track_motion(tr.track_id, tr.history))]
        flow = flow_field(
            motions, self.grid.shape, self.grid.cell_px, accel_threshold=self.settings.risk.accel_threshold
        )
        # Without tracked IDs (still images) there is no motion signal at all.
        instability = flow.instability() if tracked else None

        report = self.risk.assess(counts, instability)
        alert = self.alerts.evaluate(report, now=time.time())

        n = len(detections)
        area = self.grid.rows * self.grid.cols * self.settings.grid.cell_area_m2
        stats = {
            "current_people": n,
            "smoothed_people": round(float(self.count_avg.update(n)), 1),
            "unique_people": self.registry.unique_count if tracked else n,
            "active_cells": int(np.count_nonzero(counts)),
            "persons_per_m2": round(persons_per_m2(n, area), 4),
            "peak_cell_count": int(counts.max(initial=0)),
            "top_cells": [{"gx": h.gx, "gy": h.gy, "count": h.count} for h in hotspots(counts, 1, 5)],
            "mean_speed_px_s": round(float(np.mean([m.speed for m in motions])) if motions else 0.0, 1),
            "risk": report.to_dict(),
            "risk_level": report.level.value,
            "risk_score": round(report.score, 3),
        }
        return FrameResult(detections, counts, report, stats, alert, instability)


def analyze_image(image: np.ndarray, detector: Detector, settings: Settings | None = None) -> FrameResult:
    """One-shot analysis of a still image (no tracking, no temporal terms)."""
    h, w = image.shape[:2]
    analyzer = CrowdAnalyzer(w, h, settings)
    return analyzer.process(detector.detect(image), t=0.0)


@dataclass
class _Snapshot:
    original: bytes | None = None
    grid: bytes | None = None
    heatmap: bytes | None = None
    stats: dict = field(default_factory=dict)


class StreamProcessor(threading.Thread):
    """Background worker that reads a video source and publishes JPEG frames + stats."""

    def __init__(self, settings: Settings, detector: Detector | None = None, source: str | None = None):
        super().__init__(daemon=True, name="stampix-stream")
        self.settings = settings
        self.detector = detector or PersonDetector(settings.detector)
        self.source = source or settings.source.uri
        self._snap = _Snapshot()
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self.analyzer: CrowdAnalyzer | None = None
        self.error: str | None = None

    # ---- public, thread-safe accessors -------------------------------------------------
    def frame(self, kind: str) -> bytes | None:
        with self._lock:
            return getattr(self._snap, kind, None)

    def stats(self) -> dict:
        with self._lock:
            return dict(self._snap.stats)

    def alerts(self, limit: int = 20) -> list[dict]:
        return self.analyzer.alerts.recent(limit) if self.analyzer else []

    def stop(self) -> None:
        self._stop_evt.set()

    # ---- worker -----------------------------------------------------------------------
    def _open(self):
        import cv2

        src: int | str = int(self.source) if str(self.source).isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video source: {self.source}")
        return cap

    def run(self) -> None:  # pragma: no cover - exercised manually with real video
        import cv2

        try:
            cap = self._open()
        except Exception as exc:
            self.error = str(exc)
            log.error("%s", exc)
            return
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.analyzer = CrowdAnalyzer(w, h, self.settings)
        renderer = GridRenderer(w, h, self.settings.grid.cell_px)
        prev = time.perf_counter()
        fps_avg = MovingAverage(20)
        q = self.settings.server.jpeg_quality
        log.info("streaming %s (%dx%d)", self.source, w, h)
        while not self._stop_evt.is_set():
            ok, frame = cap.read()
            if not ok:
                if self.settings.source.loop and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            now = time.perf_counter()
            result = self.step(frame, now, renderer, q)
            fps = fps_avg.update(1.0 / max(now - prev, 1e-6))
            prev = now
            result.stats["fps"] = round(float(fps), 1)
            with self._lock:
                self._snap.stats = result.stats
        cap.release()

    def step(self, frame: np.ndarray, t: float, renderer: GridRenderer, quality: int = 80) -> FrameResult:
        """Process one frame and publish the rendered views."""
        assert self.analyzer is not None
        dets = self.detector.track(frame)
        result = self.analyzer.process(dets, t)
        stats = result.stats
        original = draw_detections(frame, dets)
        grid = renderer.render(result.counts, self.analyzer.registry.active_tracks(), stats, result.report)
        density = capacity_density(result.counts, self.settings.risk.capacity_per_cell)
        heat = heatmap_overlay(frame, density)
        with self._lock:
            self._snap.original = encode_jpeg(original, quality)
            self._snap.grid = encode_jpeg(grid, quality)
            self._snap.heatmap = encode_jpeg(heat, quality)
            self._snap.stats = stats
        if result.alert:
            log.warning("ALERT %s: %s", result.alert.level, result.alert.message)
        return result
