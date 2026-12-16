"""OpenCV renderers: annotated camera view, 2D occupancy grid, density heatmap."""

from __future__ import annotations

import colorsys
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from .detector import Detection
from .risk import RiskLevel, RiskReport
from .tracking import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (40, 44, 52)
GRID_LINE = (97, 218, 251)
ACCENT = (0, 255, 127)
WHITE = (255, 255, 255)
LEVEL_BGR = {RiskLevel.NORMAL: (80, 200, 80), RiskLevel.WARNING: (0, 190, 255), RiskLevel.CRITICAL: (40, 40, 235)}


def track_color(track_id: int) -> tuple[int, int, int]:
    """Stable, well-separated colour per ID (golden-ratio hue walk), BGR."""
    h = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_detections(frame: np.ndarray, dets: Iterable[Detection]) -> np.ndarray:
    out = frame.copy()
    for d in dets:
        color = track_color(d.track_id) if d.track_id is not None else (255, 128, 0)
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, color, 2)
        label = f"id:{d.track_id} {d.conf:.2f}" if d.track_id is not None else f"{d.conf:.2f}"
        cv2.putText(out, label, (p1[0], max(p1[1] - 5, 12)), FONT, 0.45, color, 1, cv2.LINE_AA)
    return out


class GridRenderer:
    """The "2D Grid View": occupancy counts, glowing tracked people and fading trails."""

    def __init__(self, width: int, height: int, cell_px: int = 40):
        self.width, self.height, self.cell_px = width, height, cell_px
        base = np.zeros((height, width, 3), np.uint8)
        base[:] = BG
        for x in range(0, width, cell_px):
            cv2.line(base, (x, 0), (x, height), (30, 30, 40), 3)
            cv2.line(base, (x, 0), (x, height), GRID_LINE, 1)
        for y in range(0, height, cell_px):
            cv2.line(base, (0, y), (width, y), (30, 30, 40), 3)
            cv2.line(base, (0, y), (width, y), GRID_LINE, 1)
        self._base = base

    def render(
        self,
        counts: np.ndarray,
        tracks: Sequence[Track],
        stats: dict,
        report: RiskReport | None = None,
        route: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        img = self._base.copy()
        cp = self.cell_px
        rows, cols = np.nonzero(counts)
        risk_grid = report.score_grid if report is not None else None
        for r, c in zip(rows, cols):
            n = int(counts[r, c])
            fill = (min(255, 50 + n * 30), min(255, 50 + n * 20), 100)
            if risk_grid is not None and risk_grid.shape == counts.shape and report is not None:
                s = float(risk_grid[r, c])
                if s >= 0.45:
                    fill = LEVEL_BGR[RiskLevel.CRITICAL if s >= 0.7 else RiskLevel.WARNING]
            cv2.rectangle(img, (c * cp, r * cp), ((c + 1) * cp, (r + 1) * cp), fill, -1)
            org = (c * cp + cp // 2 - 10, r * cp + cp // 2 + 10)
            cv2.putText(img, str(n), org, FONT, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(n), org, FONT, 1.0, WHITE, 2, cv2.LINE_AA)

        for tr in tracks:
            color = track_color(tr.track_id)
            hist = list(tr.history)
            for j, (_, tx, ty) in enumerate(hist):
                a = (j + 1) / len(hist)
                cv2.circle(img, (int(tx), int(ty)), 2, tuple(int(v * a) for v in color), -1)
            x, y = (int(v) for v in tr.position)
            cv2.circle(img, (x, y), 15, color, 1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 10, color, 2, cv2.LINE_AA)
            cv2.circle(img, (x, y), 5, WHITE, -1, cv2.LINE_AA)
            cv2.putText(img, f"ID: {tr.track_id}", (x + 15, y - 15), FONT, 0.6, color, 2, cv2.LINE_AA)

        if route:
            pts = np.array([[c * cp + cp // 2, r * cp + cp // 2] for r, c in route], np.int32)
            cv2.polylines(img, [pts], False, ACCENT, 3, cv2.LINE_AA)

        self._panel(img, stats, report)
        return img

    def _panel(self, img: np.ndarray, stats: dict, report: RiskReport | None) -> None:
        lines = [
            f"Current People: {stats.get('current_people', 0)}",
            f"Unique People: {stats.get('unique_people', 0)}",
            f"Active Grid Cells: {stats.get('active_cells', 0)}",
        ]
        h = 40 + 25 * len(lines) + (25 if report else 0)
        w = min(320, img.shape[1] - 20)
        if img.shape[0] < h + 20 or w <= 0:
            return
        roi = img[10:10 + h, 10:10 + w]
        roi[:] = (30, 30, 40)
        cv2.putText(roi, "STAMPIX CROWD STATISTICS", (10, 28), FONT, 0.6, ACCENT, 2, cv2.LINE_AA)
        for i, line in enumerate(lines):
            cv2.putText(roi, line, (10, 55 + 25 * i), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
        if report:
            cv2.putText(roi, f"Risk: {report.level.value} ({report.score:.2f})", (10, 55 + 25 * len(lines)),
                        FONT, 0.55, LEVEL_BGR[report.level], 2, cv2.LINE_AA)
        fps = stats.get("fps")
        if fps:
            cv2.putText(img, f"FPS: {fps:.1f}", (img.shape[1] - 150, img.shape[0] - 20), FONT, 0.9, ACCENT, 2)


def heatmap_overlay(frame: np.ndarray, density: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET-coloured density grid (values in [0, 1]) over the frame.

    Blue = low density, yellow = medium, red = high.
    """
    h, w = frame.shape[:2]
    d = np.clip(np.asarray(density, np.float32), 0, 1)
    up = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (0, 0), sigmaX=max(w, h) / 80)
    up = np.clip(up, 0, 1)
    color = cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mask = (up > 0.02)[..., None]
    blended = cv2.addWeighted(frame, 1 - alpha, color, alpha, 0)
    return np.where(mask, blended, frame)


def encode_jpeg(img: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
