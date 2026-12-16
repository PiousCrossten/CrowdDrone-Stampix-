"""YOLOv8 person detection and tracking (Ultralytics).

``ultralytics`` is imported lazily so that the rest of the package, and the test
suite, run without it. Any object with ``detect(image)`` / ``track(frame)``
methods returning :class:`Detection` lists can stand in for
:class:`PersonDetector` (see ``tests/fakes.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .config import DetectorConfig

PERSON_CLASS = 0


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_dict(self, width: int | None = None, height: int | None = None) -> dict:
        cx, cy = self.center
        out = {
            "x1": round(self.x1, 1), "y1": round(self.y1, 1), "x2": round(self.x2, 1), "y2": round(self.y2, 1),
            "conf": round(self.conf, 4),
        }
        if self.track_id is not None:
            out["track_id"] = self.track_id
        if width and height:  # normalized centre, as the CrowdSense map expects
            out["cx"], out["cy"] = round(cx / width, 5), round(cy / height, 5)
        return out


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]: ...
    def track(self, frame: np.ndarray) -> list[Detection]: ...


def iou(a: Detection, b: Detection) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def nms(dets: list[Detection], iou_thr: float = 0.5) -> list[Detection]:
    """Greedy non-maximum suppression, highest confidence first."""
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.conf):
        if all(iou(d, k) < iou_thr for k in keep):
            keep.append(d)
    return keep


def tile_windows(width: int, height: int, tiles: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """``tiles x tiles`` overlapping crop windows ``(x1, y1, x2, y2)`` covering the image."""
    if tiles <= 1:
        return [(0, 0, width, height)]
    tw = int(np.ceil(width / (tiles - (tiles - 1) * overlap)))
    th = int(np.ceil(height / (tiles - (tiles - 1) * overlap)))
    xs = np.linspace(0, max(width - tw, 0), tiles).astype(int)
    ys = np.linspace(0, max(height - th, 0), tiles).astype(int)
    return [(int(x), int(y), int(min(x + tw, width)), int(min(y + th, height))) for y in ys for x in xs]


class PersonDetector:
    def __init__(self, cfg: DetectorConfig | None = None, model: Any = None):
        self.cfg = cfg or DetectorConfig()
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from ultralytics import YOLO  # heavy import, deferred

            self._model = YOLO(self.cfg.weights)
        return self._model

    def _kwargs(self) -> dict:
        kw: dict[str, Any] = dict(classes=[PERSON_CLASS], conf=self.cfg.conf, iou=self.cfg.iou, verbose=False)
        if self.cfg.device:
            kw["device"] = self.cfg.device
        if self.cfg.imgsz:
            kw["imgsz"] = self.cfg.imgsz
        return kw

    @staticmethod
    def _parse(result, dx: float = 0, dy: float = 0) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else None
        return [
            Detection(float(b[0] + dx), float(b[1] + dy), float(b[2] + dx), float(b[3] + dy), float(c),
                      int(ids[i]) if ids is not None else None)
            for i, (b, c) in enumerate(zip(xyxy, conf))
        ]

    def detect(self, image: np.ndarray, tiles: int | None = None) -> list[Detection]:
        """Single-image detection, optionally tiled for small/distant people."""
        tiles = self.cfg.image_tiles if tiles is None else tiles
        h, w = image.shape[:2]
        dets: list[Detection] = []
        # Always run on the full frame too, so people cut by tile borders are kept.
        windows = [(0, 0, w, h)] + (tile_windows(w, h, tiles, self.cfg.tile_overlap) if tiles > 1 else [])
        for x1, y1, x2, y2 in windows:
            result = self.model.predict(image[y1:y2, x1:x2], **self._kwargs())[0]
            dets.extend(self._parse(result, x1, y1))
        return nms(dets, self.cfg.iou) if len(windows) > 1 else dets

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Detection + multi-object tracking with persistent IDs (ByteTrack by default)."""
        result = self.model.track(frame, persist=True, tracker=self.cfg.tracker, **self._kwargs())[0]
        return self._parse(result)
