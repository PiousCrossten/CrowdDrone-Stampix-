"""Model-free stand-ins for the YOLO detector."""

from stampix.detector import Detection


def box(cx, cy, conf=0.9, tid=None, half=8):
    return Detection(cx - half, cy - half, cx + half, cy + half, conf, tid)


class FakeDetector:
    """Returns pre-scripted detections; ``track`` walks through ``frames``."""

    def __init__(self, still=None, frames=None):
        self.still = still or []
        self.frames = frames or []
        self.i = 0

    def detect(self, image):
        return list(self.still)

    def track(self, frame):
        out = self.frames[min(self.i, len(self.frames) - 1)] if self.frames else []
        self.i += 1
        return list(out)
