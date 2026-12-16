import numpy as np

from stampix.config import DetectorConfig
from stampix.detector import Detection, PersonDetector, nms, tile_windows


def test_nms_keeps_best():
    a = Detection(0, 0, 10, 10, 0.9)
    b = Detection(1, 1, 11, 11, 0.5)
    c = Detection(50, 50, 60, 60, 0.4)
    assert nms([b, a, c]) == [a, c]


def test_tiles_cover_image():
    wins = tile_windows(1000, 600, 2, 0.2)
    assert len(wins) == 4
    assert min(w[0] for w in wins) == 0 and max(w[2] for w in wins) == 1000
    assert min(w[1] for w in wins) == 0 and max(w[3] for w in wins) == 600
    assert tile_windows(100, 100, 1, 0.2) == [(0, 0, 100, 100)]


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf, ids=None):
        self.xyxy, self.conf = _T(xyxy), _T(conf)
        self.id = _T(ids) if ids is not None else None

    def __len__(self):
        return len(self.xyxy.a)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class _Model:
    """Mimics ultralytics.YOLO: one person in the top-left of whatever it is given."""

    def __init__(self):
        self.calls = 0

    def predict(self, img, **kw):
        self.calls += 1
        return [_Result(_Boxes([[2, 2, 12, 22]], [0.8]))]

    def track(self, img, **kw):
        return [_Result(_Boxes([[2, 2, 12, 22]], [0.8], [42]))]


def test_detect_with_tiles_offsets_and_merges():
    model = _Model()
    det = PersonDetector(DetectorConfig(image_tiles=2), model=model)
    out = det.detect(np.zeros((200, 300, 3), np.uint8))
    assert model.calls == 5  # full frame + 4 tiles
    # the full-frame and top-left-tile boxes coincide and are merged by NMS
    assert len(out) == 4
    assert any(d.x1 > 100 for d in out)


def test_track_parses_ids():
    det = PersonDetector(model=_Model())
    (d,) = det.track(np.zeros((50, 50, 3), np.uint8))
    assert d.track_id == 42 and d.center == (7, 12)
    assert d.to_dict(50, 50)["cx"] == round(7 / 50, 5)
