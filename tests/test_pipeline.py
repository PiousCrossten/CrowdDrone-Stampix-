import numpy as np
from fakes import FakeDetector, box

from stampix.config import Settings
from stampix.pipeline import CrowdAnalyzer, analyze_image
from stampix.render import GridRenderer, heatmap_overlay


def test_analyze_image_counts_and_risk():
    s = Settings()
    people = [box(20 + (i % 3) * 5, 20 + (i // 3) * 5) for i in range(9)]  # 9 people in one 40px cell
    res = analyze_image(np.zeros((200, 200, 3), np.uint8), FakeDetector(still=people), s)
    assert res.stats["current_people"] == 9
    assert res.stats["peak_cell_count"] == 9
    assert res.report.level.value == "CRITICAL"
    assert res.alert is not None


def test_streaming_unique_count_and_motion():
    s = Settings()
    s.tracking.min_hits = 3
    a = CrowdAnalyzer(400, 200, s)
    for t in range(6):
        dets = [box(10 + 20 * t, 50, tid=1), box(300 - 20 * t, 50, tid=2)]
        if t == 0:
            dets.append(box(100, 150, tid=99))  # one-frame flicker
        res = a.process(dets, float(t))
    assert res.stats["unique_people"] == 2
    assert res.stats["mean_speed_px_s"] > 10


def test_renderers_produce_images():
    s = Settings()
    a = CrowdAnalyzer(320, 240, s)
    res = a.process([box(50, 50, tid=1), box(55, 52, tid=2)], 0.0)
    tracks = a.registry.active_tracks()
    img = GridRenderer(320, 240, 40).render(res.counts, tracks, res.stats, res.report, [(0, 0), (1, 1)])
    assert img.shape == (240, 320, 3)
    heat = heatmap_overlay(np.zeros((240, 320, 3), np.uint8), res.counts / 2)
    assert heat.shape == (240, 320, 3) and heat.any()


def test_stream_processor_step_publishes_frames():
    from stampix.pipeline import StreamProcessor

    s = Settings()
    frames = [[box(40 + 5 * t, 40, tid=1), box(120, 80, tid=2)] for t in range(3)]
    sp = StreamProcessor(s, detector=FakeDetector(frames=frames), source="unused")
    sp.analyzer = CrowdAnalyzer(200, 160, s)
    renderer = GridRenderer(200, 160, s.grid.cell_px)
    for t in range(3):
        sp.step(np.zeros((160, 200, 3), np.uint8), float(t), renderer)
    for kind in ("original", "grid", "heatmap"):
        assert sp.frame(kind)[:2] == b"\xff\xd8"  # JPEG magic
    assert sp.stats()["current_people"] == 2
