"""Headless video analysis: writes an annotated grid video and a per-frame CSV log.

    python scripts/analyze_video.py fn_vd.mp4 --out results/ --weights yolov8n.pt
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from stampix.config import Settings  # noqa: E402
from stampix.detector import PersonDetector  # noqa: E402
from stampix.pipeline import CrowdAnalyzer  # noqa: E402
from stampix.render import GridRenderer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", default="results")
    p.add_argument("--config")
    p.add_argument("--weights")
    p.add_argument("--max-frames", type=int, default=0)
    a = p.parse_args()

    s = Settings.load(a.config)
    if a.weights:
        s.detector.weights = a.weights
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.video).stem
    writer = cv2.VideoWriter(str(out / f"{stem}_grid.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    detector = PersonDetector(s.detector)
    analyzer = CrowdAnalyzer(w, h, s)
    renderer = GridRenderer(w, h, s.grid.cell_px)

    fields = ["frame", "time_s", "current_people", "unique_people", "active_cells",
              "peak_cell_count", "mean_speed_px_s", "risk_score", "risk_level"]
    with open(out / f"{stem}_stats.csv", "w", newline="") as fh:
        log = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        log.writeheader()
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or (a.max_frames and i >= a.max_frames):
                break
            t = i / fps
            res = analyzer.process(detector.track(frame), t)
            writer.write(renderer.render(res.counts, analyzer.registry.active_tracks(), res.stats, res.report))
            log.writerow({"frame": i, "time_s": round(t, 3), **res.stats})
            if res.alert:
                print(f"[{t:7.2f}s] ALERT {res.alert.level}: {res.alert.message}")
            i += 1
    writer.release()
    print(f"{i} frames, unique people: {analyzer.registry.unique_count} -> {out}/")


if __name__ == "__main__":
    main()
