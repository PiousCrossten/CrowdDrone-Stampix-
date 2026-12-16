"""Analyse one drone image: people count, density heatmap, grid view, risk report.

    python scripts/analyze_image.py crowd.jpg --out results/ --weights yolov8n.pt
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from stampix.config import Settings  # noqa: E402
from stampix.density import capacity_density  # noqa: E402
from stampix.detector import PersonDetector  # noqa: E402
from stampix.pipeline import analyze_image  # noqa: E402
from stampix.render import GridRenderer, draw_detections, heatmap_overlay  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--out", default="results")
    p.add_argument("--config")
    p.add_argument("--weights")
    p.add_argument("--tiles", type=int, help="tiled inference grid (1 = off)")
    a = p.parse_args()

    s = Settings.load(a.config)
    if a.weights:
        s.detector.weights = a.weights
    if a.tiles is not None:
        s.detector.image_tiles = a.tiles
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    h, w = img.shape[:2]
    result = analyze_image(img, PersonDetector(s.detector), s)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    cv2.imwrite(str(out / f"{stem}_detections.jpg"), draw_detections(img, result.detections))
    density = capacity_density(result.counts, s.risk.capacity_per_cell)
    cv2.imwrite(str(out / f"{stem}_heatmap.jpg"), heatmap_overlay(img, density))
    grid = GridRenderer(w, h, s.grid.cell_px).render(result.counts, [], result.stats, result.report)
    cv2.imwrite(str(out / f"{stem}_grid.jpg"), grid)
    (out / f"{stem}_report.json").write_text(json.dumps(result.stats, indent=2))

    r = result.report
    print(f"people: {len(result.detections)}  risk: {r.level.value} ({r.score:.2f})  "
          f"peak cell: {result.stats['peak_cell_count']}  -> {out}/")


if __name__ == "__main__":
    main()
