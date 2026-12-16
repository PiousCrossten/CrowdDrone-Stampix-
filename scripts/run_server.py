"""Start the ground-station dashboard. Same as ``python -m stampix``.

    python scripts/run_server.py --source fn_vd.mp4 --weights yolov8n.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stampix.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
