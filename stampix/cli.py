"""Command-line entry point: ``python -m stampix`` / ``stampix``."""

from __future__ import annotations

import argparse
import logging

from .config import Settings


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="stampix", description="STAMPIX ground-station server")
    p.add_argument("--config", help="YAML config (default: configs/config.yaml)")
    p.add_argument("--source", help="video file, RTSP/HTTP URL or webcam index")
    p.add_argument("--weights", help="YOLO weights, e.g. yolov8n.pt for CPU")
    p.add_argument("--device", help="cuda:0, cpu, mps ...")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--no-stream", action="store_true", help="serve UI + image API only, no video thread")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = Settings.load(args.config)
    if args.source:
        s.source.uri = args.source
    if args.weights:
        s.detector.weights = args.weights
    if args.device:
        s.detector.device = args.device
    if args.host:
        s.server.host = args.host
    if args.port:
        s.server.port = args.port

    from .server import create_app

    processor = None
    if not args.no_stream:
        from .pipeline import StreamProcessor

        processor = StreamProcessor(s)
        processor.start()
    app = create_app(s, processor=processor)
    logging.getLogger("stampix").info("dashboard: http://localhost:%d", s.server.port)
    app.run(host=s.server.host, port=s.server.port, threaded=True, use_reloader=False)


if __name__ == "__main__":  # pragma: no cover
    main()
