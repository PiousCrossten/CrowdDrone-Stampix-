"""Flask ground-station server: dashboard, CrowdSense mapper, video feeds and JSON API."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, redirect, request, send_from_directory

from ..config import Settings
from ..detector import Detector, PersonDetector
from ..pipeline import StreamProcessor, analyze_image
from ..routing import plan_evacuation

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE / "templates"
FEEDS = {"original": "original", "grid": "grid", "heatmap": "heatmap"}


def create_app(
    settings: Settings | None = None,
    processor: StreamProcessor | None = None,
    detector: Detector | None = None,
) -> Flask:
    settings = settings or Settings.load()
    app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = settings.server.max_upload_mb * 1024 * 1024
    app.extensions["stampix"] = {"settings": settings, "processor": processor, "detector": detector}
    started = time.time()

    def get_detector() -> Detector:
        ext = app.extensions["stampix"]
        if ext["detector"] is None:
            ext["detector"] = processor.detector if processor else PersonDetector(settings.detector)
        return ext["detector"]

    # ---- pages ------------------------------------------------------------------------
    @app.get("/")
    def dashboard():
        return send_from_directory(TEMPLATES, "dashboard.html")

    @app.get("/crowdsense")
    def crowdsense():
        return send_from_directory(TEMPLATES, "crowdsense.html")

    @app.get("/hospitals")
    def hospitals():
        return send_from_directory(TEMPLATES, "hospitals.html")

    @app.get("/hospital_directory")
    def hospital_directory_legacy():
        return redirect("/hospitals", 301)

    @app.get("/config.js")
    def config_js():
        """Client config. Only public Firebase web settings are exposed, from env/config."""
        fb = settings.firebase
        cfg = {"firebase": {k: v for k, v in vars(fb).items() if v} if fb.enabled else None}
        body = f"window.STAMPIX_CONFIG = {json.dumps(cfg)};"
        return Response(body, mimetype="application/javascript", headers={"Cache-Control": "no-store"})

    # ---- video ------------------------------------------------------------------------
    def _frame(kind: str) -> Response:
        data = processor.frame(kind) if processor else None
        if data is None:
            return Response("No frame available", status=404, mimetype="text/plain")
        return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/original_feed")
    def original_feed():
        return _frame("original")

    @app.get("/grid_feed")
    def grid_feed():
        return _frame("grid")

    @app.get("/heatmap_feed")
    def heatmap_feed():
        return _frame("heatmap")

    @app.get("/stream/<kind>")
    def mjpeg(kind: str):
        """MJPEG stream for VLC / <img src> clients (the dashboard polls single frames)."""
        if kind not in FEEDS or processor is None:
            abort(404)

        def gen():
            last = None
            while True:
                data = processor.frame(FEEDS[kind])
                if data is not None and data is not last:
                    last = data
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                time.sleep(0.03)

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    # ---- JSON API ---------------------------------------------------------------------
    @app.get("/health")
    def health():
        return jsonify(
            status="ok",
            uptime_s=round(time.time() - started, 1),
            stream=bool(processor and processor.is_alive()),
            stream_error=processor.error if processor else None,
            source=processor.source if processor else None,
            firebase=settings.firebase.enabled,
        )

    @app.get("/stats")
    def stats():
        s = processor.stats() if processor else {}
        s.setdefault("unique_people", 0)
        return jsonify(s)

    @app.get("/api/alerts")
    def alerts():
        limit = min(int(request.args.get("limit", 20)), 200)
        return jsonify(processor.alerts(limit) if processor else [])

    @app.post("/api/detect")
    def detect():
        """Upload a drone image (field ``image``) -> people, density and risk."""
        file = request.files.get("image")
        if file is None:
            return jsonify(error="multipart field 'image' is required"), 400
        buf = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        if img is None:
            return jsonify(error="could not decode image"), 400
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        result = analyze_image(img, get_detector(), settings)
        return jsonify(
            image_width=w,
            image_height=h,
            count=len(result.detections),
            detections=[d.to_dict(w, h) for d in result.detections],
            grid={"rows": int(result.counts.shape[0]), "cols": int(result.counts.shape[1]),
                  "cell_px": settings.grid.cell_px, "counts": result.counts.tolist()},
            risk=result.report.to_dict(),
            stats=result.stats,
            inference_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    @app.post("/api/route")
    def route():
        """Dijkstra evacuation route over a density grid.

        Body: ``{"density": [[0..1]], "start": [row, col], "exits": [[row, col], ...],
        "mode": "fast" | "comfort"}``.
        """
        body = request.get_json(silent=True) or {}
        try:
            density = np.asarray(body["density"], dtype=np.float32)
            start = tuple(int(v) for v in body["start"])
            exits = [tuple(int(v) for v in e) for e in body["exits"]]
            mode = body.get("mode", "fast")
            if density.ndim != 2:
                raise ValueError("density must be a 2-D grid")
            r = plan_evacuation(density, start, exits, mode)  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify(error=str(exc)), 400
        if r is None:
            return jsonify(error="no reachable exit"), 422
        return jsonify(path=[list(c) for c in r.path], cost=round(r.cost, 3), exit=list(r.goal), mode=mode)

    return app
