import io

import cv2
import numpy as np
import pytest
from fakes import FakeDetector, box

from stampix.config import Settings
from stampix.server import create_app


@pytest.fixture
def client():
    s = Settings()
    app = create_app(s, detector=FakeDetector(still=[box(30, 30), box(100, 60)]))
    return app.test_client()


def _png(w=160, h=120):
    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), np.uint8))
    return io.BytesIO(buf.tobytes())


def test_pages(client):
    for path in ["/", "/crowdsense", "/hospitals"]:
        r = client.get(path)
        assert r.status_code == 200 and b"<html" in r.data.lower()
    assert client.get("/hospital_directory").status_code == 301


def test_config_js_has_no_secrets_by_default(client):
    body = client.get("/config.js").get_data(as_text=True)
    assert body == "window.STAMPIX_CONFIG = {\"firebase\": null};"


def test_config_js_from_env():
    s = Settings()
    s.apply_env({"STAMPIX_FIREBASE_APIKEY": "k", "STAMPIX_FIREBASE_PROJECTID": "p"})
    body = create_app(s).test_client().get("/config.js").get_data(as_text=True)
    assert '"apiKey": "k"' in body


def test_stats_and_feeds_without_stream(client):
    assert client.get("/stats").get_json()["unique_people"] == 0
    assert client.get("/grid_feed").status_code == 404
    assert client.get("/health").get_json()["status"] == "ok"


def test_detect_endpoint(client):
    r = client.post("/api/detect", data={"image": (_png(), "crowd.png")}, content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200
    assert j["count"] == 2 and j["image_width"] == 160
    assert 0 <= j["detections"][0]["cx"] <= 1
    assert j["risk"]["level"] in {"NORMAL", "WARNING", "CRITICAL"}


def test_detect_rejects_bad_upload(client):
    assert client.post("/api/detect").status_code == 400
    r = client.post("/api/detect", data={"image": (io.BytesIO(b"nope"), "x.png")}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_route_endpoint(client):
    grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    r = client.post("/api/route", json={"density": grid, "start": [1, 0], "exits": [[1, 2]]})
    j = r.get_json()
    assert r.status_code == 200 and j["exit"] == [1, 2] and [1, 1] not in j["path"]
    assert client.post("/api/route", json={"density": [[1]]}).status_code == 400
