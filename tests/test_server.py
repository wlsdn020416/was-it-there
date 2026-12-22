from io import BytesIO

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from server import main
from server.analysis import Engine, align, candidate, decode, damage


def photo():
    data = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (100, 80)).save(data, "JPEG", exif=exif)
    return data.getvalue()


def test_normalized_projection_and_outside():
    before = np.zeros((100, 200), bool)
    before[20:80, 30:150] = True
    after = np.zeros((200, 400), bool)
    after[50:130, 120:280] = True
    _, result, holds = align(before, after)
    assert not holds and result["silhouette_iou"] == 1
    np.testing.assert_allclose(result["after_to_before"], [[1.5, 0, -0.3], [0, 1.5, -0.175]])
    item = candidate(1, 1, 0.6, after, result)
    assert item["before"]["inside"]
    np.testing.assert_allclose(item["before"]["bbox"], [0.15, 0.2, 0.75, 0.8])
    assert 3 <= len(item["after"]["polygon"]) <= 64
    assert not candidate(1, 1, 0.6, ~after, result)["before"]["inside"]


def test_missing_small_and_mismatch():
    full = np.ones((100, 100), bool)
    small = np.zeros_like(full)
    small[:9] = True
    for before, after, code in [(None, full, "vehicle_missing_before"),
                                (full, None, "vehicle_missing_after"),
                                (small, full, "vehicle_too_small"),
                                (full, np.tri(100, dtype=bool), "silhouette_mismatch")]:
        _, result, holds = align(before, after)
        assert holds[0]["code"] == code and not result["passed"]
        assert result["gate"] == 0.9
        assert candidate(1, 0, 0.7, full, result)["before"] is None


def test_api(monkeypatch):
    data = photo()
    assert decode(data)[0].size == (80, 100)
    engine = Engine.__new__(Engine)
    engine.device = "cpu"
    engine.runner = None
    mask = np.ones((100, 80), bool)
    monkeypatch.setattr(main, "Engine", lambda: engine)
    monkeypatch.setattr(engine, "mask", lambda image: mask)
    monkeypatch.setattr(damage, "segment", lambda image, runner: [(1, 0.5, mask)])
    files = {"before": ("b.jpg", data), "after": ("a.jpg", data)}
    with TestClient(main.app) as client:
        assert client.get("/api/v1/health").json()["models_loaded"]
        url = "/api/v1/compare"

        def post():
            return client.post(url, data={"side": "front"}, files=files,
                               headers={"Origin": "https://example.github.io"})

        response = post()
        assert response.headers["access-control-allow-origin"] == "*"
        result = response.json()
        assert result["status"] == "ok" and result["images"]["after"]["width"] == 80
        assert result["candidates"][0]["label"] == "scratch"
        monkeypatch.setattr(engine, "mask", lambda image: None)
        held = post().json()
        assert held["status"] == "held" and held["candidates"][0]["before"] is None
        files["after"] = ("bad.jpg", b"bad")
        assert post().json()["hold_reasons"][0]["code"] == "image_unreadable"
        files["after"] = ("large.jpg", data + bytes(main.MAX_FILE))
        assert post().status_code == 400
