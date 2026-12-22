from io import BytesIO

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from server import main
from server.analysis import Engine, align, candidate, decode, damage, existing_match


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
        health = client.get("/api/v1/health").json()
        assert health["models_loaded"] and health["gpu_memory_mb"] is None
        url = "/api/v1/compare"

        def post():
            return client.post(url, data={"side": "front"}, files=files,
                               headers={"Origin": "https://example.github.io"})

        response = post()
        assert response.headers["access-control-allow-origin"] == "*"
        result = response.json()
        assert result["status"] == "ok" and result["images"]["after"]["width"] == 80
        assert result["candidates"] == []
        assert result["existing_candidates"][0]["matched_before"]["label"] == "scratch"
        assert result["before_candidate_count"] == 1
        assert "damage_before" in result["timing_ms"]
        monkeypatch.setattr(engine, "mask", lambda image: None)
        held = post().json()
        assert held["status"] == "held" and held["candidates"][0]["before"] is None
        assert held["existing_candidates"] == [] and held["before_candidate_count"] == 0
        assert held["dropped_outside_vehicle"] == 0
        files["after"] = ("bad.jpg", b"bad")
        assert post().json()["hold_reasons"][0]["code"] == "image_unreadable"
        files["after"] = ("large.jpg", data + bytes(main.MAX_FILE))
        assert post().status_code == 400


def test_registration_check(monkeypatch):
    from unittest.mock import Mock

    engine = Engine.__new__(Engine)
    engine.runner = None
    monkeypatch.setattr(main, "Engine", lambda: engine)
    detector = Mock(side_effect=AssertionError("registration must skip damage detection"))
    monkeypatch.setattr(damage, "segment", detector)
    segmenter = Mock()
    monkeypatch.setattr(engine, "mask", segmenter)
    data = photo()
    with TestClient(main.app) as client:
        def post(side, content=data):
            return client.post("/api/v1/check", data={"side": side},
                               files={"photo": ("test.jpg", content)})

        # EXIF rotation makes this an 80 x 100 image. A 51 x 30 box is exactly 1.7.
        mask = np.zeros((100, 80), bool)
        mask[23:53, 9:60] = True
        segmenter.return_value = mask
        response = post("left")
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "ok" and result["hold_reasons"] == []
        assert result["image"] == {"width": 80, "height": 100}
        assert result["vehicle"]["ratio"] == 1.7
        assert result["request_id"] and result["side"] == "left"
        assert set(result["timing_ms"]) == {"vehicle", "total"}
        assert "candidates" not in result
        segmenter.assert_called_once()
        assert post("rear").json()["hold_reasons"][0]["code"] == "orientation_mismatch"
        mask[:, 59] = False
        assert post("right").json()["hold_reasons"][0]["code"] == "orientation_mismatch"
        assert post("front").json()["status"] == "ok"
        mask[:] = False
        mask[:20, :40] = True
        assert post("left").json()["status"] == "ok"
        mask[0, 0] = False
        assert post("front").json()["hold_reasons"][0]["code"] == "vehicle_too_small"
        segmenter.return_value = None
        missing = post("rear").json()
        assert missing["status"] == "held"
        assert missing["hold_reasons"][0]["code"] == "vehicle_missing"
        assert missing["vehicle"] == dict(found=False, area=0, ratio=None, bbox=None)
        assert post("unknown").status_code == 400
        assert post("left", b"bad").json()["hold_reasons"][0]["code"] == "image_unreadable"
        segmenter.side_effect = RuntimeError("out of memory")
        busy = post("left")
        assert busy.status_code == 503
        assert busy.json()["hold_reasons"][0]["code"] == "server_busy"
        detector.assert_not_called()


def test_after_vehicle_overlap_includes_half(monkeypatch):
    engine = Engine.__new__(Engine)
    engine.runner = None
    vehicle = np.zeros((100, 80), bool)
    vehicle[:, :40] = True
    masks = iter([None, vehicle])
    monkeypatch.setattr(engine, "mask", lambda image: next(masks))
    half = np.ones_like(vehicle)
    below = half.copy()
    below[0, 0] = False
    monkeypatch.setattr(damage, "segment", lambda image, runner: [
        (0, 0.8, below), (1, 0.7, half), (2, 0.6, vehicle)])
    result = engine.compare("left", photo(), photo())
    assert result["status"] == "held"
    assert result["dropped_outside_vehicle"] == 1
    assert [(c["id"], c["label"]) for c in result["candidates"]] == [
        ("c1", "scratch"), ("c2", "crack")]


def test_existing_match_threshold_and_center():
    mapped = [0.1, 0.1, 0.4, 0.4]
    # The center is outside both boxes. Only the first reaches 0.2 IoU.
    edge = dict(bbox=[0.3, 0.1, 0.6, 0.4])
    assert existing_match(mapped, [edge])["iou"] == 0.2
    assert existing_match(mapped, [dict(bbox=[0.301, 0.1, 0.601, 0.4])]) is None
    tiny = dict(bbox=[0.24, 0.24, 0.26, 0.26])
    assert existing_match(mapped, [tiny])["iou"] < 0.2
    assert existing_match(mapped, [tiny, edge])["bbox"] == edge["bbox"]


def test_existing_candidates_use_projected_location(monkeypatch):
    engine = Engine.__new__(Engine)
    engine.runner = None

    def rectangle(x, width=6):
        mask = np.zeros((100, 80), bool)
        mask[30:60, x:x + width] = True
        return mask

    masks = iter([rectangle(16, 60), rectangle(0, 60)])
    monkeypatch.setattr(engine, "mask", lambda image: next(masks))
    detections = iter([
        [(0, 0.7, rectangle(24)), (1, 0.9, rectangle(0))],
        [(1, 0.8, rectangle(8)), (1, 0.6, rectangle(40))],
    ])
    monkeypatch.setattr(damage, "segment", lambda image, runner: next(detections))
    result = engine.compare("left", photo(), photo())
    assert result["before_candidate_count"] == 1
    assert result["dropped_outside_vehicle"] == 0
    new, = result["candidates"]
    old, = result["existing_candidates"]
    assert new["id"] == "c1" and new["after"]["bbox"][0] == 0.5
    assert old["id"] == "e1" and old["label"] == "scratch"
    assert old["matched_before"] == dict(bbox=[0.3, 0.3, 0.375, 0.6],
                                         label="dent", label_ko="찌그러짐", score=0.7, iou=1)


def test_misaligned_pair_keeps_after_candidates(monkeypatch):
    engine = Engine.__new__(Engine)
    engine.runner = None
    full = np.ones((100, 80), bool)
    masks = iter([full, np.tri(100, 80, dtype=bool)])
    monkeypatch.setattr(engine, "mask", lambda image: next(masks))
    monkeypatch.setattr(damage, "segment", lambda image, runner: [(0, 0.7, full)])
    result = engine.compare("front", photo(), photo())
    assert result["hold_reasons"][0]["code"] == "silhouette_mismatch"
    assert result["before_candidate_count"] == 1
    assert result["existing_candidates"] == []
    assert result["candidates"][0]["before"] is None


def test_cuda_cap_and_peak(monkeypatch):
    from unittest.mock import Mock
    import torch
    from wit import segment

    cap = Mock()
    monkeypatch.delenv("CUDA_MEMORY_FRACTION", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", cap)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 2140 * 1024**2)
    monkeypatch.setattr(segment, "segmenter", lambda: (None, Mock()))
    monkeypatch.setattr(damage, "session", lambda: None)
    with TestClient(main.app) as client:
        cap.assert_called_once_with(0.1)
        assert client.get("/api/v1/health").json()["gpu_memory_mb"] == 2140
    monkeypatch.setenv("CUDA_MEMORY_FRACTION", "0.08")
    Engine()
    cap.assert_called_with(0.08)
