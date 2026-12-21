import json

import numpy as np

from wit import classify
from wit.light import MODEL, extra, gain_match


def test_gain_estimation_ignores_saturation():
    a = np.full((112, 112, 3), 100, dtype=np.uint8)
    a[:40] = 220
    b = np.clip(a.astype(float) * 1.5, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(gain_match(a, b), b)
    assert extra(a, b)[0] == 0


def test_dark_fallback():
    a = np.zeros((112, 112, 3), dtype=np.uint8)
    np.testing.assert_array_equal(gain_match(a, a), a)
    assert np.isfinite(extra(a, a)).all()


def test_frozen_light_model(monkeypatch, tmp_path):
    from PIL import Image
    pic = tmp_path/"pic.png"
    Image.new("RGB", (416, 416), (90, 90, 90)).save(pic)
    monkeypatch.setattr(classify, "align", lambda _: [[1, 0, 0, 0, 1, 0, 0, 0]])
    monkeypatch.setattr(classify, "vector", lambda a, b: [0]*12)
    result = classify.classify(json.loads(MODEL.read_text()), pic, pic)
    assert result["decision"] == "control"
