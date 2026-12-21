import hashlib
import json

import numpy as np
from PIL import Image
import pytest

from wit.compare import demo, run, top_score
from wit.inputs import inputs


def pair(tmp_path):
    data = demo()[0]
    before, after = tmp_path/"before.png", tmp_path/"after.png"
    Image.fromarray(data).save(before)
    Image.fromarray(np.roll(data, 37, axis=1)).save(after)
    shift = 37 / data.shape[1]
    box = [[.2,.2],[.8,.2],[.8,.8],[.2,.8]]
    r = dict(version="0.3", state="ready", example="real", after=box,
             before=[[x-shift, y] for x,y in box],
             transform=[1,0,-shift,0,1,0,0,0],
             photos=[dict(dimensions=[518,518], sha256=hashlib.sha256(f.read_bytes()).hexdigest())
                     for f in (before, after)])
    path = tmp_path/"record.json"
    path.write_text(json.dumps(r))
    return path, before, after


def test_translation_and_swapped_photos(tmp_path):
    record, a, b = pair(tmp_path)
    first, last, info = inputs(record, a, b)
    assert info["source"] == "photo"
    np.testing.assert_allclose(first, last, atol=1)
    with pytest.raises(ValueError, match="해시"):
        inputs(record, b, a)


@pytest.mark.parametrize("key,value", [
    ("state", "outside"), ("example", "new"), ("transform", [1,0,0,0,1,0,0,0]),
    ("transform", [1,0,0,0,1,0,-2,0]), ("transform", [float("nan")]*8),
    ("after", [[0,0],[1,1],[1,0],[0,1]]),
])
def test_bad_records(tmp_path, key, value):
    record, a, b = pair(tmp_path)
    data = json.loads(record.read_text())
    data[key] = value
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        inputs(record, a, b)


def test_report_and_shared_features(tmp_path):
    calls = []
    def features(a, b):
        calls.append(1)
        return np.ones((2, 2, 2, 3), dtype=np.float32)
    report = run(*demo(), tmp_path, extractor=features)
    assert len(calls) == 1
    assert report.read_text(encoding="utf-8").count("data:image/png") == 5
    scores = json.loads((report.parent/"metrics.json").read_text())["scores"]
    assert scores["ssim"] > 0
    assert scores["dinov2"] < 1e-6
    with np.load(report.parent/"maps.npz") as maps:
        assert set(maps.files) == set(scores)
    assert top_score(np.arange(21)) == 19.5
