import json

import numpy as np
import pytest
from PIL import Image

from wit import learn
from wit.groups import split
from wit.vectors import prepare, RES


def test_metrics_deferred_not_counted_as_negative():
    rows = [dict(label="scratch", x=[.6]), dict(label="control", x=[.7]),
            dict(label="scratch", x=None), dict(label="control", x=None)]
    results = learn.report(rows, {"a": dict(baseline=0, threshold=.6)})
    assert results["accepted"] == 2
    assert results["deferred_positive"] == 1
    assert results["scores"]["a"] == dict(tp=1, fp=1, fn=0, tn=0, precision=.5, recall=1, f1=2/3)


def test_logistic_round_trip_and_column_selection():
    x = np.array([[.01, .7], [.02, .5], [.8, .5], [.9, .7]])
    y = np.array([False, False, True, True])
    model = json.loads(json.dumps(learn.fit(x, y, [0])))
    scores = learn.predict(model, x)
    assert np.all((scores >= learn.threshold(y, scores)) == y)
    x[:, 1] = 1
    np.testing.assert_array_equal(learn.predict(model, x), scores)


def test_geometry_uses_after_to_before():
    image = np.zeros((416, 416, 3), np.uint8)
    image[160:200, 100:130] = 255
    a, b = prepare(Image.fromarray(image), Image.fromarray(np.roll(image, -24, axis=1)),
                   [1, 0, 24/416, 0, 1, 0, 0, 0])
    assert a.shape == (RES, RES, 3)
    np.testing.assert_array_equal(a, b)


def test_incomplete_group_rejected():
    with pytest.raises(ValueError):
        split([dict(source_id=5)])


def test_no_test_overlap(monkeypatch):
    monkeypatch.setattr(learn, "read", lambda stage: [{"source_id": 7}])
    with pytest.raises(ValueError, match="leakage"):
        learn.evaluate({"dev_sources": [7]})

def test_group_bootstrap_identical_heads():
    rows = [dict(source_id=0, label="scratch", x=[.6]),
            dict(source_id=1, label="control", x=None)]
    head = dict(baseline=0, threshold=.5)
    assert learn.interval(rows, {"a": head, "b": head}, "a", "b") == [0, 0]


def test_deferred_skips_encoder(monkeypatch, tmp_path):
    from wit import classify
    monkeypatch.setattr(classify, "align", lambda group: [None])
    model = dict(revision=classify.REVISION, resolution=RES)
    assert classify.classify(model, tmp_path, tmp_path) == {"decision": "deferred"}
