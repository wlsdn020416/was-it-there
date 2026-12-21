import numpy as np
from PIL import Image

from wit.localize import boxes, regions, residual, render
from wit.location_report import summary, iou

H = [1, 0, 0, 0, 1, 0, 0, 0]


def test_gain_and_thin_mark():
    a = Image.new("RGB", (80, 80), (100,)*3)
    b = np.full((80, 80, 3), 140, np.uint8)
    b[25:28, 10:60] = 201
    b[50, 50] = 255
    mask = regions(residual(a, Image.fromarray(b), H))
    assert boxes(mask) == [[10, 25, 60, 28]]
    assert mask.sum() == 150


def test_empty_overlap_border_not_a_change():
    a = Image.new("RGB", (80, 80), (100,)*3)
    assert not residual(a, a, [1, 0, .25, 0, 1, 0]).any()


def test_controls_and_deferred(tmp_path):
    a = Image.new("RGB", (80, 80), (100,)*3)
    b = a.copy()
    b.paste((200,)*3, (30, 30, 60, 35))
    control = render(tmp_path/"control", a, b, H, {"decision": "control"})
    assert control["pixels"] == 0
    deferred = render(tmp_path/"skip", a, b, None, {"decision": "deferred"})
    assert deferred["pixels"] is None
    assert not (tmp_path/"skip"/"mask.png").exists()


def test_iou_and_denominators():
    a = np.array([True, True, False])
    b = np.array([False, True, True])
    assert iou(a, b) == 1/3
    assert iou(a, b & False) == 0
    assert iou(a & False, b & False) is None
    result = summary([dict(decision="deferred"), dict(label="scratch", decision="control",
                      pixels=0, iou=0), dict(label="control", decision="change", pixels=16)])
    assert result["deferred"] == result["empty"] == result["false_marks"] == 1
    assert result["mean_iou"] == 0
