from collections import Counter

import numpy as np
from PIL import Image

from wit.segment import cut_out, largest
from wit.views import SIZE
from wit.views_seg import GATE, gated, pairs, summarize

I = [1, 0, 0, 0, 1, 0, 0, 0]


def test_largest_vehicle_only():
    seg = np.zeros((10, 10), int)
    seg[:2] = 1      # small car
    seg[3:9] = 2     # big person
    seg[2:3, :5] = 3  # truck, smaller than car
    infos = [dict(id=1, label_id=2), dict(id=2, label_id=0), dict(id=3, label_id=7)]
    mask = largest(seg, infos, {2, 7})
    assert mask.sum() == 20 and mask[:2].all()
    assert largest(seg, infos, {5}) is None


def test_cut_out_grays_background():
    image = Image.new("RGB", (4, 4), (10, 20, 30))
    mask = np.zeros((4, 4), bool)
    mask[1, 1] = True
    out = np.asarray(cut_out(image, mask))
    assert tuple(out[1, 1]) == (10, 20, 30)
    assert tuple(out[0, 0]) == (128, 128, 128)


def test_pairs_cover_twelve_per_vehicle_minus_masked():
    assert Counter(p[0] for p in pairs()) == {"identity": 1, "background": 1, "view": 2, "both": 2}


def test_gate(tmp_path):
    a = Image.new("L", (SIZE, SIZE), 0)
    a.paste(255, (100, 100, 200, 200))
    a.save(tmp_path/"a.png")
    Image.new("L", (SIZE, SIZE), 0).save(tmp_path/"empty.png")
    assert gated(None, tmp_path/"a.png", tmp_path/"a.png") == (None, False)
    assert gated(I, tmp_path/"a.png", tmp_path/"a.png") == (1.0, True)
    overlap, ok = gated([1, 0, -20/SIZE, 0, 1, 0], tmp_path/"a.png", tmp_path/"a.png")
    assert overlap < GATE and not ok
    assert gated(I, tmp_path/"a.png", tmp_path/"empty.png") == (0.0, False)


def test_summary_counts():
    rows = [dict(system="raw", condition="view", decision="change"),
            dict(system="raw+gate", condition="view", decision="deferred")]
    quality = [dict(input="real", found=True, iou=.9), dict(input="swapped", found=False, iou=0.)]
    s = summarize(rows, quality)
    assert s["results"]["raw"]["view"] == dict(total=1, deferred=0, change=1, control=0)
    assert s["results"]["raw+gate"]["view"]["deferred"] == 1
    assert s["segmentation"]["missing"] == 1
    assert s["segmentation"]["by_input"] == {"real": .9, "swapped": 0.}
