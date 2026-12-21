import json

import numpy as np
import pytest

from wit.fusion import decide
from wit.damage import segment
from wit.inputs import inputs
from test_compare import pair
from test_damage import FakeSession
from PIL import Image


def mask(x, width=70):
    result = np.zeros((518, 518), bool)
    result[200:230, x:x+width] = True
    return result


def classify(old=None, new=None, change=None, visibility="clear", brightness=0, **kwargs):
    a = np.full((518, 518, 3), 113, np.uint8)
    signal = change.astype(np.float32) if change is not None else np.zeros((518, 518), np.float32)
    maps = {k: signal for k in ("ssim", "dinov2", "patchcore")}
    def instances(item):
        if item is None:
            return []
        return item if isinstance(item, list) else [(1, False, item)]
    return decide(instances(old), instances(new), a, a + brightness, maps, visibility, **kwargs)


def test_six_results():
    assert classify()["decision"] == "unchanged"
    assert classify(brightness=22)["decision"] == "lighting"
    assert classify(mask(50), mask(51))["decision"] == "existing"
    assert classify(None, mask(50), mask(50))["decision"] == "new"
    assert classify(mask(50), mask(50, 140), mask(120))["decision"] == "expanded"
    assert classify(mask(50), mask(230), mask(230))["decision"] == "uncertain"


@pytest.mark.parametrize("visibility", ["obscured", "misaligned", "unchecked"])
def test_low_visibility_blocks_new(visibility):
    assert classify(None, mask(50), mask(50), visibility)["decision"] == "uncertain"


def test_reflection_elsewhere_cannot_confirm_damage():
    assert classify(None, mask(50), mask(300))["decision"] == "uncertain"
    assert classify(mask(50), mask(50), mask(300))["decision"] == "existing"
    assert classify(mask(50), mask(50, 140), mask(50))["decision"] == "uncertain"
    assert classify(mask(50), mask(50, 140), mask(320))["decision"] == "uncertain"


def test_inconclusive_candidates():
    strong = (1, False, mask(50))
    assert classify([(1, True, mask(50))], [strong], mask(50))["decision"] == "uncertain"
    assert classify([(2, False, mask(50))], [strong])["decision"] == "uncertain"
    assert classify(None, [strong, strong], mask(50))["decision"] == "uncertain"
    assert classify(None, [strong], mask(50), limited=True)["decision"] == "uncertain"
    assert classify(mask(50), None)["decision"] == "uncertain"
    assert classify(None, mask(50), None)["decision"] == "uncertain"


def test_weak_score_crossing_is_not_a_new_mark():
    image = Image.new("RGB", (518, 518))
    [(label, _, weak)] = segment(image, FakeSession(score=.349), include_weak=True)
    [(other, _, strong)] = segment(image, FakeSession(score=.351), include_weak=True)
    assert classify([(label, True, weak)], [(other, False, strong)], strong)["decision"] == "uncertain"


def test_visibility_must_be_explicit(tmp_path):
    record, a, b = pair(tmp_path)
    doc = json.loads(record.read_text())
    for version, observation, expected in [
        ("0.4", "", "unchecked"), ("0.5", "", "clear"),
        ("0.5", "비교하기 어려워요", "obscured")
    ]:
        doc.update(version=version, observation=observation, visibility="clear")
        record.write_text(json.dumps(doc))
        data, _ = inputs(record, a, b, include_photos=True)
        assert data[2]["visibility"] == expected


def test_same_size_shift_is_not_expansion():
    result = classify(mask(50, 100), mask(85, 100), mask(150, 35))
    assert result["decision"] == "uncertain"
    assert result["growth"] > .25 and result["net_growth"] == 0
    assert classify(mask(50, 100), mask(50, 135), mask(150, 35))["decision"] == "expanded"


@pytest.mark.parametrize("offset", [0, 20])
def test_local_signal_cannot_be_averaged_away(offset):
    from wit.ssim import change_map
    first = np.full((518, 518, 3), 100, np.uint8)
    last = first + offset
    last[230:270, 230:270] = 230
    maps = {"ssim": change_map(first, last), "dinov2": np.ones((37, 37), np.float32),
            "patchcore": np.zeros((37, 37), np.float32)}
    result = decide([], [], first, last, maps, "clear")
    assert result["decision"] == "uncertain" and result["local_pixels"] == 1600
