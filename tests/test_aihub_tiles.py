import numpy as np
from PIL import Image

from wit.aihub_tiles import detect, merge, starts, vtiles


def test_vehicle_grid():
    assert starts(12, 84, 100) == ([12, 44], 40)
    mask = np.zeros((100, 100), bool)
    assert list(vtiles(mask)) == []
    mask[30:70, 12:84] = True
    assert list(vtiles(mask)) == [(12, 30, 52, 70), (44, 30, 84, 70)]
    mask[30:70, 44:] = False
    mask[30, 83] = True
    assert list(vtiles(mask)) == [(12, 30, 52, 70)]


def test_vehicle_mask_overlap_and_projection():
    image = Image.new("RGB", (100, 100))
    vehicle = np.zeros((100, 100), bool)
    vehicle[30:70, 30:50] = True
    vehicle[30, 69] = True

    def run(crop):
        assert crop.size == (40, 40)
        mask = np.ones((40, 40), bool)
        mask[0] = False
        yield 0, .8, mask
        mask[:, 0] = False
        yield 1, .9, mask

    assert detect(run, image, vehicle) == [
        dict(category=0, score=.8, box=[.3, .31, .7, .7])
    ]


def test_merge_threshold_and_classes():
    low = dict(category=0, score=.4, box=[0, 0, 1, .5])
    high = dict(category=0, score=.8, box=[0, 0, 1, 1])
    other = dict(low, category=1)
    assert merge([low, other, high]) == [high, other]
