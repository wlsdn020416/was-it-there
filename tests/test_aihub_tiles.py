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


def test_fixed_grid_is_shared_even_for_sparse_vehicle():
    vehicle = np.zeros((100, 100), bool)
    vehicle[20:24, :4] = True
    calls = []

    def run(view):
        calls.append(view.size)
        mask = np.zeros((40, 40), bool)
        mask[:4, :4] = True
        yield 0, .7, mask

    fixed, filtered = detect(run, Image.new("RGB", (100, 100)), vehicle, fixed_pair=True)
    assert len(calls) == len(fixed) == 6
    assert filtered == [fixed[0]]
    assert not list(vtiles(vehicle))


def test_cells_keep_overlapping_views_before_merge():
    from wit.aihub_cells import metrics, chance

    image = Image.new("RGB", (100, 100))
    cells = []
    positions = iter([30, 0, None, None, None, None])

    def run(view):
        x = next(positions)
        if x is not None:
            mask = np.zeros((40, 40), bool)
            mask[2:6, x:x+4] = True
            yield 1, .5, mask

    _, filtered = detect(run, image, np.ones((100, 100), bool), fixed_pair=True,
                         cell_scores=cells)
    assert len(filtered) == 1
    rows = [dict(condition=c, cells=cells, truth=[.30, .22, .34, .26]) for c in "ABC"]
    results = metrics(rows, .5)
    assert results["A"]["total"] == 2
    assert results["B"]["hits"] == results["C"]["hits"] == 1
    assert results["B"]["random"] == 1 - 6 / 15
    assert chance(0, 6) == 0
    assert chance(2, 6) == 1
    assert np.isclose(chance(1, 1.5), .25)
