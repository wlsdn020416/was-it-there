import numpy as np
import pytest
from PIL import Image

from wit.synthetic import CASES, SIZE, exclusion, pairs


def test_control_and_scratch_share_geometry_and_exact_mask():
    image = Image.new("RGB", (SIZE, SIZE), (101, 96, 74))
    boxes = [[130, 100, 100, 100]]
    rows = list(pairs(image, boxes, 43))
    assert tuple(r[0] for r in rows) == CASES
    for name, control, marked, mask, matrix in rows:
        expected = np.any(np.asarray(control) != np.asarray(marked), axis=2)
        assert expected.any()
        assert np.array_equal(expected, np.asarray(mask))
        blocked = Image.fromarray(exclusion(boxes)).transform(image.size, Image.Transform.AFFINE, matrix)
        assert not (expected & np.asarray(blocked)).any()
    repeat = next(pairs(image, boxes, 43))
    assert repeat[2].tobytes() == rows[0][2].tobytes()


def test_never_fallback_to_labelled_area():
    with pytest.raises(ValueError, match="No safe placement"):
        next(pairs(Image.new("RGB", (SIZE, SIZE)), [[0, 0, SIZE, SIZE]], 0))
