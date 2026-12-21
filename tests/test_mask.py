import numpy as np
import pytest

from wit.mask import decode_mask


@pytest.mark.parametrize("transpose", [False, True])
def test_odd_padding_and_box(transpose):
    # 640 x 319 content leaves 160 pixels above and 161 below.
    proto = np.zeros((32, 160, 160), dtype=np.float32)
    proto[0, 40:] = 1
    proto[0, :40] = -3
    coeff = np.zeros(32, dtype=np.float32)
    coeff[0] = 1
    box = (100.5, 0, 300.5, 400)
    size = (640, 319)
    expected = np.zeros((319, 640), dtype=bool)
    expected[1:240, 100:300] = True

    if transpose:
        proto = proto.transpose(0, 2, 1)
        box = (box[1], box[0], box[3], box[2])
        size = size[::-1]
        expected = expected.T

    mask = decode_mask(proto, coeff, box, size)

    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, expected)


def test_combines_coefficients_and_interpolates_before_thresholding():
    proto = np.zeros((32, 160, 160), dtype=np.float32)
    proto[0, :, :80] = 1
    proto[31] = 2
    proto[31, :, 80:] = 4
    coeff = [2] + [0] * 30 + [-1]

    mask = decode_mask(proto, coeff, (0, 0, 640, 640), (640, 640))

    assert not mask.any()

    coeff[0] = 3
    mask = decode_mask(proto, coeff, (0, 0, 640, 640), (640, 640))

    expected = np.zeros((640, 640), dtype=bool)
    expected[:, :319] = True
    np.testing.assert_array_equal(mask, expected)


def test_maps_a_rounded_non_square_content_size_to_original_pixels():
    proto = np.ones((32, 160, 160), dtype=np.float32)
    coeff = np.ones(32, dtype=np.float32)

    # A 7 x 4 image rounds to 640 x 366, placing the first row at y=182.75.
    mask = decode_mask(proto, coeff, (-10, 182.73, 200, 300), (7, 4))

    expected = np.zeros((4, 7), dtype=bool)
    expected[:2, :2] = True
    np.testing.assert_array_equal(mask, expected)
