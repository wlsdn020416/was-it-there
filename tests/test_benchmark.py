import numpy as np
from PIL import Image

from wit.benchmark import counts, variants


def test_duplicate_and_threshold():
    truth = np.array([0, 0, 10, 10])
    half = np.array([0, 0, 5, 10])
    assert counts([truth], [half, half]).tolist() == [1, 1, 0]
    assert counts([truth], [half - 1]).tolist() == [0, 1, 1]
    assert counts([], [truth]).tolist() == [0, 1, 0]


def test_after_to_before_translation():
    image = Image.new("RGB", (416, 416))
    image.putpixel((100, 100), (255, 0, 0))
    cases = {key: (pic, matrix) for key, pic, matrix in variants(image)}
    assert len(cases) == 8
    moved, matrix = cases["rot0_zoom1_dx24"]
    assert moved.getpixel((76, 100)) == (255, 0, 0)
    assert matrix[2] == 24
