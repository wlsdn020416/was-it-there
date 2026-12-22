import numpy as np
from PIL import Image
import pytest

from wit import pair_model as model


def test_cutoff_hides_at_most_five_percent_even_with_ties():
    for n in (19, 20, 40, 80):
        for x in (np.arange(n), np.arange(n) // 3):
            assert np.sum(x < model.cutoff(x[::-1])) <= n // 20


def test_registered_crop_uses_after_to_before():
    image = np.random.default_rng(18).integers(0, 256, (416, 416), dtype=np.uint8)
    before = Image.fromarray(image)
    after = Image.fromarray(np.roll(image, -4, axis=1))
    a, b = model.crops(
        before, after, [0.4, 0.4, 0.5, 0.5], [[1, 0, 4 / 416], [0, 1, 0]]
    )
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        model.crops(before, after, [0, 0, 0.1, 0.1], [[1, 0, 0], [0, 1, 0]])


def test_equal_threshold_keeps_candidate(monkeypatch):
    monkeypatch.setattr(model, "features", lambda a, b: [0.25] * 17)
    weights = dict(revision=model.learn.REVISION, threshold=0.25, head={"baseline": 12})
    photo = Image.new("RGB", (600, 450))
    result = model.classify(
        weights, photo, photo, [0.3, 0.3, 0.5, 0.5], [[1, 0, 0], [0, 1, 0]]
    )
    assert result["changed"]
