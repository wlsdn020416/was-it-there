import numpy as np

from wit.ssim import change_map


def test_identical_images_have_zero_change():
    image = np.random.default_rng(0).integers(
        0, 256, size=(32, 48, 3), dtype=np.uint8
    )

    changes = change_map(image, image.copy())

    assert changes.shape == (32, 48)
    assert changes.dtype == np.float32
    np.testing.assert_array_equal(changes, 0.0)


def test_change_is_local_and_uses_luminance():
    before = np.zeros((48, 64, 3), dtype=np.uint8)
    after = before.copy()
    after[16:32, 24:40, 0] = 255

    changes = change_map(before, after)

    # In a constant window, SSIM reduces to its luminance term.
    red_luminance = 0.2125
    stabilizer = 0.01**2
    expected = 1.0 - stabilizer / (red_luminance**2 + stabilizer)
    assert np.isfinite(changes).all()
    np.testing.assert_allclose(changes[24, 32], expected, atol=1e-7)
    assert changes[0, 0] == 0.0
