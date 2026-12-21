import numpy as np

from wit.projection import project_mask


IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0]


def test_translation_maps_after_coordinates_to_source():
    mask = np.zeros((8, 8), dtype=bool)
    mask[3, 4] = True
    box = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
    transform = [1, 0, 0.125, 0, 1, -0.125, 0, 0]

    expected = np.zeros((4, 4), dtype=bool)
    expected[2, 1] = True
    projected = project_mask(mask, transform, box, side=4)

    assert projected.dtype == np.bool_
    np.testing.assert_array_equal(projected, expected)


def test_mask_outside_comparison_region_does_not_appear():
    mask = np.ones((8, 8), dtype=bool)
    mask[2:6, 2:6] = False
    box = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]

    projected = project_mask(mask, IDENTITY, box)

    assert projected.shape == (518, 518)
    assert not projected.any()


def test_non_square_preview_uses_separate_width_and_height():
    mask = np.zeros((4, 8), dtype=bool)
    mask[1:3, 3:5] = True
    box = [[0.25, 0], [0.75, 0], [0.75, 1], [0.25, 1]]
    expected = np.zeros((8, 8), dtype=bool)
    expected[2:6, 2:6] = True

    np.testing.assert_array_equal(project_mask(mask, IDENTITY, box, side=8), expected)


def test_perspective_samples_at_output_pixel_centres():
    height, width = 9, 13
    rows, columns = np.indices((height, width))
    mask = (rows + columns) % 2 == 0
    box = [[0.2, 0.25], [0.8, 0.25], [0.8, 0.75], [0.2, 0.75]]
    transform = [1, 0, 0.05, 0, 1, 0.04, 0.4, 0.3]
    side = 6
    centres = (np.arange(side) + 0.5) / side
    x, y = np.meshgrid(0.2 + 0.6 * centres, 0.25 + 0.5 * centres)
    denominator = 1 + 0.4 * x + 0.3 * y
    source_x = np.floor(width * (x + 0.05) / denominator).astype(int)
    source_y = np.floor(height * (y + 0.04) / denominator).astype(int)

    np.testing.assert_array_equal(
        project_mask(mask, transform, box, side=side), mask[source_y, source_x]
    )
