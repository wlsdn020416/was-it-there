import numpy as np

from wit.kairess import bounds, components


def test_components_keep_diagonal_neighbors_and_sort_by_mean():
    p = np.array([[0.8, 0, 0.5, 0.9], [0, 0.6, 0, 0]])
    first, second = components(p)
    assert first[0] == 0.9
    assert second[0] == 0.7
    assert np.array_equal(bounds(first[1]), [0.75, 0, 1, 0.5])
    assert np.array_equal(bounds(second[1]), [0, 0, 0.5, 1])
    assert second[1].sum() == 2


def test_background_and_ties_create_no_candidates():
    assert list(components(np.full((4, 4), 0.5))) == []


def test_tiles_map_to_full_image_and_merge_duplicates():
    from PIL import Image
    from wit.kairess import detect

    calls = iter([None, (30, 30), (0, 30), None, (30, 5), (0, 5), None])

    def run(image):
        location = next(calls)
        if location is None:
            return []
        x, y = location
        mask = np.zeros(image.size[::-1], bool)
        mask[y : y + 5, x : x + 5] = True
        return [(1, 0.8, mask)]

    result = detect(run, Image.new("RGB", (100, 100)))
    assert not result["full"]
    (hit,) = result["tiles"]
    assert np.allclose(hit["box"], [0.30, 0.50, 0.35, 0.55])
