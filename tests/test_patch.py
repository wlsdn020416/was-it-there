import numpy as np
import pytest

from wit import patch


def test_after_patches_search_the_entire_before_grid():
    before = np.array([[[2, 0], [0, 3], [2, 0]]], dtype=np.float32)
    after = np.array([[[0, 1], [0, 4], [-1, 0]]], dtype=np.float32)
    before.setflags(write=False)
    after.setflags(write=False)

    aligned, nearest = patch.change_maps(before, after)

    for result in (aligned, nearest):
        assert result.dtype == np.float32
        assert result.shape == (1, 3)
    np.testing.assert_array_equal(aligned, [[1, 0, 2]])
    np.testing.assert_array_equal(nearest, [[0, 0, 1]])


def test_chunked_search_matches_full_matrix(monkeypatch):
    monkeypatch.setattr(patch, "_CHUNK_SIZE", 4)
    rng = np.random.default_rng(7)
    before = rng.normal(size=(3, 5, 7)).astype(np.float32)
    after = rng.normal(size=before.shape).astype(np.float32)[:, ::-1]
    after[0, 0] = before[-1, -1]

    aligned, nearest = patch.change_maps(before, after)

    bank, queries = (grid.reshape(-1, 7).astype(np.float64) for grid in (before, after))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    distances = 1 - queries @ bank.T
    np.testing.assert_allclose(aligned, distances.diagonal().reshape(3, 5), atol=1e-7)
    np.testing.assert_allclose(nearest, distances.min(axis=1).reshape(3, 5), atol=1e-7)
    assert np.all((0 <= nearest) & (nearest <= aligned) & (aligned <= 2))


def test_extreme_finite_magnitudes():
    limits = np.finfo(np.float32)
    before = np.array([[[limits.max, 0]]], dtype=np.float32)
    after = np.array([[[-limits.smallest_subnormal, 0]]], dtype=np.float32)
    for result in patch.change_maps(before, after):
        np.testing.assert_array_equal(result, [[2]])


@pytest.mark.parametrize("bad", [None, [[[1]]], np.ones((1, 1, 1))])
def test_rejects_wrong_type_or_dtype(bad):
    valid = np.ones((1, 1, 1), dtype=np.float32)
    with pytest.raises(TypeError):
        patch.change_maps(bad, valid)
    with pytest.raises(TypeError):
        patch.change_maps(valid, bad)


@pytest.mark.parametrize("shape", [(2, 3), (1, 1, 1, 1), (0, 2, 3), (2, 0, 3), (2, 3, 0)])
def test_rejects_invalid_shape(shape):
    grid = np.ones(shape, dtype=np.float32)
    with pytest.raises(ValueError):
        patch.change_maps(grid, grid)


def test_rejects_mismatched_shapes_even_with_same_patch_count():
    grid = np.ones((2, 3, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        patch.change_maps(grid, grid.transpose(1, 0, 2))


@pytest.mark.parametrize("value", [0, np.nan, np.inf, -np.inf])
def test_rejects_undefined_cosine(value):
    valid = np.ones((2, 3, 4), dtype=np.float32)
    bad = valid.copy()
    bad[-1, -1] = value
    with pytest.raises(ValueError):
        patch.change_maps(bad, valid)
    with pytest.raises(ValueError):
        patch.change_maps(valid, bad)
