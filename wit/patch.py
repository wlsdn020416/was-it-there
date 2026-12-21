"""Cosine change maps for aligned patch feature grids."""

import numpy as np


_CHUNK_SIZE = 1024


def _unit_patches(grid):
    # Float64 keeps squared norms in range for all finite float32 features.
    patches = grid.reshape(-1, grid.shape[-1])
    norms = np.sqrt(np.einsum("ij,ij->i", patches, patches, dtype=np.float64))
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("each patch must be finite and have nonzero norm")
    return patches / norms[:, None]


def _distance(similarity):
    return np.clip(1.0 - similarity, 0.0, 2.0).astype(np.float32)


def change_maps(before, after):
    """Return (aligned, nearest) float32 cosine distances on the after grid.

    Both inputs must be float32 arrays with the same nonempty (H, W, D)
    shape and finite, nonzero patch vectors. Each after patch is compared
    with its original position and with the closest patch anywhere in before.
    """
    for grid in (before, after):
        if not isinstance(grid, np.ndarray) or grid.dtype != np.float32:
            raise TypeError("feature grids must be float32 NumPy arrays")
        if grid.ndim != 3 or 0 in grid.shape:
            raise ValueError("expected a nonempty (H, W, D) feature grid")
    if before.shape != after.shape:
        raise ValueError("feature grids must have identical shapes")

    bank = _unit_patches(before)
    queries = _unit_patches(after)
    aligned = np.einsum("ij,ij->i", queries, bank)
    best = aligned.copy()

    # Bound the similarity matrix on both axes, even for large patch grids.
    for i in range(0, len(queries), _CHUNK_SIZE):
        batch = queries[i : i + _CHUNK_SIZE]
        scores = best[i : i + _CHUNK_SIZE]
        for j in range(0, len(bank), _CHUNK_SIZE):
            block = bank[j : j + _CHUNK_SIZE]
            np.maximum(scores, (batch @ block.T).max(axis=1), out=scores)

    shape = after.shape[:2]
    return _distance(aligned).reshape(shape), _distance(best).reshape(shape)
