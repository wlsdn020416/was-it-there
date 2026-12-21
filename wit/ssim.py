"""Compute pixelwise changes in structural similarity."""

import numpy as np
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity


def change_map(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Return 1 minus local luminance SSIM for aligned uint8 RGB images.

    Both images must have the same (H, W, 3) shape, with H and W at least 32.
    The returned float32 map has shape (H, W).
    """
    _, similarity = structural_similarity(
        rgb2gray(before), rgb2gray(after), data_range=1.0, full=True
    )
    return (1.0 - similarity).astype(np.float32)
