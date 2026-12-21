"""Project a full-preview instance mask into the comparison region."""

import numpy as np
from PIL import Image


def project_mask(mask, transform, box, side=518) -> np.ndarray:
    """Sample a boolean source mask on the square grid of the after rectangle."""
    height, width = mask.shape
    (x, y), (u, v) = np.asarray(box)[[0, 2]]
    homography = np.append(np.asarray(transform, dtype=np.float64), 1).reshape(3, 3)

    # Match inputs.py: Pillow maps output pixel centres to source edge coordinates.
    crop = np.array([[(u - x) / side, 0, x],
                     [0, (v - y) / side, y],
                     [0, 0, 1]])
    mapping = np.diag([width, height, 1]) @ homography @ crop
    coefficients = (mapping / mapping[2, 2]).ravel()[:8].tolist()

    image = Image.fromarray(mask)
    projected = image.transform((side, side), Image.Transform.PERSPECTIVE,
                                coefficients, resample=Image.Resampling.NEAREST)
    return np.asarray(projected)
