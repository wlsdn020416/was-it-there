"""Decode instance masks from letterboxed model output."""

import numpy as np
from PIL import Image


def decode_mask(proto, coeff, box, size):
    """Return a boolean (height, width) mask for a canvas-space xyxy box.

    Box membership uses output pixel centers and half-open edges.
    """
    width, height = size
    scale = min(640 / width, 640 / height)
    scaled_width, scaled_height = round(width * scale), round(height * scale)
    left, top = (640 - scaled_width) // 2, (640 - scaled_height) // 2

    logits = np.einsum("c,chw->hw", np.asarray(coeff, dtype=np.float32), proto)
    canvas = Image.fromarray(logits).resize((640, 640), Image.Resampling.BILINEAR)
    image = canvas.crop((left, top, left + scaled_width, top + scaled_height))
    mask = np.asarray(image.resize(size, Image.Resampling.BILINEAR)) > 0

    x = left + (np.arange(width) + 0.5) * scaled_width / width
    y = top + (np.arange(height) + 0.5) * scaled_height / height
    x1, y1, x2, y2 = box
    mask &= ((x1 <= x) & (x < x2))[None, :]
    mask &= ((y1 <= y) & (y < y2))[:, None]
    return mask
