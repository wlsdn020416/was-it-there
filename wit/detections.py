"""Decode six-class YOLOv8 segmentation predictions on a 640 × 640 canvas."""

from numbers import Integral, Real

import numpy as np


def _validate(output, confidence, iou, limit):
    if not isinstance(output, np.ndarray) or output.dtype.kind != "f":
        raise TypeError("output must be a floating-point NumPy array")
    if output.ndim != 3 or output.shape[:2] != (1, 42):
        raise ValueError("expected output shape (1, 42, N)")
    if not np.isfinite(output).all():
        raise ValueError("output must be finite")
    probabilities = output[0, 4:10]
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("class probabilities must be in [0, 1]")
    for name, value in (("confidence", confidence), ("iou", iou)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if isinstance(limit, bool) or not isinstance(limit, Integral):
        raise TypeError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be positive")


def select(output, confidence=0.35, iou=0.5, limit=20):
    """Return (class_id, score, xyxy, mask_coefficients) in descending score order.

    Decode the best class per column of a (1, 42, N) float array. Keep scores
    at least equal to confidence and break ties by original column order.
    Discard empty clipped boxes and suppress same-class IoU strictly above iou.
    """
    _validate(output, confidence, iou, limit)
    rows = output[0].T
    probabilities = rows[:, 4:10]
    scores = probabilities.max(axis=1)
    candidates = np.flatnonzero(scores >= confidence)
    classes = probabilities[candidates].argmax(axis=1)
    scores = scores[candidates]

    geometry = rows[candidates, :4].astype(np.float64)
    centers, half_sizes = geometry[:, :2], geometry[:, 2:] / 2
    boxes = np.column_stack((centers - half_sizes, centers + half_sizes))
    np.clip(boxes, 0, 640, out=boxes)
    sizes = boxes[:, 2:] - boxes[:, :2]
    areas = sizes[:, 0] * sizes[:, 1]
    valid = np.flatnonzero((sizes > 0).all(axis=1))
    order = valid[np.argsort(-scores[valid], kind="stable")]

    selected = []
    while order.size:
        best, rest = order[0], order[1:]
        class_id = int(classes[best])
        box = tuple(map(float, boxes[best]))
        coeff = rows[candidates[best], 10:].copy()
        selected.append((class_id, float(scores[best]), box, coeff))
        if len(selected) == limit:
            break

        start = np.maximum(boxes[best, :2], boxes[rest, :2])
        end = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        intersection = np.maximum(end - start, 0).prod(axis=1)
        union = areas[best] + areas[rest] - intersection
        same_class = classes[rest] == class_id
        order = rest[~(same_class & (intersection > iou * union))]
    return selected
