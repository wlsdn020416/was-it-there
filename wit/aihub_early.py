"""CPU-only external diagnostic for a copied checkpoint."""
import json
import os
import sys

import numpy as np

from . import benchmark, kairess


def nearby(rows, mode, condition):
    scores = []
    for row in rows:
        if row["condition"] != condition:
            continue
        truth = np.array(row["truth"])
        strict = center = 0
        for hit in row[mode]:
            box = np.array(hit["box"])
            mid = (box[:2] + box[2:]) / 2
            if benchmark.iou(box, truth) >= .5:
                strict = max(strict, hit["score"])
            if np.all(mid >= truth[:2]) and np.all(mid <= truth[2:]):
                center = max(center, hit["score"])
        scores.append((row["tag"], strict, center))
    print(mode, condition, scores)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    # Ultralytics resets torch threads based on CPU affinity.
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from ultralytics import YOLO
    import cv2
    cv2.setNumThreads(1)

    model = YOLO(sys.argv[1])

    def run(image):
        result, = model.predict(image, conf=threshold, device="cpu", imgsz=640,
                                retina_masks=True, verbose=False)
        if result.masks is None:
            return []
        return [((1, 2, 0, 3)[int(c)], s, mask)
                for c, s, mask in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                      result.masks.data.numpy().astype(bool)) if mask.any()]

    for threshold in (.35, .01):
        name = f"early-{threshold}"
        kairess.external(name, run)
        rows = json.loads((kairess.ROOT / f"{name}-external.json").read_text())
        for mode in ("full", "tiles"):
            for condition in "BC":
                nearby(rows, mode, condition)
