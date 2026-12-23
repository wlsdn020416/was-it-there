"""CPU-only comparison on a fixed test subset, independent of training caches."""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .aihub_data import ROOT
from .aihub_eval import compare, score


def truth_rows(path):
    label = Path(path.replace("/images/", "/labels/")).with_suffix(".txt")
    for line in label.read_text().splitlines():
        cls, *points = map(float, line.split())
        xy = np.array(points).reshape(-1, 2)
        yield [cls, *xy.min(0), *xy.max(0)]


def sample(model, size):
    counts = defaultdict(lambda: [0, 0])
    paths = (ROOT / "test.txt").read_text().splitlines()[:1024]
    for path in paths:
        result, = model.predict(path, device="cpu", imgsz=size, conf=.35, verbose=False)
        boxes = result.boxes
        predictions = [[c, s, *b] for c, s, b in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist())]
        score(counts, list(truth_rows(path)), predictions, 1)
    print(len(paths), dict(counts))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    # Ultralytics resets torch threads based on CPU affinity.
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    import torch
    torch.set_num_threads(2)
    from ultralytics import YOLO

    checkpoint = Path(sys.argv[1])
    model = YOLO(checkpoint)
    if checkpoint.name == "epoch4.pt":
        compare(model, "second", interim=True)
        sample(model, 640)
        from .aihub_tiles import evaluate, yolo
        evaluate(yolo(model), checkpoint.stem)
    elif checkpoint.name == "best.pt":
        sample(model, 512)
    else:
        raise ValueError("Expected first/weights/best.pt or a copy of epoch4.pt")
