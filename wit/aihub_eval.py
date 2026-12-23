"""Run python -m wit.aihub_eval first in the isolated training directory."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import benchmark, kairess
from .aihub_data import NAMES


def score(counts, truth, predictions, area):
    """Greedy class-aware matching in descending confidence order."""
    matched = set()
    for cls, conf, *box in sorted(predictions, key=lambda p: -p[1]):
        if conf < 0.35:
            break
        candidates = [(benchmark.iou(np.array(box), np.array(row[1:])), i)
                      for i, row in enumerate(truth) if row[0] == cls and i not in matched]
        overlap, index = max(candidates, default=(0, None))
        if overlap >= 0.5:
            matched.add(index)
    for i, (cls, x, y, right, bottom) in enumerate(truth):
        fraction = (right - x) * (bottom - y) / area
        size = int(np.searchsorted([.005, .01, .03], fraction, side="right"))
        for key in (NAMES[int(cls)], f"size{size}"):
            counts[key][0] += int(i in matched)
            counts[key][1] += 1


def internal(model, name, split):
    from ultralytics.models.yolo.segment.val import SegmentationValidator

    counts = defaultdict(lambda: [0, 0])

    class Validator(SegmentationValidator):
        def _process_batch(self, preds, batch):
            h, w = batch["ori_shape"]
            gain = batch["ratio_pad"][0]
            truth = [[c, *b] for c, b in zip(batch["cls"].tolist(), batch["bboxes"].tolist())]
            predictions = [[c, s, *b] for c, s, b in zip(
                preds["cls"].tolist(), preds["conf"].tolist(), preds["bboxes"].tolist())]
            score(counts, truth, predictions, h * w * gain[0] * gain[1])
            return super()._process_batch(preds, batch)

    metrics = model.val(validator=Validator, data=str(Path(name + ".yaml").resolve()),
                        split=split, device=0, imgsz=640 if name == "second" else 512,
                        batch=8 if name == "second" else 16, workers=4,
                        plots=False, half=True, conf=.001)
    print(metrics.results_dict, dict(counts))


def compare(model, name, *, interim=False):
    def run(image):
        result, = model.predict(image, conf=.35, device="cpu" if interim else 0,
                                imgsz=640 if name == "second" else 512,
                                retina_masks=True, verbose=False)
        if result.masks is None:
            return []
        return [((1, 2, 0, 3)[int(c)], s, mask)
                for c, s, mask in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                      result.masks.data.cpu().numpy().astype(bool)) if mask.any()]

    print("Jijo", kairess.public(run))
    kairess.ROOT.mkdir(parents=True, exist_ok=True)
    if interim:
        kairess.external("aihub-epoch5", run)
        return
    kairess.external("aihub-full" if name == "second" else "aihub", run)
    for path in sorted(Path("outputs/views").glob("*_05.jpg")):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        rect = (int(.44*w), int(.48*h), int(.56*w), int(.60*h))
        before = run(image)
        ImageDraw.Draw(image).ellipse(rect, outline="yellow", width=max(2, w//400))
        after = run(image)
        x, y, r, b = rect
        print("marker", path.stem, len(before), len(after),
              sum(int(m[y:b, x:r].any()) for _, _, m in after))


if __name__ == "__main__":
    import torch
    torch.cuda.set_per_process_memory_fraction(.1)
    from ultralytics import YOLO

    name = sys.argv[1]
    model = YOLO(f"{name}/weights/best.pt")
    if name != "pilot":
        compare(model, name)
    internal(model, name, "val" if name == "pilot" else "test")
