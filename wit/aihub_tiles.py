"""Vehicle-relative tiling for the external set. Cache masks by JPEG digest."""
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import benchmark, damage, kairess, segment

ROOT = Path("outputs/external")
CACHE = Path("outputs/vehicle") / segment.REVISION


def cache_masks():
    CACHE.mkdir(parents=True, exist_ok=True)
    for path in sorted(ROOT.glob("*-after.jpg")):
        raw = path.read_bytes()
        target = CACHE / (hashlib.sha256(raw).hexdigest() + ".png")
        if target.exists():
            continue
        mask = segment.car_mask(Image.open(io.BytesIO(raw)).convert("RGB"))
        if mask is None:
            raise ValueError(f"No vehicle in {path.name}")
        Image.fromarray(mask).save(target)
        print(path.name, mask.mean())


def starts(lo, hi, extent):
    size = max(1, round(.4 * extent))
    step = max(1, round(.8 * size))
    count = max(1, 1 + math.ceil((hi - lo - size) / step))
    span = size + step * (count - 1)
    origin = round((lo + hi - span) / 2)
    return sorted({max(0, min(extent - size, origin + i * step))
                   for i in range(count)}), size


def vtiles(vehicle, min_fraction=.30):
    bbox = Image.fromarray(vehicle).getbbox()
    if not bbox:
        return
    x, y, right, bottom = bbox
    xs, w = starts(x, right, vehicle.shape[1])
    ys, h = starts(y, bottom, vehicle.shape[0])
    for top in ys:
        for left in xs:
            if vehicle[top:top+h, left:left+w].mean() >= min_fraction:
                yield left, top, left+w, top+h


def merge(hits):
    kept = []
    for hit in sorted(hits, key=lambda h: -h["score"]):
        if not any(other["category"] == hit["category"] and
                   benchmark.iou(np.array(other["box"]), np.array(hit["box"])) >= .5
                   for other in kept):
            kept.append(hit)
    return kept


def detect(run, image, vehicle=None, *, fixed_pair=False, cell_scores=None):
    scale = np.tile(image.size, 2)
    if vehicle is None or fixed_pair:
        rects = (np.rint(rect * scale).astype(int) for _, rect in kairess.tiles(image))
    else:
        if vehicle.shape != image.size[::-1]:
            raise ValueError("Mask size mismatch")
        rects = vtiles(vehicle)
    hits, filtered = [], []
    for x, y, r, b in rects:
        best = 0.0
        for category, confidence, mask in run(image.crop((x, y, r, b))):
            area = np.count_nonzero(mask)
            if not area:
                continue
            box = np.array(Image.fromarray(mask).getbbox()) + [x, y, x, y]
            hit = dict(category=int(category), score=float(confidence), box=(box / scale).tolist())
            hits.append(hit)
            if vehicle is not None and np.count_nonzero(mask & vehicle[y:b, x:r]) >= .5 * area:
                filtered.append(hit)
                best = max(best, float(confidence))
        if cell_scores is not None:
            cell_scores.append(dict(rect=([x, y, r, b] / scale).tolist(), score=best))
    if fixed_pair:
        return merge(hits), merge(filtered)
    return merge(hits if vehicle is None else filtered)


def cardd():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=damage.REPO, revision=damage.REVISION,
                           filename="model_fp16w.onnx", local_files_only=True)
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != damage.SHA256:
        raise ValueError("Unexpected CarDD weights")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(content, sess_options=options, providers=["CPUExecutionProvider"])

    def run(image):
        output, proto = session.run(["output0", "output1"], {"images": damage.letterbox(image)})
        for c, s, box, coeff in damage.select(output, confidence=.01, iou=.5, limit=300):
            yield c, s, damage.decode_mask(proto[0], coeff, box, image.size)

    return run


def yolo(model):
    def run(image):
        result, = model.predict(image, conf=.01, iou=.5, max_det=300, device="cpu",
                                imgsz=640, retina_masks=True, verbose=False)
        if result.masks is not None:
            for c, s, m in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                               result.masks.data.numpy()):
                yield (1, 2, 0, 3)[int(c)], s, m.astype(bool)

    return run

def evaluate(run, name, *, cells_only=False):
    from .aihub_cells import report
    modes = ("tiles", "ftiles", "vtiles")
    cases = json.loads((ROOT / "results.json").read_text(encoding="utf-8-sig"))
    predictions, cells = {}, {}
    for entry in cases:
        raw = (ROOT / (entry["tag"] + "-after.jpg")).read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        if key not in predictions:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            with Image.open(CACHE / (key + ".png")) as png:
                vehicle = np.asarray(png, bool)
            cells[key] = []
            fixed, filtered = detect(run, image, vehicle, fixed_pair=True, cell_scores=cells[key])
            predictions[key] = dict(tiles=fixed, ftiles=filtered, vtiles=[] if cells_only else detect(run, image, vehicle))
            print(name, len(predictions), len(list(vtiles(vehicle))))
        entry["digest"] = key

    gt = json.loads((ROOT / "gt_boxes.json").read_text(encoding="utf-8-sig"))
    cell_rows = [dict(tag=e["tag"], condition=e["cond"], truth=gt[e["tag"]],
                      cells=cells[e["digest"]]) for e in cases]
    (Path("outputs") / f"{name}-cells.json").write_text(json.dumps(cell_rows))
    report(cell_rows)
    if cells_only:
        return
    for floor in (.35, .01):
        rows = []
        for entry in cases:
            pred = predictions[entry["digest"]]
            tag = entry["tag"]
            rows.append(dict(tag=tag, label=entry["label"], condition=entry["cond"],
                             truth=gt[tag], **{mode: [h for h in pred[mode] if h["score"] >= np.float32(floor)]
                                               for mode in modes}))
        print(name, floor)
        kairess.summarize(rows, modes)
        (Path("outputs") / f"{name}-{floor}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    target = sys.argv[1]
    if target == "cache":
        cache_masks()
    elif target == "cardd":
        evaluate(cardd(), "cardd", cells_only="--cells" in sys.argv)
    else:
        from ultralytics import YOLO
        evaluate(yolo(YOLO(target)), Path(target).stem, cells_only="--cells" in sys.argv)
