"""Carvana cardinal views: vehicle overlap and damage proposals."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from PIL import Image

from . import damage, segment
from .view_data import IDS, ROOT, fetch

SIDES = {"front": 1, "left": 5, "rear": 9, "right": 13}
OUT = ROOT / "four-sides"


def evaluate(key, side, runner):
    stem = f"{key}_{SIDES[side]:02d}"
    with Image.open(ROOT / f"{stem}.jpg") as photo:
        image = photo.convert("RGB")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    with Image.open(ROOT / f"{stem}.png") as mask:
        truth = np.asarray(mask.resize(image.size, Image.Resampling.NEAREST)) > 0
    prediction = segment.car_mask(image)
    found = prediction is not None
    if not found:
        prediction = np.zeros_like(truth)
    overlap = (prediction & truth).sum() / (prediction | truth).sum()
    Image.fromarray(prediction).save(OUT / f"{stem}.png")
    candidates = []
    for index, score, region in damage.segment(image, runner):
        filename = f"{stem}-candidate-{len(candidates) + 1}.jpg"
        overlay = Image.composite(Image.new("RGB", image.size, "red"), image,
                                  Image.fromarray(region))
        Image.blend(image, overlay, 0.5).save(OUT / filename, quality=95)
        candidates.append(dict(label=damage.LABELS[index], score=float(score),
                               preview=filename, pixels=int(region.sum()),
                               vehicle_pixels=int((region & truth).sum())))
    return dict(key=key, side=side, found=found, iou=float(overlap),
                area=float(prediction.mean()), candidates=candidates)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f"{key}_{view:02d}.{ext}" for key in IDS for view in SIDES.values()
             for ext in ("jpg", "png")]
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(fetch, files))
    (OUT / "files.json").write_text(json.dumps(hashes, indent=2))
    runner = damage.session()
    with (OUT / "rows.jsonl").open("w", encoding="utf-8") as log:
        for key in IDS:
            for side in SIDES:
                row = evaluate(key, side, runner)
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(key, flush=True)


if __name__ == "__main__":
    main()
