"""Probe the frozen vehicle segmenter on side-view crops from Carvana."""
import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .segment import MODEL, REVISION, SCORE, car_mask
from .view_data import IDS, ROOT, download
from .views_seg import iou

VIEW = 5
OUT = ROOT / "closeups"
# Fractions of the reference vehicle bounding box (left, top, right, bottom).
# In Carvana view 05, the front of the vehicle faces left.
CROPS = {
    "full": None,
    "doors": (0.23, 0.10, 0.77, 0.91),
    "door_tight": (0.34, 0.38, 0.58, 0.79),
    "front_bumper": (-0.06, 0.34, 0.25, 1.06),
    "rear_bumper": (0.75, 0.34, 1.06, 1.06),
}


def crop_box(bounds, fractions, size):
    if fractions is None:
        return (0, 0, *size)
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    x0, y0, x1, y1 = fractions
    return (
        max(0, round(left + width * x0)),
        max(0, round(top + height * y0)),
        min(size[0], round(left + width * x1)),
        min(size[1], round(top + height * y1)),
    )


def preview(image, truth, prediction):
    """Mark missed car pixels in red and excess pixels in blue."""
    pixels = np.asarray(image).copy()
    for region, color in ((truth & ~prediction, (255, 55, 55)),
                          (prediction & ~truth, (55, 140, 255))):
        pixels[region] = pixels[region] // 2 + np.array(color, dtype=np.uint8) // 2
    return ImageOps.contain(Image.fromarray(pixels), (210, 145))


def evaluate(key, sheets, index):
    name = f"{key}_{VIEW:02d}"
    with Image.open(ROOT / f"{name}.jpg") as pic, Image.open(ROOT / f"{name}.png") as mask:
        image = pic.convert("RGB")
        reference = mask.convert("L").point(lambda value: 255 if value else 0)
    bounds = reference.getbbox()
    if image.size != reference.size or bounds is None:
        raise ValueError(f"Invalid reference mask for {name}")

    for condition, fractions in CROPS.items():
        box = crop_box(bounds, fractions, image.size)
        cropped = image.crop(box)
        truth = np.asarray(reference.crop(box)) > 0
        if not truth.any():
            raise ValueError(f"Empty reference mask for {name} ({condition})")
        prediction = car_mask(cropped)
        found = prediction is not None
        if not found:
            prediction = np.zeros_like(truth)
        score = iou(prediction, truth)
        x, y = (index % 4) * 220, (index // 4) * 170
        sheet = sheets[condition]
        sheet.paste(preview(cropped, truth, prediction), (x + 5, y + 22))
        ImageDraw.Draw(sheet).text((x + 5, y + 5),
                                  f"{key} | {'IoU ' + format(score, '.3f') if found else 'no vehicle'}",
                                  fill="white")
        yield dict(vehicle=key, crop=condition, box=box, found=found,
                   reference_fraction=float(truth.mean()), iou=score)


def summarize(rows):
    results = {}
    for condition in CROPS:
        group = [row for row in rows if row["crop"] == condition]
        scores = [row["iou"] for row in group]
        results[condition] = dict(
            total=len(group), found=sum(row["found"] for row in group),
            mean_iou=round(float(np.mean(scores)), 4), min_iou=round(min(scores), 4),
            mean_reference_fraction=round(float(np.mean([row["reference_fraction"] for row in group])), 4),
            fully_vehicle=sum(row["reference_fraction"] == 1 for row in group),
        )
    return dict(model=MODEL, revision=REVISION, score_threshold=SCORE,
                view=VIEW, crop_fractions=CROPS, results=results)


def main():
    download()
    OUT.mkdir(parents=True, exist_ok=True)
    sheets = {condition: Image.new("RGB", (880, 170 * ((len(IDS) + 3) // 4)), "#232323")
              for condition in CROPS}
    rows = []
    for index, key in enumerate(IDS):
        rows.extend(evaluate(key, sheets, index))
        print(f"{index + 1}/{len(IDS)} {key}", flush=True)
    for condition, sheet in sheets.items():
        sheet.save(OUT / f"{condition}.jpg", quality=90)
    summary = json.dumps(summarize(rows), indent=2) + "\n"
    (OUT / "rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
