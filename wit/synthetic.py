"""Paired controls and simulated scratches for Track B."""
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .benchmark import SHA, SIZE, dataset, variants

CASES = ("original", "brightness0.6", "brightness1.4",
         "rot0_zoom1.15_dx0", "rot10_zoom1_dx0")
ROOT = Path("outputs/track-b")


def exclusion(boxes):
    blocked = np.zeros((SIZE, SIZE), dtype=bool)
    for x, y, w, h in boxes:
        blocked[max(0, int(y)-5):math.ceil(y+h)+5,
                max(0, int(x)-5):math.ceil(x+w)+5] = True
    return blocked


def scratch(image, blocked, seed):
    rng = np.random.default_rng(seed)
    gray = np.asarray(image.convert("L"))
    candidates = []
    for _ in range(800):
        x, y = rng.integers(48, SIZE-48, size=2)
        dx = int(rng.integers(12, 39))
        dy = int(rng.integers(-22, 23))
        region = blocked[y-25:y+26, x-dx-3:x+dx+4]
        footprint = Image.new("1", (2*dx+7, 51))
        ImageDraw.Draw(footprint).line([(3, 25-dy), (dx+3, 28), (2*dx+3, 25+dy)], 1, 4)
        if (region & np.asarray(footprint)).any():
            continue
        patch = gray[y-25:y+26, x-dx-3:x+dx+4]
        cost = patch.std() + .04 * math.hypot(x-208, y-208)
        candidates.append((cost, x, y, dx, dy))
    if not candidates:
        raise ValueError(f"No safe placement for {seed}")
    _, x, y, dx, dy = min(candidates)
    alpha = Image.new("L", image.size)
    draw = ImageDraw.Draw(alpha)
    draw.line([(x-dx, y-dy), (x, y+3), (x+dx, y+dy)],
              fill=int(rng.integers(85, 181)), width=int(rng.integers(2, 5)))
    ink = 30 if gray[y, x] > 128 else 225
    return Image.composite(Image.new("RGB", image.size, (ink,)*3), image, alpha)


def pairs(image, boxes, key):
    blocked = exclusion(boxes)
    margin = Image.fromarray(blocked.astype(np.uint8)).filter(ImageFilter.MaxFilter(7))
    marked = scratch(image, np.asarray(margin, dtype=bool), key)
    for (name, control, matrix), (_, changed, _) in zip(
            variants(image), variants(marked), strict=True):
        if name not in CASES:
            continue
        mask = np.any(np.asarray(control) != np.asarray(changed), axis=2)
        forbidden = Image.fromarray(blocked).transform(image.size, Image.Transform.AFFINE, matrix)
        if not mask.any() or (mask & np.asarray(forbidden)).any():
            raise ValueError(f"Invalid mask for {key}/{name}")
        yield name, control, changed, Image.fromarray(mask), matrix


def generate(archive: ZipFile, root: Path):
    data = json.loads(archive.read("_annotations.coco.json"))
    rows = []
    for record in data["images"]:
        key = record["id"]
        folder = root / str(key)
        folder.mkdir(parents=True, exist_ok=True)
        image = Image.open(io.BytesIO(archive.read(record["file_name"]))).convert("RGB")
        if image.size != (SIZE, SIZE):
            raise ValueError("Unexpected dimensions")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        split = "holdout" if int(digest, 16) % 5 == 0 else "dev"
        boxes = [a["bbox"] for a in data["annotations"] if a["image_id"] == key]
        image.save(folder / "before.png")
        Image.new("1", image.size).save(folder / "empty.png")
        for name, control, changed, mask, matrix in pairs(image, boxes, key):
            mask.save(folder / f"{name}_mask.png")
            for label, pic in [("control", control), ("scratch", changed)]:
                after = f"{name}_{label}.png"
                pic.save(folder / after)
                target = "empty.png" if label == "control" else f"{name}_mask.png"
                rows.append(dict(source_id=key, split=split, condition=name, label=label,
                                 before=f"{key}/before.png", after=f"{key}/{after}",
                                 mask=f"{key}/{target}", after_to_before=matrix))
    manifest = dict(source_sha256=SHA, pairs=rows)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(len(rows), "pairs,", sum(r["split"] == "dev" for r in rows), "dev")


if __name__ == "__main__":
    with dataset() as source:
        generate(source, ROOT)
