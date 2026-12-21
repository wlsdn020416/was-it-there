"""Localize visible differences in after-image coordinates."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from skimage.measure import label
from skimage.segmentation import find_boundaries

from .classify import aligned_score
from .groups import align
from .light import MODEL, gain_match


def residual(before, after, H):
    """Suppress slight misalignment using the local intensity range."""
    w, h = after.size
    if before.size != after.size or w != h:
        raise ValueError("Expected equal square inputs")
    coeff = list(H[:6])
    coeff[2] *= w
    coeff[5] *= h
    def warp(pic):
        return pic.transform((w, h), Image.Transform.AFFINE, coeff, Image.Resampling.BILINEAR)
    valid = np.asarray(warp(Image.new("L", (w, h), 255))) == 255
    a = np.asarray(warp(before).convert("L")).copy()
    a[~valid] = 0
    b = np.asarray(after.convert("L")).astype(np.int16)
    corrected = gain_match(a, b).astype(np.int16)
    low, high, inside = corrected.copy(), corrected.copy(), valid.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            neighbor = np.roll(corrected, (dy, dx), axis=(0, 1))
            np.minimum(low, neighbor, out=low)
            np.maximum(high, neighbor, out=high)
            inside &= np.roll(valid, (dy, dx), axis=(0, 1))
    inside[[0, -1], :] = False
    inside[:, [0, -1]] = False
    return np.where(inside, np.maximum(0, np.maximum(low-b, b-high)), 0).astype(np.uint8)


def regions(heat):
    cc = label(heat >= 6, connectivity=2)
    counts = np.bincount(cc.ravel())
    peaks = np.zeros(len(counts), dtype=np.uint8)
    np.maximum.at(peaks, cc, heat)
    keep = (counts >= 12) & (peaks >= 18)
    keep[0] = False
    return keep[cc]


def boxes(mask):
    from skimage.measure import regionprops
    return [[x, y, right, bottom] for region in regionprops(label(mask, connectivity=2))
            for y, x, bottom, right in [region.bbox]]


def render(folder, before, after, H, result):
    folder.mkdir(parents=True, exist_ok=True)
    before.save(folder/"before.png")
    after.save(folder/"after.png")
    if H is None:
        return dict(**result, boxes=[], pixels=None)
    heat = residual(before, after, H)
    mask = regions(heat) if result["decision"] == "change" else np.zeros_like(heat, bool)
    rects = boxes(mask)
    Image.fromarray(mask).save(folder/"mask.png")
    Image.fromarray(heat).save(folder/"residual.png")
    base = np.asarray(after)*.55
    strength = np.clip(heat.astype(float)/70, 0, 1)[..., None]
    color = base*(1-strength) + np.array([255, 86, 30])*strength
    Image.fromarray(color.astype(np.uint8)).save(folder/"heat.png")
    overlay = np.asarray(after).copy()
    overlay[find_boundaries(mask, mode="outer")] = (255, 75, 30)
    annotated = Image.fromarray(overlay)
    draw = ImageDraw.Draw(annotated)
    for x, y, right, bottom in rects:
        draw.rectangle((x-3, y-3, right+2, bottom+2), outline="#00ffe0", width=2)
    annotated.save(folder/"overlay.png")
    return dict(**result, boxes=rects, pixels=int(mask.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    H, = align([dict(before=args.before.resolve(), after=args.after.resolve())])
    result = aligned_score(json.loads(MODEL.read_text()), args.before, args.after, H)
    Path("outputs").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="location-", dir="outputs"))
    with Image.open(args.before) as a, Image.open(args.after) as b:
        row = render(folder, a.convert("RGB"), b.convert("RGB"), H, result)
    from .location_report import gallery
    gallery(folder, [dict(row, folder=".")])
    print(folder/"index.html")


if __name__ == "__main__":
    main()
