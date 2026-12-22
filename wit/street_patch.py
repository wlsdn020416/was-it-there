"""Compare aligned street patches against paired synthetic scratches."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.filters import sobel
from skimage.metrics import structural_similarity

from server.analysis import Engine, align, bbox, decode, on_vehicle
from wit import damage
from wit.synthetic import SIZE, scratch

ROOT = Path("outputs/patch")
PAIRS = (1831, 1835, 1841, 1843)


def prepare(folder, engine):
    for n in PAIRS:
        before, after = [
            decode((folder / f"IMG_{i}.jpeg").read_bytes())[0] for i in (n, n + 1)
        ]
        mask = engine.mask(after)
        _, alignment, _ = align(engine.mask(before), mask)
        hits = [
            dict(label=damage.LABELS[c], score=float(s), box=bbox(m))
            for c, s, m in damage.segment(after, engine.runner, include_weak=True)
            if on_vehicle(m, mask)
        ]
        data = dict(alignment=alignment, hits=hits, size=after.size)
        print(n, data, flush=True)
        (ROOT / f"{n}.json").write_text(json.dumps(data))
        for tag, image in [
            ("before", before),
            ("after", after),
            ("mask", Image.fromarray(mask)),
        ]:
            image.resize((SIZE, SIZE)).save(ROOT / f"{n}-{tag}.png")


METRICS = ("ssim_loss", "edge", "new_edge")


def scores(a, b):
    a = a - a.mean() + b.mean()
    diff = sobel(b) - sobel(a)
    return dict(
        ssim_loss=1 - structural_similarity(a, b, data_range=255),
        edge=np.abs(diff).mean(),
        new_edge=np.percentile(diff, 98),
    )


def cropped(folder, engine):
    before, after = [
        decode((folder / f"shot-right-{tag}.jpg").read_bytes())[0]
        for tag in ("before", "after")
    ]
    mask = engine.mask(after)
    _, alignment, _ = align(engine.mask(before), mask)
    print("crop", alignment, after.size)
    for image in (before, after):
        hits = [
            dict(label=damage.LABELS[c], score=float(s), box=bbox(m))
            for c, s, m in damage.segment(image, engine.runner, include_weak=True)
            if image is before or on_vehicle(m, mask)
        ]
        print(hits)
    return evaluate(
        1835,
        alignment,
        hits,
        before.resize((SIZE, SIZE)),
        after.resize((SIZE, SIZE)),
        None,
    )


def measure(n):
    data = json.loads((ROOT / f"{n}.json").read_text())
    before, after, mask = [
        Image.open(ROOT / f"{n}-{tag}.png").copy()
        for tag in ("before", "after", "mask")
    ]
    return evaluate(n, data["alignment"], data["hits"], before, after, mask)


def evaluate(n, alignment, hits, before, after, mask):
    if not alignment["passed"]:
        raise ValueError(f"Alignment failed for {n}")
    (scale, _, tx), (_, _, ty) = alignment["after_to_before"]
    before = before.convert("L")
    gray = np.asarray(after.convert("L"), float)
    rows = []

    def add(group, index, box, image=gray, score=None):
        x, y, r, bottom = np.asarray(box) * SIZE
        w, h = max(16, r - x), max(16, bottom - y)
        left, t = round((x + r) / 2 - w * 0.75), round((y + bottom) / 2 - h * 0.75)
        width, height = round(w * 1.5), round(h * 1.5)
        if left < 0 or t < 0 or left + width > SIZE or t + height > SIZE:
            raise ValueError((n, group, box))
        for shift in (0, 2, 4):
            u, v = scale * left + tx * SIZE + shift, scale * t + ty * SIZE
            if min(u, v) < 0 or max(u + scale * width, v + scale * height) > SIZE:
                raise ValueError((n, group, box))
            patch = before.transform(
                (width, height),
                Image.Transform.AFFINE,
                (scale, 0, u, 0, scale, v),
                Image.Resampling.BILINEAR,
            )
            values = scores(
                np.asarray(patch, float), image[t : t + height, left : left + width]
            )
            rows.append(
                dict(
                    pair=n,
                    group=group,
                    index=index,
                    score=score,
                    box=list(box),
                    shift=shift,
                    **values,
                )
            )

    for i, hit in enumerate(hits):
        add("hit", i, hit["box"], score=hit["score"])
    if mask is None:
        return rows
    rng = np.random.default_rng(n)
    blocked = ~np.asarray(mask, bool)
    ys, xs = np.where(~blocked)
    for i in range(20):
        marked = scratch(after, blocked, n * 100 + i)
        difference = np.any(np.asarray(marked) != np.asarray(after), axis=2)
        box = bbox(difference)
        add("scratch", i, box, np.asarray(marked.convert("L"), float))
        add("control", i, box)
        x, y, r, b = np.asarray(box) * SIZE
        while True:
            j = rng.integers(len(xs))
            cx, cy = xs[j], ys[j]
            dx, dy = max(16, r - x) * 0.5, max(16, b - y) * 0.5
            if (
                min(cx, cy, SIZE - cx, SIZE - cy) > 1.5 * max(dx, dy) + 25
                and not blocked[
                    int(cy - dy) : int(cy + dy) + 1, int(cx - dx) : int(cx + dx) + 1
                ].any()
            ):
                break
        add("random", i, np.array([cx - dx, cy - dy, cx + dx, cy + dy]) / SIZE)
    return rows


def summarize(rows):
    with (ROOT / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    base = [r for r in rows if not r["shift"]]
    for metric in METRICS:

        def cutoff(exclude=None):
            return np.percentile(
                [
                    r[metric]
                    for r in base
                    if r["group"] == "scratch" and r["pair"] != exclude
                ],
                5,
            )

        threshold = cutoff()
        folds = {n: cutoff(n) for n in PAIRS}
        print(metric, round(threshold, 6), np.round(list(folds.values()), 6))
        for group in ("hit", "random", "control", "scratch"):
            sample = [r for r in base if r["group"] == group]
            if not sample:
                continue
            distribution = np.percentile([r[metric] for r in sample], [10, 50, 90])
            hidden = [
                sum(
                    r[metric] < threshold
                    for r in rows
                    if r["group"] == group and r["shift"] == shift
                )
                for shift in (0, 2, 4)
            ]
            held_out = sum(r[metric] < folds[r["pair"]] for r in sample)
            print(group, len(sample), distribution.round(5), hidden, held_out)
        for r in base:
            if r["group"] == "hit":
                missed = sum(
                    x[metric] <= r[metric] for x in base if x["group"] == "scratch"
                )
                print(
                    r["pair"],
                    round(r["score"], 3),
                    round(r[metric], 5),
                    "forced misses",
                    missed,
                )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    engine = Engine()
    if sys.argv[1] != "--cached":
        prepare(Path(sys.argv[1]), engine)
    rows = cropped(Path(sys.argv[2]), engine)
    summarize(rows + [row for n in PAIRS for row in measure(n)])
