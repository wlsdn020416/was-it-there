"""CPU patch experiment. Input locations are supplied, not detected here."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from skimage.filters import sobel

from . import street_patch as street
from . import synthetic, vectors, learn
from .views import IDS, frame

ROOT = Path("outputs/pair-model")
SIZE = synthetic.SIZE
FOLDS = {1831: 0, 1835: 0, 1841: 1, 1843: 2}


def crops(before, after, box, matrix):
    """416px images, normalized xyxy and normalized after-to-before scale/translation."""
    (s, xy, tx), (yx, sy, ty) = matrix
    if xy or yx or sy != s or s <= 0:
        raise ValueError("Expected translation and isotropic scale")
    x, y, r, b = np.array(box) * SIZE
    w, h = max(16, r - x), max(16, b - y)
    lft, top = round((x + r) / 2 - w * 0.75), round((y + b) / 2 - h * 0.75)
    shape = round(w * 1.5), round(h * 1.5)
    u, v = s * lft + tx * SIZE, s * top + ty * SIZE
    if (
        min(lft, top, u, v) < 0
        or max(lft + shape[0], top + shape[1], u + s * shape[0], v + s * shape[1])
        > SIZE
    ):
        raise ValueError("Patch outside image")
    a = before.convert("L").transform(
        shape, Image.Transform.AFFINE, (s, 0, u, 0, s, v), Image.Resampling.BILINEAR
    )
    return a, after.convert("L").crop((lft, top, lft + shape[0], top + shape[1]))


def features(a, b):
    def resized(pic):
        return np.asarray(
            pic.convert("RGB").resize((vectors.RES,) * 2, Image.Resampling.BILINEAR)
        )

    x, y = [np.asarray(pic.convert("L"), float) for pic in (a, b)]
    scores = street.scores(x, y)
    base = vectors.vector(resized(a), resized(b))
    # Absolute difference loses which image has the stronger edge.
    edges = [float(np.percentile(sobel(z), 98)) for z in (x, y)]
    return np.maximum(base + list(scores.values()) + edges, 0).tolist()


def samples(folder):
    with (street.ROOT / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    for n in street.PAIRS:
        before, after, mask = [
            Image.open(street.ROOT / f"{n}-{tag}.png").copy()
            for tag in ("before", "after", "mask")
        ]
        matrix = json.loads((street.ROOT / f"{n}.json").read_text())["alignment"][
            "after_to_before"
        ]
        for row in rows:
            if int(row["pair"]) != n or int(row["shift"]):
                continue
            kind = row["group"]
            a, b = before, after
            transform = matrix
            if kind == "hit":
                a, b = [
                    Image.open(folder / f"shot-right-{tag}.jpg")
                    .convert("RGB")
                    .resize((SIZE, SIZE))
                    for tag in ("before", "after")
                ]
                # Measured by street_patch for the fixed proposal JPEGs.
                s = 0.9453928870815033
                transform = [[s, 0, 0.00761129621508827], [0, s, 0.03081908680472678]]
            if kind == "scratch":
                b = synthetic.scratch(
                    after, ~np.asarray(mask, bool), n * 100 + int(row["index"])
                )
            pair = crops(
                a,
                b,
                json.loads(row["box"].replace("np.float64(", "").replace(")", "")),
                transform,
            )
            yield (
                str(n),
                FOLDS[n],
                kind,
                kind == "scratch",
                pair,
                float(row["ssim_loss"]),
            )

    manifest = json.loads((synthetic.ROOT / "manifest.json").read_text())
    for row in manifest["pairs"]:
        if (
            row["split"] != "dev"
            or row["condition"] != "original"
            or row["label"] != "scratch"
        ):
            continue
        a, b, mask = [
            Image.open(synthetic.ROOT / row[name]).copy()
            for name in ("before", "after", "mask")
        ]
        box = np.array(mask.getbbox()) / SIZE
        for pos in (True, False):
            pair = crops(a, a if not pos else b, box, [[1, 0, 0], [0, 1, 0]])
            yield str(row["source_id"]), -1, "track", pos, pair, None

    yield from carvana()


def carvana():
    for i, key in enumerate(IDS[:6]):
        data = frame(key, 5)
        a = data["real"]
        rng = np.random.default_rng(i)
        for _ in range(12):
            s = rng.uniform(0.95, 1.05)
            dx, dy = rng.uniform(-5, 5, 2) + (1 - s) * SIZE / 2
            b = a.transform(
                a.size,
                Image.Transform.AFFINE,
                (s, 0, dx, 0, s, dy),
                Image.Resampling.BILINEAR,
            )
            b = ImageEnhance.Brightness(b).enhance(rng.uniform(0.75, 1.25))
            cx, cy = rng.integers(120, 296), rng.integers(185, 240)
            box = np.array([cx - 24, cy - 14, cx + 24, cy + 14]) / SIZE
            if not data["mask"].getpixel((int(s * cx + dx), int(s * cy + dy))):
                continue
            pair = crops(a, b, box, [[s, 0, dx / SIZE], [0, s, dy / SIZE]])
            yield key, i % 3, "carvana", False, pair, None


def extract(source, name="features.jsonl"):
    with (ROOT / name).open("w") as f:
        for key, fold, kind, pos, pair, expected in source:
            x = features(*pair)
            if expected is not None:
                assert np.isclose(x[12], expected), (key, x[12], expected)
            print(
                json.dumps(dict(key=key, fold=fold, kind=kind, pos=pos, x=x)),
                file=f,
                flush=True,
            )


def classify(model, before, after, box, matrix):
    """Return score and decision for a normalized box on an aligned image pair."""
    if model["revision"] != learn.REVISION:
        raise ValueError("DINOv2 revision mismatch")
    images = [im.convert("RGB").resize((SIZE, SIZE)) for im in (before, after)]
    x = np.array([features(*crops(*images, box, matrix))])
    score = float(learn.predict(model["head"], x)[0])
    return dict(
        score=score, changed=score >= model["threshold"], ssim_loss=float(x[0, 12])
    )


def cutoff(positive):
    """Largest strict cutoff hiding at most 5% of the supplied positives."""
    return float(np.sort(positive)[len(positive) // 20])


def train(rows):
    x = np.array([r["x"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    kind = np.array([r["kind"] for r in rows])
    pos = np.array([r["pos"] for r in rows])
    valid = fold >= 0
    street_eval = valid & (kind != "carvana")
    if (
        street_eval.sum(),
        pos[valid].sum(),
        sum(kind == "hit"),
        sum(kind == "track"),
    ) != (241, 80, 1, 186):
        raise ValueError("Unexpected sample counts")
    if {r["key"] for r in rows if r["kind"] == "carvana"} != set(IDS[:6]):
        raise ValueError("Unexpected Carvana training vehicles")
    methods = {"ssim": None, "fusion": list(range(x.shape[1]))}
    for method, columns in methods.items():
        scores = np.zeros(len(rows))
        thresholds = np.zeros(len(rows))
        for f in range(3):
            test = fold == f
            fit_rows = ~test & (kind != "hit")
            head = (
                learn.fit(x[fit_rows], pos[fit_rows], columns)
                if columns
                else {"baseline": 12}
            )
            pred = learn.predict(head, x)
            scores[test] = pred[test]
            thresholds[test] = cutoff(pred[fit_rows & pos & valid])
        hit = kind == "hit"
        print(
            method,
            "hit",
            scores[hit],
            "train cutoffs",
            [thresholds[fold == i][0] for i in range(3)],
        )
        policies = [("fold", thresholds), ("pooled", cutoff(scores[pos & valid]))]
        if not columns:
            policies.insert(0, ("fixed", 0.285033))
        for name, t in policies:
            hidden = scores < t
            print(
                name,
                "cut",
                t if np.isscalar(t) else "per fold",
                "miss/control/random/hit/carvana",
                [
                    int(sum(hidden & (kind == k)))
                    for k in ("scratch", "control", "random", "hit", "carvana")
                ],
                "by fold",
                [
                    (
                        int(sum(hidden & (fold == f) & pos)),
                        int(sum(hidden & (fold == f) & ~pos & street_eval)),
                    )
                    for f in range(3)
                ],
            )
            if name == "pooled" and columns:
                final = learn.fit(x[~hit], pos[~hit], columns)
                (ROOT / "model.json").write_text(
                    json.dumps(dict(head=final, threshold=t, revision=learn.REVISION))
                )
        for row, score, th in zip(rows, scores, thresholds, strict=True):
            row[method] = float(score)
            row[method + "_threshold"] = float(th)
    print("carvana", sum(kind == "carvana"))
    (ROOT / "oof.json").write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k != "x"} for r in rows if r["fold"] >= 0]
        )
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] != "--cached":
        extract(samples(Path(sys.argv[1])))
    train(
        [
            json.loads(line)
            for line in (ROOT / "features.jsonl").read_text().splitlines()
        ]
    )
