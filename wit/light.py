"""Illumination experiment. All inputs are from automatic alignment."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.exposure import equalize_adapthist

from .compare import change_map, top_score
from .learn import arrays, fit, interval, predict, read, report, threshold
from .light_data import OUT
from .synthetic import ROOT
from .vectors import prepare, vector

OLD = Path("experiments/v09/model.json")
MODEL = Path("experiments/v10/model.json")
COLUMNS = {"gain": list(range(12, 16)), "clahe": list(range(16, 20)),
           "augmented": list(range(12, 16)), "fusion": list(range(16))}


def gain_match(a, b):
    valid = (a >= 12) & (a <= 243) & (b >= 5) & (b <= 249)
    if valid.sum() < 100:
        return a
    gain = np.median(b[valid].astype(float) / a[valid])
    return np.clip(np.rint(a.astype(float) * np.clip(gain, .4, 2)), 0, 255).astype(np.uint8)


def clahe(pic):
    gray = np.asarray(Image.fromarray(pic).convert("L"))
    enhanced = equalize_adapthist(gray, kernel_size=28, clip_limit=.02)
    return np.repeat(np.rint(enhanced * 255).astype(np.uint8)[:, :, None], 3, axis=2)


def stats(a, b):
    m = change_map(a, b)
    return [top_score(m), float(m.mean()), float(m.std()), float(m.max())]


def extra(a, b):
    return stats(gain_match(a, b), b) + stats(clahe(a), clahe(b))


def load_pair(root, row):
    with Image.open(root / row["before"]) as a, Image.open(root / row["after"]) as b:
        return prepare(a, b, row["H"])


def train():
    rows = read("dev")
    augmented = []
    for r in rows:
        if r["H"] is None:
            continue
        a, b = load_pair(ROOT, r)
        r["x"] += extra(a, b)
        if r["part"] == "train" and r["condition"] == "original":
            for gamma in (.7, 1.5):
                changed = np.rint(255*(b / 255.)**gamma).astype(np.uint8)
                augmented.append(dict(label=r["label"], x=stats(gain_match(a, changed), changed)))
    train_rows = [r for r in rows if r["part"] == "train"]
    val = [r for r in rows if r["part"] == "val"]
    x, y = arrays(train_rows)
    vx, vy = arrays(val)
    ax, ay = arrays(augmented)
    old = json.loads(OLD.read_text())
    heads = {"v09": old["heads"][old["selected"]]}
    for name, cols in COLUMNS.items():
        if name == "augmented":
            head = fit(np.vstack([x[:, cols], ax]), np.r_[y, ay], list(range(4)))
            head["columns"] = cols
        else:
            head = fit(x, y, cols)
        head["threshold"] = threshold(vy, predict(head, vx))
        heads[name] = head
    validation = report(val, heads)
    selected = max(heads, key=lambda k: validation["scores"][k]["f1"])
    return dict(revision=old["revision"], resolution=old["resolution"], features="light-v1",
                selected=selected, heads=heads, validation=validation,
                train=report(train_rows, heads), augmented=len(augmented))


def evaluate(model):
    data = json.loads((OUT/"pairs.json").read_text())
    rows = data["rows"]
    for i, r in enumerate(rows):
        r["x"] = None
        if r["H"] is not None:
            a, b = load_pair(OUT, r)
            r["x"] = vector(a, b) + extra(a, b)
        if (i+1) % 50 == 0:
            print(i+1, flush=True)
    name = model["selected"]
    heads = {k: model["heads"][k] for k in ("v09", name)}
    (OUT/"scores.json").write_text(json.dumps(rows, allow_nan=False))
    return dict(selected=name, skipped=data["skipped"],
                sources=sorted({r["source_id"] for r in rows}), overall=report(rows, heads),
                delta_f1_interval=interval(rows, heads, name, "v09"),
                conditions={c: report([r for r in rows if r["condition"] == c], heads)
                            for c in sorted({r["condition"] for r in rows})})


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        result, path = train(), OUT/"model.json"
    elif sys.argv[1:] == ["test"]:
        result, path = evaluate(json.loads(MODEL.read_text())), OUT/"test.json"
    else:
        raise SystemExit("Choose train or test")
    OUT.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["selected"], result.get("validation", result.get("overall")))
