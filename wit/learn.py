"""Fit on train, select on validation, then evaluate a frozen model."""
import json
import sys

import numpy as np

from .features import REVISION
from .synthetic import ROOT
from .vectors import RES

BASE = ["ssim", "dinov2", "patchcore"]
HEADS = {"dino_head": [1, 6, 7, 8], "fusion_head": list(range(12))}


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def fit(x, y, columns):
    # L2-regularized logistic regression. Bias is unpenalized.
    z = np.log1p(10000 * x[:, columns])
    mean = z.mean(axis=0)
    scale = np.maximum(z.std(axis=0), 1e-6)
    design = np.column_stack(((z - mean) / scale, np.ones(len(y))))
    weights = np.zeros(design.shape[1])
    penalty = np.eye(len(weights))
    penalty[-1, -1] = 0
    for _ in range(50):
        p = sigmoid(design @ weights)
        grad = design.T @ (p - y) + penalty @ weights
        if np.max(abs(grad)) < 1e-7:
            break
        hessian = (design.T * (p * (1 - p))) @ design + penalty
        weights -= np.linalg.solve(hessian, grad)
    else:
        raise RuntimeError("Logistic regression did not converge")
    return dict(columns=columns, mean=mean.tolist(), scale=scale.tolist(),
                weights=weights.tolist())


def predict(head, x):
    if "baseline" in head:
        return x[:, head["baseline"]]
    z = np.log1p(10000 * x[:, head["columns"]])
    w = np.array(head["weights"])
    return sigmoid(((z - head["mean"]) / head["scale"]) @ w[:-1] + w[-1])


def metrics(y, predicted):
    tp = int(sum(y & predicted))
    fp = int(sum(~y & predicted))
    fn = int(sum(y & ~predicted))
    tn = len(y) - tp - fp - fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn))


def threshold(y, scores):
    def rank(t):
        m = metrics(y, scores >= t)
        return m["f1"], m["precision"], t
    return float(max(np.unique(scores), key=rank))


def read(stage):
    path = ROOT / (stage + "-scores.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {"train": 75, "val": 18} if stage == "dev" else {"test": 27}
    if len(rows) != 10 * sum(expected.values()) or len({r["after"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate data")
    seen = set()
    for part, count in expected.items():
        subset = [r for r in rows if r["part"] == part]
        ids = {r["source_id"] for r in subset}
        if (len(ids) != count or seen & ids or len(subset) != 10 * count
                or any((r["split"] == "holdout") != (stage == "holdout") for r in subset)):
            raise ValueError("Invalid source split")
        seen.update(ids)
    return rows


def arrays(rows):
    ok = [r for r in rows if r["x"] is not None]
    return np.array([r["x"] for r in ok]), np.array([r["label"] == "scratch" for r in ok], dtype=bool)


def report(rows, heads):
    x, y = arrays(rows)
    scores = {name: metrics(y, predict(head, x) >= head["threshold"])
              for name, head in heads.items()}
    return dict(total=len(rows), accepted=len(y),
                deferred_positive=sum(r["x"] is None and r["label"] == "scratch" for r in rows),
                scores=scores)


def train():
    rows = read("dev")
    train_rows = [r for r in rows if r["part"] == "train"]
    val = [r for r in rows if r["part"] == "val"]
    x, y = arrays(train_rows)
    vx, vy = arrays(val)
    heads = {name: dict(baseline=i) for i, name in enumerate(BASE)}
    heads.update({name: fit(x, y, cols) for name, cols in HEADS.items()})
    for head in heads.values():
        head["threshold"] = threshold(vy, predict(head, vx))
    validation = report(val, heads)
    selected = max(heads, key=lambda name: validation["scores"][name]["f1"])
    return dict(resolution=RES, revision=REVISION, selected=selected, heads=heads,
                train=report(train_rows, heads), validation=validation,
                dev_sources=sorted({r["source_id"] for r in rows}))


def interval(rows, heads, trained, baseline):
    """Percentile interval for F1 difference, holding thresholds fixed."""
    groups = sorted({r["source_id"] for r in rows})
    counts = []
    for key in groups:
        x, y = arrays([r for r in rows if r["source_id"] == key])
        record = []
        for name in (trained, baseline):
            head = heads[name]
            positive = predict(head, x) >= head["threshold"] if len(y) else y
            record.append([2 * np.sum(y & positive), np.sum(y) + np.sum(positive)])
        counts.append(record)
    rng = np.random.default_rng(42)
    sample = rng.integers(len(groups), size=(5000, len(groups)))
    totals = np.array(counts)[sample].sum(axis=1)
    f1 = totals[:, :, 0] / np.maximum(1, totals[:, :, 1])
    return np.quantile(f1[:, 0] - f1[:, 1], [.025, .975]).tolist()


def evaluate(model):
    rows = read("holdout")
    if set(model["dev_sources"]) & {r["source_id"] for r in rows}:
        raise ValueError("Test source leakage")
    heads = model["heads"]

    val = model["validation"]["scores"]
    best_base = max(BASE, key=lambda k: val[k]["f1"])
    best_head = max(HEADS, key=lambda k: val[k]["f1"])
    comparison = dict(trained=best_head, baseline=best_base,
                      delta_f1_interval=interval(rows, heads, best_head, best_base))
    return dict(selected=model["selected"], overall=report(rows, heads), comparison=comparison,
                conditions={c: report([r for r in rows if r["condition"] == c], heads)
                            for c in sorted({r["condition"] for r in rows})})


if __name__ == "__main__":
    model_path = ROOT / "model.json"
    if sys.argv[1:] == ["train"]:
        result, target = train(), model_path
    elif sys.argv[1:] == ["test"]:
        result, target = evaluate(json.loads(model_path.read_text())), ROOT / "test.json"
    else:
        raise SystemExit("Choose train or test")
    target.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["selected"], result.get("overall", result.get("validation")))
