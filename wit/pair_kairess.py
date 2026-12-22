"""Compare frozen damage encoders with the report 18 classifier on identical crops."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import pair_model as pm
from . import learn

ROOT = Path("outputs/pair-kairess")
WEIGHTS = Path("outputs/kairess")
NAMES = ("Scratch_0", "Crushed_2")


def encoder(name):
    import torch
    from torchvision.models import resnet34

    net = resnet34(weights=None)
    net.fc = torch.nn.Identity()
    state = torch.load(
        WEIGHTS / f"damage-{name}.pt", map_location="cpu", weights_only=True
    )
    net.load_state_dict(
        {
            k.removeprefix("encoder."): v
            for k, v in state.items()
            if k.startswith("encoder.")
        },
        strict=True,
    )
    return net.requires_grad_(False).eval()


def pooled(net, x):
    import torch.nn.functional as F

    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    middle = net.layer2(net.layer1(x))
    last = net.layer4(net.layer3(middle))
    return np.concatenate(
        [F.adaptive_avg_pool2d(z, 2).flatten(1).numpy() for z in (middle, last)], axis=1
    )


def encode(pairs, tag):
    import torch

    torch.set_num_threads(4)
    torch.backends.mkldnn.enabled = False
    unique = {}
    indices = []
    for pair in pairs:
        idx = []
        for image in pair:
            arr = np.asarray(image.resize((256, 256), Image.Resampling.BILINEAR))
            key = hashlib.sha256(arr.tobytes()).digest()
            if key not in unique:
                unique[key] = len(unique), arr
            idx.append(unique[key][0])
        indices.append(idx)
    images = np.stack([arr for _, arr in unique.values()])
    print(tag, len(indices), len(images), flush=True)
    for name in NAMES:
        path = ROOT / f"{tag}-{name}.npz"
        keys = np.array(list(unique), dtype="S32")
        if path.exists():
            with np.load(path) as prior:
                if np.array_equal(prior["keys"], keys) and np.array_equal(
                    prior["indices"], indices
                ):
                    continue
        net = encoder(name)
        out = []
        with torch.inference_mode():
            for start in range(0, len(images), 4):
                x = (
                    torch.from_numpy(images[start : start + 4])
                    .float()
                    .unsqueeze(1)
                    .expand(-1, 3, -1, -1)
                    .contiguous()
                    / 255
                )
                out.append(pooled(net, x))
                if start % 100 == 0:
                    print(name, start, flush=True)
        np.savez(path, keys=keys, indices=indices, pooled=np.concatenate(out))


def rows18():
    return [
        json.loads(line)
        for line in (pm.ROOT / "features.jsonl").read_text().splitlines()
    ]


def source(folder):
    for r, sample in zip(rows18(), pm.samples(folder), strict=True):
        key, fold, kind, pos, pair, expected = sample
        if (key, fold, kind, pos) != (r["key"], r["fold"], r["kind"], r["pos"]):
            raise ValueError("Report 18 feature order changed")
        if expected is not None and not np.isclose(expected, r["x"][12]):
            raise ValueError("SSIM mismatch")
        yield pair


def changes(pair):
    """Cosine distance, average absolute change and individual activation means."""
    a, b = pair[:, 0].astype(float), pair[:, 1].astype(float)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = 1 - (a * b).sum(1) / np.maximum(norms, 1e-12)
    return np.column_stack((cos.clip(0, 2), abs(b - a).mean(1), a.mean(1), b.mean(1)))


def inputs(base, tag):
    common = base[:, [0, 3, 4, 5, 12, 13, 14, 15, 16]]
    stats = []
    differences = []
    for name in NAMES:
        with np.load(ROOT / f"{tag}-{name}.npz") as data:
            pair = data["pooled"][data["indices"]]
        stages = np.split(pair, [128 * 4], axis=2)
        stats.append(np.hstack([changes(stage) for stage in stages]))
        for stage in stages:
            avg = stage.reshape(len(pair), 2, -1, 4).mean(3)
            differences.append(abs(avg[:, 1] - avg[:, 0]))
    return dict(
        ssim=base[:, 12:13],
        dino=base,
        scratch=np.hstack([common, stats[0]]),
        kairess=np.hstack([common, *stats]),
        both=np.hstack([base, *stats]),
        twin=np.hstack(differences),
    )


def twin_fit(x, y):
    import torch

    torch.manual_seed(20)
    torch.set_num_threads(2)
    scale = np.maximum(x.std(0), 1e-5)
    mean = x.mean(0)
    z = torch.tensor((x - mean) / scale, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    head = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 16), torch.nn.ReLU(), torch.nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            head(z).flatten(), target
        )
        loss.backward()
        opt.step()
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        params=[p.detach().tolist() for p in head.parameters()],
    )


def fit(name, x, y):
    if name == "ssim":
        return {"baseline": 0}
    if name == "twin":
        return twin_fit(x, y)
    return learn.fit(x, y, list(range(x.shape[1])))


def predict(name, head, x):
    if name != "twin":
        return learn.predict(head, x)
    w, b, v, c = map(np.asarray, head["params"])
    z = (x - head["mean"]) / head["scale"]
    return learn.sigmoid((np.maximum(0, z @ w.T + b) @ v.T + c).ravel())


def train():
    rows = rows18()
    kinds = np.array([r["kind"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    y = np.array([r["pos"] for r in rows])
    positive = (folds >= 0) & y
    negative = (folds >= 0) & ~y & (kinds != "carvana")
    hit = kinds == "hit"
    if (sum(positive), sum(negative), sum(hit), len(rows)) != (80, 161, 1, 494):
        raise ValueError("Expected report 18 sample set")
    models = {}
    results = {}
    for name, x in inputs(np.array([r["x"] for r in rows]), "dev").items():
        score = np.zeros(len(rows))
        thresholds = np.zeros(len(rows))
        for f in range(3):
            test = folds == f
            train_mask = ~test & ~hit
            head = fit(name, x[train_mask], y[train_mask])
            pred = predict(name, head, x)
            score[test] = pred[test]
            thresholds[test] = pm.cutoff(pred[positive & train_mask])
        threshold = pm.cutoff(score[positive])
        models[name] = dict(head=fit(name, x[~hit], y[~hit]), threshold=threshold)
        record = dict(threshold=threshold, hit=float(score[hit].item()))
        for mode, t in [("pooled", threshold), ("fold", thresholds)]:
            hidden = score < t
            record[mode] = dict(
                miss=int(sum(hidden & positive)),
                hide=int(sum(hidden & negative)),
                carvana=int(sum(hidden & (kinds == "carvana"))),
                per_fold=[int(sum(hidden & negative & (folds == i))) for i in range(3)],
            )
        results[name] = record
        print(name, record, flush=True)
    old = json.loads((pm.ROOT / "model.json").read_text())
    if not np.isclose(models["dino"]["threshold"], old["threshold"]) or not np.allclose(
        models["dino"]["head"]["weights"], old["head"]["weights"]
    ):
        raise ValueError("Report 18 model mismatch")
    (ROOT / "cv.json").write_text(json.dumps(results))
    (ROOT / "models.json").write_text(json.dumps(models))


def external_pairs(cases, boxes, folder):
    for case in cases:
        tag = case["tag"]
        before, after = [
            Image.open(folder / f"{tag}-{part}.jpg").convert("RGB")
            for part in ("before", "after")
        ]
        w, h = after.size
        ox = (w - int(0.96 * w)) // 2 + 15
        oy = (h - int(0.96 * h)) // 2 + 8
        matrix = [[1 / 0.96, 0, -ox / (0.96 * w)], [0, 1 / 0.96, -oy / (0.96 * h)]]
        yield pm.crops(
            before.resize((416, 416)), after.resize((416, 416)), boxes[tag], matrix
        )


def external():
    models = json.loads((ROOT / "models.json").read_text())
    folder = Path("outputs/external")
    cases, boxes = [
        json.loads((folder / f"{name}.json").read_text(encoding="utf-8-sig"))
        for name in ("results", "gt_boxes")
    ]
    pairs = list(external_pairs(cases, boxes, folder))
    encode(pairs, "external")
    data = inputs(np.array([pm.features(*pair) for pair in pairs]), "external")
    cond = np.array([case["cond"] for case in cases])
    scores = {}
    for name, model in models.items():
        pred = predict(name, model["head"], data[name])
        changed = pred >= model["threshold"]
        scores[name] = dict(
            zip([case["tag"] for case in cases], pred.tolist(), strict=True)
        )
        print(
            name,
            [int(sum(changed & (cond == c))) for c in "ABC"],
            np.round(pred[(cond == "B") & ~changed], 4),
        )
    (ROOT / "external.json").write_text(json.dumps(scores))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    if sys.argv[1] == "external":
        external()
    else:
        if sys.argv[1] != "--cached":
            encode(source(Path(sys.argv[1])), "dev")
        train()
