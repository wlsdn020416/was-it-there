"""Local CPU benchmark. Never import code from the downloaded repository."""

import io
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from . import benchmark, damage

ROOT = Path("outputs/kairess")
NAMES = ("Scratch_0", "Seperated_1", "Crushed_2", "Breakage_3")
SIDE = 256


def components(prob):
    labels, count = ndimage.label(prob > 0.5, structure=np.ones((3, 3)))
    if count:
        ids = np.arange(1, count + 1)
        scores = ndimage.mean(prob, labels, ids)
        for i in np.argsort(-scores, kind="stable"):
            yield float(scores[i]), labels == ids[i]


def unet():
    import torch
    import segmentation_models_pytorch as smp

    # oneDNN falls back to very slow convolutions on this pre-AVX2 CPU.
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(4)
    models = []
    for name in NAMES:
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None, classes=2)
        state = torch.load(
            ROOT / f"damage-{name}.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state, strict=True)
        models.append(model.eval())
        del state

    @torch.inference_mode()
    def run(image):
        resized = image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255).permute(
            2, 0, 1
        )[None]
        hits = []
        for index, model in enumerate(models):
            prob = model(x).softmax(1)[0, 1].numpy()
            hits.extend(
                ((1, 2, 0, 3)[index], score, mask) for score, mask in components(prob)
            )
        return hits

    return run


def cardd():
    runner = damage.session()
    return lambda image: list(damage.segment(image, runner))


def bounds(mask):
    return np.array(Image.fromarray(mask).getbbox()) / np.tile(mask.shape[::-1], 2)


def public(run, limit=None):
    totals = np.zeros((2, 3), int)
    times = []
    with benchmark.dataset() as archive:
        data = json.loads(archive.read("_annotations.coco.json"))
        for rec in data["images"][:limit]:
            image = Image.open(io.BytesIO(archive.read(rec["file_name"]))).convert(
                "RGB"
            )
            if not times:
                run(image)
            start = perf_counter()
            hits = run(image)
            times.append((perf_counter() - start) * 1000)
            if len(times) % 20 == 0:
                print(len(times), np.median(times), flush=True)
            for k in range(2):
                truth = []
                for ann in data["annotations"]:
                    if ann["image_id"] == rec["id"] and ann["category_id"] == k:
                        x, y, w, h = ann["bbox"]
                        truth.append(np.array([x, y, x + w, y + h]))
                pred = [bounds(m) * benchmark.SIZE for c, _, m in hits if c == k]
                totals[k] += benchmark.counts(truth, pred)
    return dict(
        counts=totals.tolist(), n=len(times), ms=np.percentile(times, [50, 90]).tolist()
    )


def street(run, folder):
    rows = []
    for n in (1831, 1835, 1841, 1843):
        path = Path("outputs/patch")
        mask = Image.open(path / f"{n}-mask.png").copy()
        matrix = json.loads((path / f"{n}.json").read_text())["alignment"][
            "after_to_before"
        ]
        with Image.open(folder / f"IMG_{n + 1}.jpeg") as im:
            after = ImageOps.exif_transpose(im).convert("RGB")
        hits = run(after)
        for c, score, m in hits:
            vehicle = np.asarray(
                mask.resize(m.shape[::-1], Image.Resampling.NEAREST), bool
            )
            inside = np.count_nonzero(m & vehicle) >= m.sum() * 0.5
            rows.append(
                dict(
                    pair=n,
                    category=int(c),
                    score=float(score),
                    box=bounds(m).tolist(),
                    inside=bool(inside),
                    matrix=matrix,
                    pixels=int(m.sum()),
                )
            )
    return rows


def experiment(name, folder, *, speed=False):
    import psutil

    process = psutil.Process()
    run = {"unet": unet, "cardd": cardd}[name]()
    result = public(run, 12 if speed else None)
    result["peak_mib"] = process.memory_info().peak_wset / 2**20
    print(result, flush=True)
    if speed:
        (ROOT / f"{name}-speed.json").write_text(json.dumps(result))
        return
    result["street"] = street(run, folder)
    print(
        "all/on vehicle",
        len(result["street"]),
        sum(r["inside"] for r in result["street"]),
    )
    (ROOT / f"{name}.json").write_text(json.dumps(result))


def crop_test(folder):
    # This image was cropped from IMG_1836; project its cached silhouette too.
    base = Image.open("outputs/patch/1835-mask.png")
    mask = base.crop((0, round(205 / 800 * 416), 416, round(655 / 800 * 416)))
    image = Image.open(folder / "shot-right-after.jpg").convert("RGB")
    s = 0.9453928870815033
    matrix = [[s, 0, 0.00761129621508827], [0, s, 0.03081908680472678]]
    output = {}
    for name, loader in (("cardd", cardd), ("unet", unet)):
        hits = []
        for c, score, m in loader()(image):
            vehicle = np.asarray(
                mask.resize(m.shape[::-1], Image.Resampling.NEAREST), bool
            )
            if np.count_nonzero(m & vehicle) >= m.sum() * 0.5:
                hits.append(
                    dict(
                        pair=1835,
                        category=int(c),
                        score=float(score),
                        box=bounds(m).tolist(),
                        matrix=matrix,
                        crop=True,
                    )
                )
        output[name] = hits
        print(name, len(hits))
    (ROOT / "crop.json").write_text(json.dumps(output))


def combine(folder):
    from . import pair_model as pm

    params = json.loads((pm.ROOT / "model.json").read_text())
    rows = [
        json.loads(line)
        for line in (pm.ROOT / "features.jsonl").read_text().splitlines()
    ]
    heads = {}
    for f in set(pm.FOLDS.values()):
        train = [r for r in rows if r["kind"] != "hit" and r["fold"] != f]
        heads[f] = pm.learn.fit(
            np.array([r["x"] for r in train]),
            np.array([r["pos"] for r in train]),
            params["head"]["columns"],
        )
    for name, extra in json.loads((ROOT / "crop.json").read_text()).items():
        raw = json.loads((ROOT / f"{name}.json").read_text())["street"]
        hits = [r for r in raw if r["inside"]] + extra
        for hit in hits:
            n = hit["pair"]
            if hit.get("crop"):
                photos = [
                    Image.open(folder / f"shot-right-{tag}.jpg").convert("RGB")
                    for tag in ("before", "after")
                ]
            else:
                photos = [
                    Image.open(f"outputs/patch/{n}-{tag}.png").copy()
                    for tag in ("before", "after")
                ]
            model = dict(params, head=heads[pm.FOLDS[n]])
            hit["detection_score"] = hit.pop("score")
            try:
                hit.update(pm.classify(model, *photos, hit["box"], hit["matrix"]))
            except ValueError as exc:
                if str(exc) != "Patch outside image":
                    raise
                hit["changed"] = None
        for group in (False, True):
            part = [h for h in hits if bool(h.get("crop")) == group]
            print(
                name,
                group,
                len(part),
                sum(h["changed"] is True for h in part),
                sum(h["changed"] is None for h in part),
            )
        (ROOT / f"{name}-pairs.json").write_text(json.dumps(hits))


def tiles(image):
    # Fixed bounds for standardized side views. The GT is never used to crop.
    for top in (0.2, 0.45):
        for left in (0, 0.3, 0.6):
            rect = np.array([left, top, left + 0.4, top + 0.4])
            pixels = np.rint(rect * np.tile(image.size, 2)).astype(int)
            yield image.crop(tuple(pixels)), pixels / np.tile(image.size, 2)


def detect(run, image):
    result = {}
    for mode, views in [
        ("full", [(image, np.array([0, 0, 1, 1]))]),
        ("tiles", tiles(image)),
    ]:
        hits = []
        for view, rect in views:
            for c, score, m in run(view):
                box = np.tile(rect[:2], 2) + bounds(m) * np.tile(rect[2:] - rect[:2], 2)
                hits.append(dict(box=box.tolist(), category=int(c), score=float(score)))
        kept = []
        for h in sorted(hits, key=lambda item: -item["score"]):
            if mode == "tiles" and any(
                k["category"] == h["category"]
                and benchmark.iou(np.array(k["box"]), np.array(h["box"])) >= 0.5
                for k in kept
            ):
                continue
            kept.append(h)
        result[mode] = kept
    return result


def external(name, run=None):
    import hashlib

    path = Path("outputs/external")
    gt = json.loads((path / "gt_boxes.json").read_text(encoding="utf-8-sig"))
    cases = json.loads((path / "results.json").read_text(encoding="utf-8-sig"))
    if run is None:
        run = {"unet": unet, "cardd": cardd}[name]()
    cache = {}
    results = []
    for entry in cases:
        tag = entry["tag"]
        raw = (path / f"{tag}-after.jpg").read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        if key not in cache:
            start = perf_counter()
            cache[key] = detect(run, Image.open(io.BytesIO(raw)).convert("RGB"))
            print(name, len(cache), round(perf_counter() - start, 2), flush=True)
        results.append(
            dict(
                tag=tag,
                condition=entry["cond"],
                truth=gt[tag],
                label=entry["label"],
                digest=key,
                **cache[key],
            )
        )
        (ROOT / f"{name}-external.json").write_text(json.dumps(results))
    summarize(results)


def summarize(results, modes=("full", "tiles")):
    for mode in modes:
        for cond in "ABC":
            hits = loose = total = flagged = correct = 0
            for row in results:
                if row["condition"] != cond:
                    continue
                truth = np.array(row["truth"])
                boxes = [np.array(h["box"]) for h in row[mode]]
                total += len(boxes)
                flagged += bool(boxes)
                if cond != "A":
                    category = {"dent": 0, "scratch": 1}[row["label"]]
                    correct += any(
                        h["category"] == category and benchmark.iou(box, truth) >= 0.5
                        for box, h in zip(boxes, row[mode], strict=True)
                    )
                    hits += any(benchmark.iou(box, truth) >= 0.5 for box in boxes)
                    loose += any(
                        np.all((box[:2] + box[2:]) / 2 >= truth[:2])
                        and np.all((box[:2] + box[2:]) / 2 <= truth[2:])
                        for box in boxes
                    )
            print(mode, cond, hits, loose, total, flagged, correct)


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    if mode == "speed":
        experiment(folder, None, speed=True)
    elif mode == "external":
        external(folder)
    elif mode == "crop":
        crop_test(Path(folder))
    elif mode == "combine":
        combine(Path(folder))
    else:
        experiment(mode, Path(folder))
