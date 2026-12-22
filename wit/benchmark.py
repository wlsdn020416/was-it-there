"""Reproducible external detection and alignment checks. Run from repo root."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageEnhance

from .damage import segment, session

URL = ("https://huggingface.co/datasets/JijoJS/car-damage-new1/resolve/"
       "822ba322a726972cbe5be501bf15fb603d793eb3/data/test.zip")
SHA = "7c139e44ace587fbe5d6223190a21f2f2c0d1f57ed2e1d9e29082818a920d3d9"
SIZE = 416


def iou(a, b):
    w, h = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return w*h / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - w*h)


def counts(truth, predictions):
    remaining = list(truth)
    hits = 0
    for box in predictions:
        if not remaining:
            break
        scores = [iou(box, target) for target in remaining]
        if max(scores) >= .5:
            remaining.pop(int(np.argmax(scores)))
            hits += 1
    return np.array([hits, len(predictions) - hits, len(remaining)])


def evaluate(image, annotations):
    boxes = [[], []]
    for category, _, mask in segment(image, session()):
        if category < 2:
            y, x = np.nonzero(mask)
            boxes[category].append(np.array([x.min(), y.min(), x.max()+1, y.max()+1]))
    targets = [[], []]
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        targets[ann["category_id"]].append(np.array([x, y, x+w, y+h]))
    return np.stack([counts(t, p) for t, p in zip(targets, boxes)])


def variants(image):
    identity = (1, 0, 0, 0, 1, 0)
    yield "original", image, identity
    for factor in (.6, 1.4):
        yield f"brightness{factor}", ImageEnhance.Brightness(image).enhance(factor), identity
    for angle, scale, dx in [(0, 1, 24), (0, 1.15, 0), (5, 1, 0), (10, 1, 0), (15, 1, 0)]:
        a, b = np.cos(np.radians(angle))/scale, np.sin(np.radians(angle))/scale
        c = SIZE / 2
        matrix = (a, -b, c*(1-a+b)+dx, b, a, c*(1-a-b))
        yield f"rot{angle}_zoom{scale}_dx{dx}", image.transform(
            image.size, Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR), matrix


def alignment(image):
    cases = list(variants(image))
    raw = b"".join(pic.convert("L").tobytes() for _, pic, _ in cases)
    script = """
    const {align}=require('./web/legacy/auto.js'), data=require('fs').readFileSync(0);
    const size=416, n=size*size;
    for(let i=0;i<data.length;i+=n){
      const r=align(data.subarray(0,n),data.subarray(i,i+n),size,size);
      console.log(JSON.stringify(r.ok?r.H:null));
    }"""
    lines = subprocess.check_output(["node", "-e", script], input=raw).splitlines()
    points = np.array([[x, y, 1] for x in (.2,.5,.8) for y in (.2,.5,.8)])
    errors = {}
    for (name, _, matrix), line in zip(cases, lines, strict=True):
        H = json.loads(line)
        errors[name] = None
        if H:
            estimate = np.array(H[:6]).reshape(2, 3)
            estimate[:, 2] *= SIZE
            delta = points @ (estimate - np.reshape(matrix, (2, 3))).T
            errors[name] = float(np.linalg.norm(delta, axis=1).max())
    return errors


def dataset():
    path = Path("outputs/test-jijo.zip")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected dataset SHA256")
    if not path.exists():
        path.write_bytes(raw)
    return ZipFile(io.BytesIO(raw))


def main():
    totals = np.zeros((2, 3), dtype=int)
    rows = {}
    with dataset() as archive:
        data = json.loads(archive.read("_annotations.coco.json"))
        for record in data["images"]:
            image = Image.open(io.BytesIO(archive.read(record["file_name"]))).convert("RGB")
            assert image.size == (SIZE, SIZE)
            key = record["id"]
            totals += evaluate(image, [a for a in data["annotations"] if a["image_id"] == key])
            rows[key] = alignment(image)
    summary = {}
    for name in next(iter(rows.values())):
        values = [r[name] for r in rows.values() if r[name] is not None]
        summary[name] = dict(accepted=len(values), within3=sum(v <= 3 for v in values))
    result = dict(images=len(rows), dent=totals[0].tolist(), scratch=totals[1].tolist(),
                  alignment=summary)
    print(json.dumps(result, indent=2))
    Path("outputs/benchmark.json").write_text(json.dumps(dict(**result, errors=rows), indent=2))


if __name__ == "__main__":
    main()
