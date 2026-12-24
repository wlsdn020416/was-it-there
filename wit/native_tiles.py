"""CarDD를 원본 해상도 조각으로 나눠 추론할 때(SAHI 방식)의 재현율·오탐·시간을 잰다.

python -m wit.native_tiles run SET SHARD SHARDS [LIMIT]   # SET: external, part, clean
python -m wit.native_tiles report
학습·평가용 격리 디렉터리에서 CPU로 실행한다. 이미지와 조각은 저장하지 않는다.
"""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("native_runs")
FLOORS = (.35, .1)
BINS = ("<0.5%", "0.5-1%", "1-3%", ">=3%")
# 전체 사진, 기존 고정 6칸, 원본 640px 조각+전체, 320px 조각(2배 확대)+전체
MODES = {"external": ("full", "fixed6", "native640", "zoom320"),
         "part": ("full", "fixed6", "native640", "zoom320"),
         "clean": ("full", "native640")}


def starts(extent, size, overlap=.2):
    """처음과 끝을 모두 덮고 겹침이 overlap 이상인 시작 위치."""
    if extent <= size:
        return [0]
    count = math.ceil((extent - size) / (size * (1 - overlap))) + 1
    return [round(x) for x in np.linspace(0, extent - size, count)]


def rects(width, height, size):
    return [(x, y, min(x + size, width), min(y + size, height))
            for y in starts(height, size) for x in starts(width, size)]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    inter = w * h
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def merge(hits):
    kept = []
    for hit in sorted(hits, key=lambda h: -h[1]):
        if not any(k[0] == hit[0] and iou(k[2], hit[2]) >= .5 for k in kept):
            kept.append(hit)
    return kept


def match(truth, hits, floor, *, by_class=False):
    """점수순 일대일 대응. truth와 hits는 (종류, ..., 상자)이고 맞힌 정답 번호를 돌려준다."""
    found = set()
    for category, _, box in sorted((h for h in hits if h[1] >= np.float32(floor)), key=lambda h: -h[1]):
        options = [(iou(box, t[1]), i) for i, t in enumerate(truth)
                   if i not in found and (not by_class or t[0] == category)]
        score, index = max(options, default=(0, None))
        if score >= .5:
            found.add(index)
    return found


def predict(run, image, mode):
    width, height = image.size
    if mode == "full":
        areas = [(0, 0, width, height)]
    elif mode == "fixed6":
        from . import kairess
        scale = np.tile(image.size, 2)
        areas = [tuple(np.rint(r * scale).astype(int).tolist()) for _, r in kairess.tiles(image)]
    else:
        areas = [(0, 0, width, height)] + rects(width, height, 640 if mode == "native640" else 320)
    hits = []
    for x, y, r, b in areas:
        for category, score, mask in run(image.crop((x, y, r, b))):
            box = Image.fromarray(mask).getbbox()
            if box:
                hits.append((int(category), float(score),
                             (box[0]+x, box[1]+y, box[2]+x, box[3]+y)))
    return merge(hits), len(areas)


def items(name):
    """(이름, 경로, 정답 [(CarDD 종류, 0~1 상자)])."""
    if name == "external":
        root = Path("outputs/external")
        truth = json.loads((root / "gt_boxes.json").read_text(encoding="utf-8-sig"))
        # B와 C의 반납 사진은 같으므로 B만 쓴다. A는 손상 없는 사진이다.
        for entry in json.loads((root / "results.json").read_text(encoding="utf-8-sig")):
            tag = entry["tag"]
            if entry["cond"] in "AB":
                yield tag, root / f"{tag}-after.jpg", [(None, truth[tag])] if entry["cond"] == "B" else []
    elif name == "part":
        for line in Path("partval/sample.txt").read_text().splitlines():
            path = Path(line)
            rows = []
            label = Path("partval/labels") / (path.stem + ".txt")
            for row in label.read_text().splitlines():
                category, *points = row.split()
                xy = np.array(points, float).reshape(-1, 2)
                rows.append(((1, 2, 0, 3)[int(category)], [*xy.min(0).tolist(), *xy.max(0).tolist()]))
            yield path.name, path, rows
    else:
        for i, line in enumerate(json.loads(Path("../aihub/ext/554/run/sample.json").read_text())["paths"]):
            yield str(i), Path(line), []


def main(name, shard, shards, limit=None):
    from .fp554_tiles import cardd
    run = cardd()
    OUT.mkdir(exist_ok=True)
    target = OUT / f"{name}-{shard}of{shards}{'-smoke' if limit else ''}.jsonl"
    done = {json.loads(line)["id"] for line in target.read_text().splitlines()} if target.exists() else set()
    run(Image.new("RGB", (640, 640)))  # 첫 실행 시간을 측정에서 뺀다
    with target.open("a") as out:
        for i, (key, path, truth) in enumerate(items(name)):
            if limit and i >= limit:
                break
            if i % shards != shard or key in done:
                continue
            with Image.open(path) as source:
                image = source.convert("RGB")
            scale = np.tile(image.size, 2)
            row = dict(id=key, size=image.size, truth=truth, modes={})
            for mode in MODES[name]:
                start = time.perf_counter()
                hits, tiles = predict(run, image, mode)
                row["modes"][mode] = dict(seconds=time.perf_counter() - start, tiles=tiles, hits=[
                    (c, s, (np.array(b) / scale).tolist()) for c, s, b in hits])
            out.write(json.dumps(row) + "\n")
            out.flush()


def summarize(rows, mode, floor):
    result = dict(n=len(rows), tiles=float(np.mean([r["modes"][mode]["tiles"] for r in rows])),
                  seconds_median=float(np.median([r["modes"][mode]["seconds"] for r in rows])))
    sizes, classed = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    candidates = matched = flagged = 0
    for row in rows:
        hits, truth = row["modes"][mode]["hits"], row["truth"]
        count = int(sum(h[1] >= np.float32(floor) for h in hits))
        candidates += count
        flagged += count > 0
        found = match(truth, hits, floor)
        same = match(truth, hits, floor, by_class=True)
        matched += len(found)
        for i, (_, box) in enumerate(truth):
            area = (box[2]-box[0]) * (box[3]-box[1])
            key = BINS[int(np.searchsorted([.005, .01, .03], area, side="right"))]
            for table, hit in ((sizes, i in found), (classed, i in same)):
                table[key][0] += hit
                table[key][1] += 1
    return dict(result, candidates=candidates, unmatched_per_image=(candidates - matched) / len(rows),
                flagged=flagged, recall_any_class=dict(sizes), recall_same_class=dict(classed))


def report(smoke=False):
    summary = {}
    for name, modes in MODES.items():
        rows = [json.loads(line) for path in sorted(OUT.glob(f"{name}-*.jsonl"))
                if path.stem.endswith("-smoke") == smoke for line in path.read_text().splitlines()]
        if not rows:
            continue
        assert len({r["id"] for r in rows}) == len(rows)
        groups = {name: rows}
        if name == "external":
            groups = {"external_damage": [r for r in rows if r["truth"]],
                      "external_clean": [r for r in rows if not r["truth"]]}
        for group, subset in groups.items():
            if subset:
                summary[group] = {m: {str(f): summarize(subset, m, f) for f in FLOORS} for m in modes}
    return summary


if __name__ == "__main__":
    if sys.argv[1] == "report":
        data = report("--smoke" in sys.argv)
        Path("native_tiles.json").write_text(json.dumps(data, indent=1) + "\n")
        print(json.dumps(data))
    else:
        main(sys.argv[2], *map(int, sys.argv[3:]))
