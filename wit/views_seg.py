"""v0.13: automatic vehicle masks for background removal and a comparability gate."""
import json

import numpy as np
from PIL import Image

from .classify import aligned_score
from .groups import align
from .light import MODEL
from .segment import car_mask, cut_out
from .view_data import IDS, ROOT
from .views import silhouette

GATE = 0.9  # fixed before the run: minimum aligned silhouette IoU of the automatic masks
SYSTEMS = ("raw", "raw+gate", "cut+gate")
OUT = ROOT/"seg"


def pairs():
    yield "identity", "real", 5
    yield "background", "swapped", 5
    for view in (4, 6):
        yield "view", "real", view
        yield "both", "swapped", view


def iou(a, b):
    return float(np.sum(a & b)/np.sum(a | b))


def segment(key):
    """Auto masks and cut-outs for every frame of one vehicle; returns per-frame quality."""
    folder = (ROOT/key).resolve()
    quality = []
    for v in (4, 5, 6):
        truth = np.asarray(Image.open(folder/f"{v}-mask.png")) > 0
        for typ in ("real", "swapped"):
            with Image.open(folder/f"{v}-{typ}.png") as pic:
                image = pic.convert("RGB")
            mask = car_mask(image)
            found = mask is not None
            mask = mask if found else np.zeros(truth.shape, bool)
            Image.fromarray(mask.astype(np.uint8)*255).save(folder/f"{v}-auto-{typ}.png")
            cut_out(image, mask).save(folder/f"{v}-cut-{typ}.png")
            quality.append(dict(vehicle=key, view=v, input=typ, found=found,
                                iou=iou(mask, truth) if found else 0.0))
    return quality


def gated(H, before_mask, after_mask):
    """Silhouette IoU of the automatic masks, and whether the pair may be compared."""
    if H is None:
        return None, False
    with Image.open(before_mask) as a, Image.open(after_mask) as b:
        if not np.asarray(a).any() or not np.asarray(b).any():
            return 0.0, False
        overlap = silhouette(a.convert("L"), b.convert("L"), H)
    return overlap, overlap >= GATE


def evaluate(model, key):
    folder = (ROOT/key).resolve()
    rows = []
    for mode, typ, v in pairs():
        masks = folder/"5-auto-real.png", folder/f"{v}-auto-{typ}.png"
        raw = folder/"5-real.png", folder/f"{v}-{typ}.png"
        cut = folder/"5-cut-real.png", folder/f"{v}-cut-{typ}.png"
        H, = align([dict(before=raw[0], after=raw[1])])
        overlap, ok = gated(H, *masks)
        result = aligned_score(model, *raw, H)
        rows.append(dict(vehicle=key, condition=mode, view=v, system="raw", H=H,
                         gate_iou=overlap, **result))
        rows.append(dict(vehicle=key, condition=mode, view=v, system="raw+gate", H=H,
                         gate_iou=overlap, **(result if ok else {"decision": "deferred"})))
        Hc, = align([dict(before=cut[0], after=cut[1])])
        overlap, ok = gated(Hc, *masks)
        result = aligned_score(model, *cut, Hc) if ok else {"decision": "deferred"}
        rows.append(dict(vehicle=key, condition=mode, view=v, system="cut+gate", H=Hc,
                         gate_iou=overlap, **result))
    return rows


def summarize(rows, quality):
    table = {}
    for system in SYSTEMS:
        for mode in ("identity", "background", "view", "both"):
            group = [r for r in rows if r["system"] == system and r["condition"] == mode]
            if not group:
                continue
            count = {d: sum(r["decision"] == d for r in group)
                     for d in ("deferred", "change", "control")}
            table.setdefault(system, {})[mode] = dict(total=len(group), **count)
    scores = [q["iou"] for q in quality]
    return dict(gate=GATE, segmentation=dict(
        frames=len(quality), missing=sum(not q["found"] for q in quality),
        mean_iou=float(np.mean(scores)) if scores else None,
        min_iou=float(np.min(scores)) if scores else None,
        by_input={t: float(np.mean([q["iou"] for q in quality if q["input"] == t]))
                  for t in sorted({q["input"] for q in quality})}),
        results=table)


def main():
    if not (ROOT/"rows.json").exists():
        raise SystemExit("Run python -m wit.views first")
    model = json.loads(MODEL.read_text())
    OUT.mkdir(exist_ok=True)
    rows, quality = [], []
    for key in IDS:
        quality += segment(key)
        rows += evaluate(model, key)
        print(key, flush=True)
    (OUT/"quality.json").write_text(json.dumps(quality, indent=2))
    (OUT/"rows.json").write_text(json.dumps(rows, indent=2))
    report = summarize(rows, quality)
    (OUT/"summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
