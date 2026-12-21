"""Local, offline review gallery and mask metrics."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .localize import render
from .location_data import ROOT


def iou(pred, truth):
    union = int((pred | truth).sum())
    return float((pred & truth).sum()/union) if union else None


def summary(rows):
    ok = [r for r in rows if r["decision"] != "deferred"]
    pos = [r for r in ok if r["label"] == "scratch"]
    neg = [r for r in ok if r["label"] == "control"]
    scores = [r["iou"] for r in pos]
    return dict(total=len(rows), deferred=len(rows)-len(ok), positives=len(pos),
                mean_iou=float(np.mean(scores)) if scores else None,
                median_iou=float(np.median(scores)) if scores else None,
                hits50=sum(v >= .5 for v in scores), empty=sum(not r["pixels"] for r in pos),
                controls=len(neg), false_marks=sum(bool(r["pixels"]) for r in neg),
                false_pixels=sum(r["pixels"] for r in neg))


def gallery(folder, rows):
    data = json.dumps(rows, allow_nan=False)
    (folder/"results.json").write_text(data)
    template = Path(__file__).with_name("location.html").read_text(encoding="utf8")
    (folder/"index.html").write_text(template.replace("/*DATA*/", data), encoding="utf8")


def main():
    cases = json.loads((ROOT/"classified.json").read_text())
    out = ROOT/"review"
    rows = []
    for i, case in enumerate(cases):
        dst = out/str(i)
        with Image.open(ROOT/case["before"]) as a, Image.open(ROOT/case["after"]) as b:
            row = render(dst, a, b, case["H"], case["result"])
        row.update(folder=str(i), source=case["source_id"], condition=case["condition"],
                   label=case["label"], iou=None)
        if case["label"] == "scratch":
            path = ROOT/str(row["source"])/(row["condition"]+"_mask.png")
            with Image.open(path) as target:
                target.save(dst/"truth.png")
                if case["H"] is not None:
                    with Image.open(dst/"mask.png") as pred:
                        row["iou"] = iou(np.asarray(pred), np.asarray(target))
        rows.append(row)
    report = dict(overall=summary(rows), sources=sorted({r["source"] for r in rows}),
                  conditions={c: summary([r for r in rows if r["condition"] == c])
                              for c in sorted({r["condition"] for r in rows})})
    (out/"summary.json").write_text(json.dumps(report, indent=2))
    gallery(out, rows)
    print(report["overall"])


if __name__ == "__main__":
    main()
