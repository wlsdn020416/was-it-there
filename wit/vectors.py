"""Extract compact scores for the 416px synthetic experiment."""
import json
import sys
import time

import numpy as np
from PIL import Image

from .compare import change_map, change_maps, extract, top_score
from .synthetic import ROOT

RES = 112


def vector(before, after):
    a, b = extract(before, after)
    maps = [change_map(before, after), *change_maps(a, b)]
    values = [top_score(m) for m in maps]
    for m in maps:
        values.extend([float(m.mean()), float(m.std()), float(m.max())])
    return values


def prepare(before, after, H):
    coef = list(H[:6])
    coef[2] *= 416
    coef[5] *= 416
    warped = before.transform(before.size, Image.Transform.AFFINE, coef, Image.Resampling.BILINEAR)
    # Ignore padding at the corners of rotated images.
    def crop(pic):
        return np.asarray(pic.crop((32, 32, 384, 384)).resize(
            (RES, RES), Image.Resampling.BILINEAR))
    return crop(warped), crop(after)


def process(stage):
    count = 930 if stage == "dev" else 270
    started = time.monotonic()
    lines = (ROOT / (stage + ".jsonl")).read_text().splitlines()
    if len(lines) != count:
        raise ValueError("Incomplete alignment file")
    with (ROOT / (stage + "-scores.jsonl")).open("w") as out:
        for i, line in enumerate(lines):
            r = json.loads(line)
            r["x"] = None
            if r["H"] is not None:
                with Image.open(ROOT / r["before"]) as a, Image.open(ROOT / r["after"]) as b:
                    r["x"] = vector(*prepare(a, b, r["H"]))
            print(json.dumps(r, allow_nan=False), file=out, flush=True)
            if (i+1) % 50 == 0:
                print(i+1, round(time.monotonic()-started), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["dev"], ["holdout"]):
        raise SystemExit("Choose dev or holdout")
    process(sys.argv[1])
