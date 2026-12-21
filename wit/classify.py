"""Apply frozen Track B heads to a pair of 416px square benchmark images."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .features import REVISION
from .groups import align
from .learn import predict
from .vectors import RES, prepare, vector


def classify(model, before, after):
    if model["revision"] != REVISION or model["resolution"] != RES:
        raise ValueError("Model and feature configuration do not match")
    H, = align([{"before": before.resolve(), "after": after.resolve()}])
    return aligned_score(model, before, after, H)


def aligned_score(model, before, after, H):
    if H is None:
        return {"decision": "deferred"}
    with Image.open(before) as a, Image.open(after) as b:
        pair = prepare(a.convert("RGB"), b.convert("RGB"), H)
    values = vector(*pair)
    if model.get("features") == "light-v1":
        from .light import extra
        values += extra(*pair)
    x = np.array([values])
    name = model["selected"]
    head = model["heads"][name]
    score = float(predict(head, x)[0])
    return dict(method=name, score=score, threshold=head["threshold"],
                decision="change" if score >= head["threshold"] else "control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--model", type=Path, default=Path("experiments/v09/model.json"))
    args = parser.parse_args()
    print(json.dumps(classify(json.loads(args.model.read_text()), args.before, args.after)))
