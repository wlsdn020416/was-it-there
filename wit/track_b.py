"""Track B development smoke test with known geometry."""
import json

import numpy as np
from PIL import Image

from .compare import SIDE, change_map, change_maps, extract, top_score
from .synthetic import ROOT


def resize(pic):
    return np.asarray(pic.resize((SIDE, SIDE), Image.Resampling.BILINEAR))


def main():
    rows = json.loads((ROOT / "manifest.json").read_text())["pairs"]
    ids = sorted({r["source_id"] for r in rows if r["split"] == "dev"})[:3]
    results = []
    for r in rows:
        if r["split"] != "dev" or r["source_id"] not in ids:
            continue
        with Image.open(ROOT / r["before"]) as src:
            before = resize(src.transform(src.size, Image.Transform.AFFINE,
                                          r["after_to_before"], Image.Resampling.BILINEAR))
        with Image.open(ROOT / r["after"]) as src:
            after = resize(src)
        with Image.open(ROOT / r["mask"]) as src:
            target = np.asarray(src)
        positional, nearest = change_maps(*extract(before, after))
        scores = {}
        for name, grid in [("ssim", change_map(before, after)),
                           ("dinov2", positional), ("patchcore", nearest)]:
            heat = np.asarray(Image.fromarray(grid).resize(target.shape[::-1], Image.Resampling.BILINEAR))
            scores[name] = dict(top=top_score(grid), peak_hit=bool(target.flat[heat.argmax()]))
        results.append(dict(id=r["source_id"], condition=r["condition"], label=r["label"], scores=scores))
    (ROOT / "smoke.json").write_text(json.dumps(results, indent=2))
    print("dev ids", ids)
    for method in ("ssim", "dinov2", "patchcore"):
        positive = [r["scores"][method] for r in results if r["label"] == "scratch"]
        print(method, "peak hits", sum(s["peak_hit"] for s in positive), "/", len(positive))


if __name__ == "__main__":
    main()
