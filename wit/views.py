"""Evaluate view and background sensitivity with the frozen Track B system."""
import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .classify import aligned_score
from .groups import align
from .light import MODEL
from .view_data import IDS, ROOT, download

SIZE = 416


def background():
    canvas = Image.new("RGB", (SIZE, SIZE), "#8295a8")
    draw = ImageDraw.Draw(canvas)
    for x in range(0, SIZE, 60):
        draw.rectangle((x, 65, x+38, 195), fill="#435060")
    draw.rectangle((0, 196, SIZE, SIZE), fill="#45484e")
    for x in range(-400, 900, 145):
        draw.line((208, 196, x, SIZE), fill="#f8f3cd", width=5)
    return canvas


def frame(key, view):
    name = f"{key}_{view:02d}"
    with Image.open(ROOT/(name+".jpg")) as pic, Image.open(ROOT/(name+".png")) as raw:
        if pic.size != raw.size or raw.mode != "L":
            raise ValueError("Unexpected mask")
        size = (SIZE, round(SIZE*pic.height/pic.width))
        car = pic.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        mask = raw.point(lambda v: 255 if v else 0).resize(size, Image.Resampling.NEAREST)
    padded = ImageOps.pad(car, (SIZE, SIZE), color=(128,)*3)
    matte = ImageOps.pad(mask, (SIZE, SIZE), color=0)
    if matte.getextrema() != (0, 255):
        raise ValueError("Empty or full mask")
    gray = Image.new("RGB", padded.size, (128,)*3)
    swapped = Image.composite(padded, background(), matte)
    swapped.paste(gray, mask=ImageOps.invert(ImageOps.pad(Image.new("L", size, 255),
                                                           padded.size, color=0)))
    return dict(real=padded, swapped=swapped, masked=Image.composite(padded, gray, matte),
                mask=matte)


def silhouette(before, after, H):
    coeff = list(H[:6])
    coeff[2] *= SIZE
    coeff[5] *= SIZE
    a = np.asarray(before.transform(before.size, Image.Transform.AFFINE, coeff)) > 0
    b = np.asarray(after) > 0
    return float(np.sum(a & b)/np.sum(a | b))


def cases():
    yield "identity", "real", "real", 5
    yield "background", "real", "swapped", 5
    yield "background_masked", "masked", "masked", 5
    for view in (4, 6):
        yield "view", "real", "real", view
        yield "both", "real", "swapped", view
        yield "view_masked", "masked", "masked", view


def near_identity(H, tol=0.01):
    """True when the accepted transform barely moves the image."""
    return bool(np.max(np.abs(np.asarray(H[:6]) - [1, 0, 0, 0, 1, 0])) < tol)


def summarize(rows):
    result = {}
    for mode in sorted({r["condition"] for r in rows}):
        group = [r for r in rows if r["condition"] == mode]
        accepted = [r for r in group if r["H"] is not None]
        result[mode] = dict(total=len(group), deferred=len(group)-len(accepted),
                            change=sum(r["decision"] == "change" for r in accepted),
                            control=sum(r["decision"] == "control" for r in accepted),
                            near_identity=sum(near_identity(r["H"]) for r in accepted),
                            mean_silhouette_iou=(float(np.mean([r["iou"] for r in accepted]))
                                                 if accepted else None))
    return result


def main():
    download()
    model = json.loads(MODEL.read_text())
    rows = []
    for key in IDS:
        folder = (ROOT/key).resolve()
        folder.mkdir(exist_ok=True)
        frames = {v: frame(key, v) for v in (4, 5, 6)}
        for v, variants in frames.items():
            for typ, pic in variants.items():
                pic.save(folder/f"{v}-{typ}.png")
        for mode, base, typ, v in cases():
            before, after = folder/f"5-{base}.png", folder/f"{v}-{typ}.png"
            H, = align([dict(before=before, after=after)])
            result = aligned_score(model, before, after, H)
            overlap = None if H is None else silhouette(frames[5]["mask"], frames[v]["mask"], H)
            rows.append(dict(vehicle=key, condition=mode, view=v, H=H, iou=overlap, **result))
        print(key, flush=True)
    (ROOT/"rows.json").write_text(json.dumps(rows, indent=2))
    report = summarize(rows)
    (ROOT/"summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
