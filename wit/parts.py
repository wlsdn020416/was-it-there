"""Inspect a pinned car-parts segmenter on Carvana frames and close-ups."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps

from .view_data import IDS, ROOT, download
from .views_closeups import CROPS, crop_box

MODEL = "Majorburn/yolov11-carparts-seg"
REVISION = "cff8060ca063b38dc03aa9aac596f1795e0e2db5"
SHA256 = "6759cf983e0bdefaa95d2d3fc6b37f89d3718a319c08617c3c7a339e18fdc3cd"
OUT = ROOT / "parts"


def frames(key):
    for view in (4, 5, 6):
        with Image.open(ROOT / f"{key}_{view:02d}.jpg") as photo:
            image = photo.convert("RGB")
        yield f"view{view:02d}", image
        if view == 5:
            with Image.open(ROOT / f"{key}_05.png") as mask:
                bounds = mask.getbbox()
            for name, fractions in CROPS.items():
                if fractions is not None:
                    yield name, image.crop(crop_box(bounds, fractions, image.size))


def summarize(rows):
    groups = {}
    for name in sorted({row["input"] for row in rows}):
        group = [row for row in rows if row["input"] == name]
        counts = Counter()
        for row in group:
            counts.update(row["parts"])
        groups[name] = dict(images=len(group), empty=sum(not r["parts"] for r in group),
                            masks=counts.total(), parts=dict(sorted(counts.items())),
                            median_ms=median(r["ms"] for r in group))
    return groups


def contact_sheets(folder, rows):
    for name in sorted({row["input"] for row in rows}):
        group = [row for row in rows if row["input"] == name]
        sheet = Image.new("RGB", (1000, 200 * ((len(group) + 3) // 4)), "#222222")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(group):
            key = row["vehicle"]
            x, y = index % 4 * 250, index // 4 * 200
            with Image.open(folder / f"{key}-{name}.jpg") as image:
                sheet.paste(ImageOps.contain(image, (246, 174)), (x, y + 20))
            draw.text((x, y), f"{key} | {row['masks']} masks", fill="white")
        sheet.save(folder / f"{name}.jpg", quality=92)


def evaluate(model, device):
    folder = OUT / device
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(device=device, imgsz=640, conf=0.25, iou=0.7, verbose=False, save=False)
    model.predict(next(frames(IDS[0]))[1], **options)
    rows = []
    for key in IDS:
        for name, image in frames(key):
            start = perf_counter()
            result = model.predict(image, **options)[0].cpu()
            elapsed = round((perf_counter() - start) * 1000, 2)
            masks = 0 if result.masks is None else len(result.masks)
            if masks != len(result.boxes):
                raise ValueError("Mask and label counts differ")
            parts = Counter(result.names[int(label)] for label in result.boxes.cls.tolist())
            rows.append(dict(vehicle=key, input=name, ms=elapsed, masks=masks, parts=parts))
            overlay = result.plot(boxes=False, masks=True)
            preview = Image.fromarray(overlay[:, :, ::-1])
            ImageOps.contain(preview, (960, 720)).save(folder / f"{key}-{name}.jpg", quality=90)
        print(device, key, flush=True)
    report = dict(model=MODEL, revision=REVISION, sha256=SHA256, classes=model.names,
                  options=options, summary=summarize(rows), rows=rows)
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    contact_sheets(folder, rows)


def main():
    import torch
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    download()
    path = Path(hf_hub_download(MODEL, "best.pt", revision=REVISION))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected checkpoint")
    torch.set_num_threads(4)
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        evaluate(YOLO(str(path), task="segment"), device)


if __name__ == "__main__":
    main()
