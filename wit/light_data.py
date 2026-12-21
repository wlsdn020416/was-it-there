"""Build a separate lighting test from the previously unused valid archive."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

from .benchmark import URL, dataset
from .groups import align
from .synthetic import pairs

OUT = Path("outputs/light")
SHA = "fc5e16794bf768c282856e2ead0aad795aafdfc048d1478b04f2ccc9e154ac2a"


def images(z):
    data = json.loads(z.read("_annotations.coco.json"))
    for row in sorted(data["images"], key=lambda r: r["id"]):
        pic = Image.open(io.BytesIO(z.read(row["file_name"]))).convert("RGB")
        digest = hashlib.sha256(pic.tobytes()).hexdigest()
        boxes = [a["bbox"] for a in data["annotations"] if a["image_id"] == row["id"]]
        yield row["id"], digest, pic, boxes


def build(root=OUT, *, exclude=()):
    root.mkdir(parents=True, exist_ok=True)
    path = Path("outputs/jijo-valid.zip")
    if not path.exists():
        with urlopen(URL.replace("test.zip", "valid.zip"), timeout=60) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected valid.zip")
    with dataset() as old:
        seen = {digest for _, digest, _, _ in images(old)}
    rows, skipped = [], []
    with ZipFile(path) as archive:
        if exclude:
            seen.update(d for k, d, _, _ in images(archive) if k in exclude)
        for key, digest, pic, boxes in images(archive):
            if key in exclude:
                continue
            if digest in seen:
                skipped.append([key, "duplicate"])
                continue
            try:
                cases = list(pairs(pic, boxes, 10000 + key))
            except ValueError as error:
                skipped.append([key, str(error)])
                continue
            seen.add(digest)
            folder = root / str(key)
            folder.mkdir(exist_ok=True)
            pic.save(folder / "before.png")
            group = []
            for name, control, marked, mask, _ in cases:
                mask.save(folder / f"{name}_mask.png")
                for label, image in [("control", control), ("scratch", marked)]:
                    after = f"{name}_{label}.png"
                    image.save(folder / after)
                    group.append(dict(source_id=key, condition=name, label=label,
                                      before=f"{key}/before.png", after=f"{key}/{after}"))
            paths = [dict(before=(root/r["before"]).resolve(), after=(root/r["after"]).resolve())
                     for r in group]
            for r, H in zip(group, align(paths), strict=True):
                rows.append(dict(**r, H=H))
            if len(rows) == 300:
                break
    if len(rows) != 300:
        raise ValueError("Insufficient test groups")
    (root/"pairs.json").write_text(json.dumps(dict(rows=rows, skipped=skipped)))
    print(len(rows), skipped)


if __name__ == "__main__":
    build()
