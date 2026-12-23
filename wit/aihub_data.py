"""Run in ~/work/train with AI Hub archives under ../aihub/data."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("../aihub/ext").resolve()
NAMES = ["Scratched", "Separated", "Crushed", "Breakage"]


def rings(points):
    if not points:
        return
    if isinstance(points[0][0], (int, float)):
        yield points
    else:
        for group in points:
            yield from rings(group)


def convert(record):
    image = record["images"]
    dims = image["width"], image["height"]
    for ann in record["annotations"]:
        for ring in rings(ann["segmentation"]):
            pts = [tuple(max(0, min(1, v / d)) for v, d in zip(p, dims)) for p in ring]
            if len(set(pts)) >= 3:
                yield " ".join([str(NAMES.index(ann["damage"]))] +
                               [f"{v:.7f}" for p in pts for v in p])


def unpack(prefix):
    archive, = Path("../aihub/data").glob(f"*/*/*/*/{prefix}S_damage.zip")
    labels = ROOT / f"{prefix}L_damage/damage"
    ids = {}
    with ZipFile(archive) as z:
        for entry in z.infolist():
            if entry.is_dir():
                continue
            name = Path(entry.filename).name
            key = name.split("_")[0]
            if key in ids:
                raise ValueError(name)
            folder = Path(prefix) / key[:4]
            img = ROOT / "images" / folder / name
            txt = (ROOT / "labels" / folder / name).with_suffix(".txt")
            if not txt.exists() or not img.exists():
                record = json.loads((labels / txt.with_suffix(".json").name).read_bytes())
                assert record["images"]["file_name"] == name
                rows = list(convert(record))
                img.parent.mkdir(parents=True, exist_ok=True)
                txt.parent.mkdir(parents=True, exist_ok=True)
                img.write_bytes(z.read(entry))
                txt.write_text("\n".join(rows))
            ids[key] = str(img)
            if len(ids) % 10000 == 0:
                print(prefix, len(ids), flush=True)
    return ids


def save(name, paths):
    (ROOT / f"{name}.txt").write_text("\n".join(paths) + "\n")


def ordered(ids):
    return [ids[k] for k in sorted(ids, key=lambda k: hashlib.sha256(k.encode()).digest())]


if __name__ == "__main__":
    v = unpack("V")
    paths = ordered(v)
    half = len(paths) // 2
    save("val", paths[:half])
    save("test", paths[half:])
    t = unpack("T")
    assert not t.keys() & v.keys()
    save("train", ordered(t))
    print(len(t), half, len(v) - half)
