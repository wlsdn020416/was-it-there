"""Generate local Carvana demo photos and v1 responses: python -m server.demo."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw

from wit.four_sides import IDS, ROOT, SIDES, fetch
from .analysis import Engine

DEST = Path("web/demo")
KEY = IDS[0]


def source(view):
    filename, _ = fetch(f"{KEY}_{view:02d}.jpg")
    with Image.open(ROOT / filename) as photo:
        image = photo.convert("RGB")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return image


def marked(image, side):
    # Map input to output by a small zoom and translation, with no blank borders.
    width, height = image.size
    frame = image.transform(image.size, Image.Transform.AFFINE,
                            (0.97, 0, 0.01 * width, 0, 0.97, 0.02 * height),
                            resample=Image.Resampling.BICUBIC)
    x = int(width * (0.41 if side in ("front", "rear") else 0.5))
    y = int(height * (0.66 if side in ("front", "rear") else 0.56))
    draw = ImageDraw.Draw(frame)
    draw.line([(x, y), (x + 22, y - 6), (x + 62, y - 9)], "#ededed", 3)
    draw.line([(x + 5, y + 3), (x + 35, y - 3)], "#aaaaaa", 2)
    # A broad synthetic scuff for the candidate-selection demo.
    if side != "rear":
        for i, color in enumerate(("#dbd7cf", "#848080", "#ececec", "#a3a5aa", "#dddddd")):
            x = 430 + i * 3 if side == "front" else 407 + i * 7
            top = int(height * 0.59) + i * 4
            draw.line([(x, top), (x + 52, top - 9), (x + 89, top - 19),
                       (x + 107, top - 20)], color, 3 - i % 3)
    return frame


def jpeg(image):
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=94)
    return buffer.getvalue()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class DemoEngine(Engine):
    # Only the offline builder reuses identical before frames across the two sets.
    def __init__(self):
        super().__init__()
        self.masks = {}

    def mask(self, image):
        key = (image.size, sha256(image.tobytes()).digest())
        if key not in self.masks:
            self.masks[key] = super().mask(image)
        return self.masks[key]


def main():
    engine = DemoEngine()
    sets = []
    for status, title, note in [
        ("ok", "공개 데이터 예시 1", "같은 사진에 이동·확대와 합성 자국을 적용했습니다."),
        ("held", "공개 데이터 예시 2", "이웃 시점으로 촬영한 비교 보류 사례입니다."),
    ]:
        name = f"carvana-{KEY[:6]}-{status}"
        folder = DEST / name
        folder.mkdir(parents=True, exist_ok=True)
        sides = {}
        for side, view in SIDES.items():
            image = source(view)
            before = jpeg(image)
            alternatives = [marked(image, side)] if status == "ok" else [
                source(view + 1), source((view - 2) % 16 + 1)]
            for frame in alternatives:
                after = jpeg(frame)
                result = engine.compare(side, before, after)
                print(side, result["status"], result["alignment"]["silhouette_iou"], flush=True)
                if result["status"] == status:
                    break
            else:
                raise RuntimeError(f"No {status} pair for {side}")
            (folder / f"{side}-before.jpg").write_bytes(before)
            (folder / f"{side}-after.jpg").write_bytes(after)
            write_json(folder / f"{side}.json", result)
            sides[side] = dict(analysis=f"{name}/{side}.json", before=f"{name}/{side}-before.jpg",
                               after=f"{name}/{side}-after.jpg")
        sets.append(dict(id=name, title=title, note=note, sides=sides))
    write_json(DEST / "manifest.json", dict(version="1", sets=sets))


if __name__ == "__main__":
    main()
