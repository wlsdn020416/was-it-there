"""Batch analysis of the street capture CSV using the v1 server engine."""
import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import mkdtemp

from PIL import Image, ImageDraw, ImageOps

from server.analysis import Engine, InvalidPhoto, reason

SIDES = {"F": "front", "R": "rear", "L": "left", "RS": "right"}
SETS = ("A", "B", "C", "D")


def read_sheet(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"pair_id", "set", "side", "file_1", "file_2"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError("기록지 열을 확인하세요: " + ", ".join(sorted(needed)))
        seen = {"summary"}
        for line, row in enumerate(reader, 2):
            values = {key: (row[key] or "").strip() for key in needed}
            key = values["pair_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key.lower() in seen:
                raise ValueError(f"{line}행 pair_id 누락, 중복 또는 형식 오류: {key}")
            seen.add(key.lower())
            if values["set"] not in SETS or values["side"] not in SIDES:
                raise ValueError(f"{line}행 set 또는 side 오류")
            for column in ("file_1", "file_2"):
                name = values[column]
                if name and (Path(name).name != name or name == ".."):
                    raise ValueError(f"{line}행에는 사진 파일명만 입력하세요")
            yield values


def prepare(path):
    # Mirror the browser's oriented, max-edge 2048 JPEG upload.
    try:
        with Image.open(path, formats=("JPEG", "PNG")) as source:
            image = ImageOps.exif_transpose(source)
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            image = image.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidPhoto() from exc
    data = BytesIO()
    image.save(data, "JPEG", quality=90)
    return data.getvalue()


def preview(data, candidates, path):
    with Image.open(BytesIO(data)) as image:
        draw = ImageDraw.Draw(image, "RGBA")
        width, height = image.size
        for item in candidates:
            points = [(x * width, y * height) for x, y in item["after"]["polygon"]]
            draw.polygon(points, fill=(255, 90, 0, 90), outline="orange", width=3)
            x, y = points[0]
            draw.text((max(0, min(width - 50, x)), max(0, min(height - 24, y - 24))),
                      item["id"], fill="white", stroke_width=2, stroke_fill="black", font_size=18)
        image.save(path, quality=92)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize(rows):
    counts = Counter(row["status"] for row in rows)
    analyzed = counts["ok"] + counts["held"]
    total_ms = sum(row["ms"] for row in rows)
    return dict(total=len(rows), missing=counts["missing"], captured=len(rows) - counts["missing"],
                analyzed=analyzed, ok=counts["ok"], held=counts["held"], errors=counts["error"],
                hold_reasons=dict(Counter(code for row in rows if row["status"] == "held"
                                          for code in row["reasons"])),
                candidates=sum(row["candidates"] for row in rows),
                dropped_outside_vehicle=sum(row["dropped_outside_vehicle"] for row in rows),
                total_ms=total_ms, mean_ms=round(total_ms / analyzed, 1) if analyzed else None)


def run(folder, sheet, output=Path("outputs/street")):
    records = list(read_sheet(sheet))
    output.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix="run-", dir=output))
    print(dest, flush=True)
    engine = None
    rows = []
    for record in records:
        key = record["pair_id"]
        side = SIDES[record["side"]]
        paths = [folder / record[field] for field in ("file_1", "file_2")]
        row = dict(pair_id=key, set=record["set"], side=side, status="missing",
                   reasons=[], candidates=0, dropped_outside_vehicle=0, ms=0)
        rows.append(row)
        if not all(path.is_file() for path in paths):
            row["missing_files"] = [i for i, path in enumerate(paths, 1) if not path.is_file()]
            print(key, "missing", flush=True)
            continue
        try:
            before, after = map(prepare, paths)
            if engine is None:
                engine = Engine()
            result = engine.compare(side, before, after)
        except (InvalidPhoto, RuntimeError, MemoryError) as exc:
            code = "image_unreadable" if isinstance(exc, InvalidPhoto) else "server_busy"
            result = dict(version="1", status="error", hold_reasons=[reason(code)])
            print(key, type(exc).__name__, flush=True)
        save(dest / f"{key}.json", result)
        row.update(status=result["status"], reasons=[r["code"] for r in result["hold_reasons"]])
        if result["status"] != "error":
            row.update(candidates=len(result["candidates"]), ms=result["timing_ms"]["total"],
                       dropped_outside_vehicle=result["dropped_outside_vehicle"])
            preview(after, result["candidates"], dest / f"{key}.jpg")
        print(key, row["status"], flush=True)

    report = dict(overall=summarize(rows), pairs=rows)
    for field, groups in (("set", SETS), ("side", SIDES.values())):
        report["by_" + field] = {name: summarize([r for r in rows if r[field] == name])
                                 for name in groups}
    save(dest / "summary.json", report)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("sheet", type=Path)
    args = parser.parse_args()
    if not args.photos.is_dir():
        parser.error("사진 폴더를 찾을 수 없습니다.")
    run(args.photos, args.sheet)


if __name__ == "__main__":
    main()
