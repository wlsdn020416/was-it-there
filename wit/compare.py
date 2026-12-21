"""Run a local comparison. No network upload of photos or results."""
import argparse
import base64
import io
import json
import math
from pathlib import Path
import tempfile
import webbrowser

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .features import MODEL, REVISION, SIDE, extract
from .inputs import inputs
from .patch import change_maps
from .ssim import change_map


def demo():
    y, x = np.mgrid[:SIDE, :SIDE]
    gray = 100 + 35*np.sin(y/120) + 12*np.cos(x/70) + 3*np.sin(x/4 + y/9)
    first = np.stack([gray-20, gray+12, gray+24], axis=2).astype(np.uint8)
    second = Image.fromarray(first)
    ImageDraw.Draw(second).line([(95, 300), (205, 230), (245, 242), (417, 157)],
                                fill=(237, 232, 205), width=6)
    return first, np.asarray(second), {"source": "synthetic-line-v1"}


def top_score(grid):
    count = math.ceil(grid.size * 0.05)
    return float(np.partition(grid.ravel(), -count)[-count:].mean(dtype=np.float64))


def image_url(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def overlay(rgb, grid):
    level = np.asarray(Image.fromarray(grid).resize((SIDE, SIDE), Image.Resampling.BILINEAR))
    alpha = np.clip(level / 0.5, 0, 1)[..., None]
    return (rgb*(1-alpha) + np.array([255, 82, 28])*alpha).astype(np.uint8)


def run(first, last, info, root, extractor=extract, *, damage=None):
    ssim = change_map(first, last)
    positional, nearest = change_maps(*extractor(first, last))
    maps = {"ssim": ssim, "dinov2": positional, "patchcore": nearest}
    scores = {key: top_score(grid) for key, grid in maps.items()}
    metrics = dict(info, version="0.5", model=MODEL, revision=REVISION, layer="mean4",
                   input_size=SIDE, aggregation="top5pct_mean_ceil", scores=scores)
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="wit-", dir=root))
    np.savez_compressed(folder / "maps.npz", **maps)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    title = "합성 선 추가 실험" if info["source"].startswith("synthetic") else "선택 영역 비교"
    html = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Was It There? · {title}</title>
<style>
body{{max-width:1100px;margin:5vh auto;padding:0 5%;font:16px/1.6 system-ui;color:#153c37;background:#f6f6f1}}
main,section{{display:grid;gap:16px;grid-template-columns:repeat(3,1fr)}}section{{grid-template-columns:1fr 1fr;max-width:700px}}
figure{{margin:0;background:white;padding:12px;border:1px solid #d8dfdb;border-radius:14px}}img{{width:100%;display:block;border-radius:8px}}
figcaption{{margin:6px 0;font-weight:650}}small{{color:#12685d}}@media(max-width:640px){{main{{grid-template-columns:1fr}}}}
</style><small>Was It There? &nbsp; / &nbsp; 0.5</small><h1>{title}</h1>
<p>정렬한 두 영역을 각각 518 × 518로 맞췄습니다. 실제 길이나 손상 발생 시점을 추정하지 않습니다.</p>
<section><figure><img alt="이전" src="{image_url(first)}"><figcaption>이전</figcaption></figure>
<figure><img alt="이후" src="{image_url(last)}"><figcaption>이후</figcaption></figure></section>
<h2>어디에 차이가 집중됐나요?</h2><main>"""
    for key, label, desc in [
        ("ssim", "SSIM", "밝기 구조의 변화 · 픽셀 단위"),
        ("dinov2", "DINOv2", "같은 위치의 특징 차이 · 37 × 37"),
        ("patchcore", "PatchCore 방식", "이전 영역에서 가장 닮은 패치와의 차이 · 37 × 37"),
    ]:
        html += f'<figure><img src="{image_url(overlay(last, maps[key]))}" alt="{label}"><figcaption>{label} · {scores[key]:.4f}</figcaption>{desc}</figure>'
    html += """</main><p>점수는 각 지도에서 변화가 큰 상위 5%의 평균입니다. 주황색은 차이가 0에서 0.5까지 커질수록 진해지고 이후 포화됩니다.
척도가 달라 점수 크기로 모델의 우열을 정할 수 없습니다. 반사와 정렬 오차도 강조됩니다.</p>
<small>이 HTML에는 선택한 사진 영역이 포함됩니다. 공유 전 확인하세요.</small></html>"""
    if damage is not None:
        from .damage import add_section
        from .fusion import summarize
        html = html.replace("</html>", add_section(folder, *damage, image_url) + "</html>")
        html = html.replace("</h1>", "</h1>" + summarize(folder, info, first, last, maps), 1)
    path = folder / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


def single_photo(path, root):
    from .damage import add_section
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="damage-", dir=root))
    section = add_section(folder, [image], [None], image_url)
    report = folder / "report.html"
    report.write_text("""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Was It There? · 파손 후보</title><style>
body{max-width:880px;margin:5vh auto;padding:0 5%;font:16px/1.7 system-ui;color:#123934;background:#f6f6f1}
figure{margin:0;padding:16px;background:white;border-radius:18px}img{width:100%;border-radius:10px}
figcaption{font-weight:bold}small{color:#166a5b}</style><small>Was It There? · 0.5</small>"""
                      + section + "</html>", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="record.json before.jpg after.jpg")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--damage", action="store_true", help="전체 사진과 파손 후보를 보고서에 포함")
    parser.add_argument("--single", action="store_true", help="사진 한 장에서 파손 후보만 표시")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.demo and (args.files or args.single or args.damage):
        parser.error("--demo는 합성 변화 비교 전용입니다.")
    if args.single and args.damage:
        parser.error("--single과 --damage 중 하나를 선택하세요.")
    if not args.demo and not args.files:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
        root = tk.Tk()
        root.withdraw()
        prompts = ["차량 사진 한 장"] if args.single else ["브라우저에서 저장한 JSON", "대여 전 원본", "반납 후 원본"]
        for prompt in prompts:
            name = askopenfilename(title=prompt)
            if not name:
                return
            args.files.append(Path(name))
        root.destroy()
        args.open = True
    if args.single and len(args.files) != 1:
        parser.error("--single에는 차량 사진 한 장만 지정하세요.")
    if not args.demo and not args.single and len(args.files) != 3:
        parser.error("기록 JSON, 대여 전 사진, 반납 후 사진 순으로 지정하세요.")
    try:
        if args.single:
            report = single_photo(args.files[0], args.out)
        elif args.damage:
            pair, photos = inputs(*args.files, include_photos=True)
            report = run(*pair, args.out, damage=photos)
        else:
            pair = demo() if args.demo else inputs(*args.files)
            report = run(*pair, args.out)
    except (ValueError, OSError, TypeError, AttributeError, KeyError) as exc:
        parser.error(f"입력 확인 필요 · {exc}")
    print(report.resolve())
    if args.open:
        webbrowser.open(report.resolve().as_uri())


if __name__ == "__main__":
    main()
