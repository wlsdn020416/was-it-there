"""Experimental per-image CarDD segmentation. Never infer damage timing."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .detections import select
from .mask import decode_mask

REPO = "sosa123454321/cekicin-cardd-yolov8s-seg-onnx"
REVISION = "e1d63c46f21c8d92b8a21d7860a5fbbaf0f1e195"
SHA256 = "72c95be0724385bdc3c21fb5ea940af673e8cb1eb7a724445ec28728b9fe2f63"
LABELS = ("찌그러짐", "긁힘", "균열", "유리 파손", "램프 파손", "타이어 공기압 저하 의심")
FLOORS = (0.35, 0.35, 0.35, 0.35, 0.60, 0.60)
COLORS = [(255, 155, 50), (0, 205, 178), (236, 90, 140),
          (92, 158, 255), (195, 136, 250), (255, 216, 64)]


@lru_cache(maxsize=1)
def session():
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    import onnxruntime as ort

    kwargs = dict(repo_id=REPO, revision=REVISION, filename="model_fp16w.onnx")
    try:
        path = hf_hub_download(**kwargs, local_files_only=True)
    except LocalEntryNotFoundError:
        path = hf_hub_download(**kwargs)
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("분할 가중치가 지정된 버전과 다릅니다.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(content, sess_options=options, providers=["CPUExecutionProvider"])


def letterbox(image):
    w, h = image.size
    scale = min(640 / w, 640 / h)
    size = (round(w * scale), round(h * scale))
    if min(size) < 1:
        raise ValueError("사진 가로세로 비율을 확인하세요.")
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(image.resize(size, Image.Resampling.BILINEAR),
                 ((640 - size[0]) // 2, (640 - size[1]) // 2))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255)


def segment(image, runner, *, include_weak=False):
    output, proto = runner.run(["output0", "output1"], {"images": letterbox(image)})
    if proto.shape != (1, 32, 160, 160) or not np.isfinite(proto).all():
        raise ValueError("분할 마스크 데이터 오류")
    # Validate all candidates first. NMS is per class and descending by score.
    retained = 0
    weak_count = 0
    for category, score, box, coeff in select(output, confidence=0.20 if include_weak else 0.35, limit=8400):
        weak = score < np.float32(FLOORS[category])
        if weak and (not include_weak or weak_count >= 20):
            continue
        mask = decode_mask(proto[0], coeff, box, image.size)
        if mask.any():
            yield category, score, mask
            if weak:
                weak_count += 1
                continue
            retained += 1
            if retained == 20:
                break


def add_section(folder, photos, polygons, encode, runner=None):
    """Save masks in the unwarped preview coordinate system."""
    if runner is None:
        runner = session()
    metadata = dict(model=REPO, revision=REVISION, sha256=SHA256, labels=LABELS,
                    floors=FLOORS, nms_iou=0.5, limit=20, photos=[])
    cards = []
    for index, (image, polygon) in enumerate(zip(photos, polygons, strict=True)):
        image = image.copy()
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        rgb = np.array(image)
        items, weak = [], []
        for category, score, mask in segment(image, runner, include_weak=len(photos) == 2):
            if score < np.float32(FLOORS[category]):
                filename = f"weak-{index}-{len(weak)}.png"
                Image.fromarray(mask).save(folder / filename)
                weak.append(dict(class_id=int(category), score=float(score), mask=filename))
                continue
            filename = f"damage-{index}-{len(items)}.png"
            Image.fromarray(mask).save(folder / filename)
            color = COLORS[category]
            rgb[mask] = rgb[mask] * 0.4 + np.array(color) * 0.6
            items.append(dict(class_id=int(category), score=float(score), mask=filename,
                              pixels=int(mask.sum())))
        metadata["photos"].append(dict(size=image.size, instances=items, weak=weak, query=polygon))
        view = Image.fromarray(rgb)
        if polygon:
            points = [(round(x*(view.width-1)), round(y*(view.height-1))) for x, y in polygon]
            draw = ImageDraw.Draw(view)
            draw.line(points + [points[0]], fill="black", width=6)
            draw.line(points + [points[0]], fill="white", width=3)
        legend = " · ".join(
            f'<span style="color:rgb{COLORS[item["class_id"]]}">●</span> '
            f'{LABELS[item["class_id"]]} {item["score"]:.2f}' for item in items
        ) or "기준을 넘은 후보 없음"
        name = ("대여 전", "반납 후")[index] if len(photos) == 2 else "입력 사진"
        cards.append(f'<figure><img alt="{name}" src="{encode(np.asarray(view))}">'
                     f'<figcaption>{name} · {len(items)}건</figcaption>{legend}</figure>')
    (folder / "damage.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                   allow_nan=False), encoding="utf-8")
    note = "흰 테두리는 비교를 위해 선택한 영역입니다." if any(polygons) else ""
    return ("<h2>사진별 파손 후보</h2><p>사진 전체에서 추정한 영역입니다. " + note +
            " 수치는 모델 점수이며 정상 여부나 파손 시점을 확정하지 않습니다. "
            "빛 반사와 그림자도 후보가 될 수 있습니다.</p><section>" + "".join(cards) + "</section>"
            "<p><small>YOLOv8s-seg · CarDD · 전체 사진이 들어 있는 보고서입니다.</small></p>")
