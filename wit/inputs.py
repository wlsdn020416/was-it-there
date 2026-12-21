"""Validate an exported Was It There? record and resample one shared region."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .features import SIDE


def read_photo(path, meta):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != meta.get("sha256"):
        raise ValueError("사진 해시가 다릅니다. 저장 당시의 이전·이후 파일과 순서를 확인하세요.")
    with Image.open(io.BytesIO(content)) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    if list(image.size) != meta["dimensions"]:
        raise ValueError("사진 방향 또는 크기가 저장 기록과 다릅니다.")
    return image


def array(value, shape):
    data = np.asarray(value, dtype=np.float64)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError("좌표나 정렬 행렬이 올바르지 않습니다.")
    return data


def inputs(path, before, after, *, include_photos=False):
    record = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if record.get("version") not in ("0.1", "0.2", "0.3", "0.4", "0.5") or record.get("state") != "ready":
        raise ValueError("비교 가능한 상태에서 저장한 JSON을 선택하세요.")
    if record.get("example") != "real":
        raise ValueError("내 사진으로 저장한 기록이 필요합니다. 합성 시험은 --demo를 사용하세요.")
    a, b = record["photos"]
    first, last = read_photo(before, a), read_photo(after, b)
    box = array(record["after"], (4, 2))
    (x, y), (u, v) = box[[0, 2]]
    if not (0 <= x < u <= 1 and 0 <= y < v <= 1) or not np.allclose(box[[1, 3]], [[u, y], [x, v]]):
        raise ValueError("선택한 직사각형이 사진 범위를 벗어납니다.")
    H = np.append(array(record["transform"], (8,)), 1).reshape(3, 3)
    target = np.column_stack([box, np.ones(4)]) @ H.T
    if np.min(target[:, 2]) <= 1e-6 or np.linalg.det(H) <= 1e-9:
        raise ValueError("유효한 정렬 행렬이 필요합니다.")
    points = target[:, :2] / target[:, 2:]
    if (points < 0).any() or (points > 1).any() or not np.allclose(
        points, array(record["before"], (4, 2)), atol=1e-7, rtol=0
    ):
        raise ValueError("이전 사진에서 동일한 영역을 확인할 수 없습니다.")
    for img, corners in [(first, points), (last, box)]:
        edges = np.diff(corners[[0, 1, 2, 3, 0]] * img.size, axis=0)
        if np.linalg.norm(edges, axis=1).min() < 32:
            raise ValueError("선택 영역이 너무 작습니다. 각 변이 32px 이상 되도록 다시 선택하세요.")

    # Pillow maps output pixel centres back into source edge coordinates.
    crop = np.array([[(u-x)/SIDE, 0, x], [0, (v-y)/SIDE, y], [0, 0, 1]])
    def warp(img, transform):
        m = np.diag([*img.size, 1]) @ transform @ crop
        coeff = (m / m[2, 2]).ravel()[:8].tolist()
        return np.asarray(img.transform((SIDE, SIDE), Image.Transform.PERSPECTIVE,
                                        coeff, resample=Image.Resampling.BILINEAR))

    pair = warp(first, H), warp(last, np.eye(3)), {
        "source": "photo", "sha256": [a["sha256"], b["sha256"]],
        "after": box.tolist(), "transform": H.ravel()[:8].tolist(),
    }
    if include_photos:
        visibility = record.get("visibility") if record["version"] == "0.5" else None
        if record.get("observation") == "비교하기 어려워요":
            visibility = "obscured"
        pair[2]["visibility"] = visibility if visibility in ("clear", "obscured", "misaligned") else "unchecked"
        return pair, ([first, last], [points.tolist(), box.tolist()])
    return pair
