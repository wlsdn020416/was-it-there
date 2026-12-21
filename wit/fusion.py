"""Experimental, conservative conclusions restricted to a user-confirmed region."""
import json

import numpy as np
from PIL import Image, ImageFilter

from .damage import LABELS
from .projection import project_mask

IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0]
TITLES = {
    "existing": "기존 파손 후보",
    "new": "신규 파손 의심",
    "expanded": "기존 파손 확대 의심",
    "lighting": "조명 변화 가능성",
    "unchanged": "뚜렷한 변화 없음",
    "uncertain": "판정 보류",
}


def regions(folder, info):
    data = json.loads((folder / "damage.json").read_text(encoding="utf-8"))
    result = []
    for photo, transform in zip(data["photos"], (info["transform"], IDENTITY), strict=True):
        hits = []
        for group in ("instances", "weak"):
            for item in photo[group]:
                with Image.open(folder / item["mask"]) as image:
                    mask = project_mask(np.asarray(image), transform, info["after"])
                if mask.any():
                    hits.append((item["class_id"], group == "weak", mask))
        result.append(hits)
    limited = any(len(p[g]) >= data["limit"] for p in data["photos"] for g in ("instances", "weak"))
    return result, limited


def evidence(maps):
    # Compare at the same locations, never combine independent global maxima.
    ssim = maps["ssim"]
    def upsample(grid):
        return np.asarray(Image.fromarray(grid).resize(ssim.shape[::-1], Image.Resampling.BILINEAR))
    return ((ssim >= .18) & (upsample(maps["dinov2"]) >= .10)
            & (upsample(maps["patchcore"]) >= .06))


def decide(before, after, first, last, maps, visibility, limited=False):
    joint = evidence(maps)
    stats = {
        "rule": "roi-0.5", "visibility": visibility, "limited": limited,
        "before": [dict(label=LABELS[c], weak=w, pixels=int(m.sum())) for c, w, m in before],
        "after": [dict(label=LABELS[c], weak=w, pixels=int(m.sum())) for c, w, m in after],
        "joint_pixels": int(joint.sum()),
    }

    def answer(key, reason):
        return dict(stats, decision=key, title=TITLES[key], reason=reason)

    def hold(reason):
        return answer("uncertain", reason)

    if visibility != "clear":
        return hold({"misaligned": "주변 윤곽이 맞지 않습니다. 기준점을 다시 지정하세요.",
                     "obscured": "가림이나 판독 어려움이 기록됐습니다. 다른 사진을 확인하세요."
                     }.get(visibility, "양쪽의 선명도와 위치를 확인하고 브라우저에서 기록을 다시 저장하세요."))
    if limited:
        return hold("후보 수가 처리 한도에 도달했습니다.")
    if any(weak for _, weak, _ in before + after):
        return hold("선택 위치에 검출 기준 미만의 약한 후보가 있습니다.")
    if len(before) > 1 or len(after) > 1:
        return hold("여러 후보가 겹칩니다. 한 자국만 포함하도록 범위를 좁혀 보세요.")
    if any(mask.sum() < 64 for _, _, mask in before + after):
        return hold("선택 범위 안의 후보 면적이 너무 작습니다.")
    if not after:
        if before:
            return hold("이전 사진에만 후보가 있습니다. 반납 사진에서 누락됐을 수 있습니다.")
        delta = last.astype(np.float32) - first.astype(np.float32)
        offset = float(np.median(delta))
        error = np.abs(delta - offset)
        residual = float(np.mean(error))
        # A small scratch can be invisible in an average over the entire crop.
        local_pixels = int((error.max(axis=2) >= 30).sum())
        stats.update(brightness_offset=offset, residual=residual, local_pixels=local_pixels)
        if local_pixels >= 64:
            return hold("밝기 차이를 보정한 뒤에도 국소 변화가 남습니다. 원본을 확인하세요.")
        if joint.sum() < 64 and abs(offset) >= 12 and residual <= 5:
            return answer("lighting", "파손 후보 없이 거의 일정한 밝기 차이가 나타납니다.")
        if joint.sum() < 64 and abs(offset) + residual <= 5 and np.mean(maps["ssim"]) < .03:
            return answer("unchanged", "선택 영역에서 파손 후보와 뚜렷한 영상 변화가 확인되지 않았습니다.")
        return hold("영상 차이는 있지만 같은 위치의 파손 근거가 부족합니다.")

    category, _, current = after[0]
    if not before:
        target = current
        key = "new"
    else:
        old_category, _, old = before[0]
        if category != old_category:
            return hold("전후 후보의 종류가 달라 동일한 자국인지 불분명합니다.")
        intersection = int((old & current).sum())
        retained = intersection / int(old.sum())
        iou = intersection / int((old | current).sum())
        stats.update(iou=iou, retained=retained)
        if retained < .60:
            return hold("두 후보의 위치가 충분히 겹치지 않습니다.")
        # Allow a three-pixel registration margin on the 518 grid.
        margin = Image.fromarray(old.astype(np.uint8)).filter(ImageFilter.MaxFilter(7))
        target = current & (np.asarray(margin) == 0)
        growth = int(target.sum()) / int(old.sum())
        net_growth = int(current.sum()) / int(old.sum()) - 1
        stats.update(growth=growth, net_growth=net_growth)
        if growth < .25:
            if iou >= .60 and int((joint & current).sum()) < .05 * int(current.sum()):
                return answer("existing", "두 사진에서 같은 종류의 후보가 겹치며 뚜렷한 확대 근거가 없습니다.")
            return hold("위치 차이와 실제 변화가 구분되지 않습니다.")
        if net_growth < .25:
            return hold("후보 위치가 바뀌었지만 순면적 증가는 충분하지 않습니다.")
        key = "expanded"

    count = int((target & joint).sum())
    stats.update(target_pixels=int(target.sum()), supported_pixels=count)
    if count < 64 or count < .05 * int(target.sum()):
        return hold("후보 부위 안에서 세 변화 지도가 충분히 일치하지 않습니다.")
    if key == "new":
        return answer(key, "반납 후보 안에서 세 변화 지도가 겹칩니다. 이전 사진의 검출 누락 가능성은 남습니다.")
    return answer(key, "기존 후보와 겹치면서 바깥으로 늘어난 부분에 영상 변화가 있습니다.")


def summarize(folder, info, first, last, maps):
    (before, after), limited = regions(folder, info)
    result = decide(before, after, first, last, maps, info.get("visibility", "unchecked"), limited)
    (folder / "fusion.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                   allow_nan=False), encoding="utf-8")
    def describe(which):
        return ", ".join(r["label"] + ("(약함)" if r["weak"] else "")
                         for r in result[which]) or "후보 없음"
    line = ""
    if "supported_pixels" in result:
        line = f'<br>변화가 겹친 픽셀 · {result["supported_pixels"]:,} / {result["target_pixels"]:,}'
    return f"""<aside style="padding:16px 22px;background:#e4efec;border-radius:14px">
<small>선택 영역 · 실험용 결합 판정</small><h2>{result["title"]}</h2>
<p>{result["reason"]}</p><p>이전 · {describe("before")}<br>이후 · {describe("after")}{line}</p>
<small>실차 검증 전의 규칙입니다. 발생 시점이나 책임을 판단할 수 없습니다.</small></aside>"""
