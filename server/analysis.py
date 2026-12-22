"""Normalized after-to-before projection for one vehicle side."""
from hashlib import sha256
from io import BytesIO
import os
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps
from skimage.measure import find_contours

from wit import damage, segment
from wit.benchmark import iou as box_iou
from wit.views_seg import GATE

MIN_VEHICLE_OVERLAP = 0.5
EXISTING_MATCH_IOU = 0.2
MIN_VEHICLE_AREA = 0.1
SIDE_RATIO_THRESHOLD = 1.7
LABELS = ("dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat")
MESSAGES = {
    "vehicle_missing": "차를 찾지 못했어요. 차 한 면 전체가 나오도록 다시 찍어 주세요.",
    "orientation_mismatch": "선택한 방향과 차량 구도가 맞지 않아요. 방향을 확인하고 가이드에 맞춰 다시 찍어 주세요.",
    "vehicle_missing_before": "대여 전 사진에서 차를 찾지 못했어요. 차 한 면 전체가 나온 사진을 골라 주세요.",
    "vehicle_missing_after": "반납 사진에서 차를 찾지 못했어요. 가이드에 맞춰 다시 찍어 주세요.",
    "silhouette_mismatch": "두 사진의 구도가 달라요. 가이드에 맞춰 다시 찍어 주세요.",
    "vehicle_too_small": "차가 너무 작게 나왔어요. 조금 더 가까이에서 찍어 주세요.",
    "image_unreadable": "사진을 열 수 없어요. 다른 사진을 골라 주세요.",
    "server_busy": "서버가 바빠요. 잠시 후 다시 시도하거나 오프라인 시연을 써 주세요.",
}


def reason(code):
    return dict(code=code, message=MESSAGES[code])


class InvalidPhoto(ValueError):
    pass


def decode(data):
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > 32_000_000 or min(source.size) * 640 < max(source.size):
                raise InvalidPhoto()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidPhoto() from exc
    return image, dict(width=image.width, height=image.height, sha256=sha256(data).hexdigest())


def bbox(mask):
    height, width = mask.shape
    x0, y0, x1, y1 = Image.fromarray(mask).getbbox()
    return [x0 / width, y0 / height, x1 / width, y1 / height]


def vehicle(mask):
    if mask is None or not mask.any():
        return dict(found=False, bbox=None, area=0.0)
    return dict(found=True, bbox=bbox(mask), area=float(mask.mean()))


def align(before, after):
    vehicles = dict(before=vehicle(before), after=vehicle(after))
    holds = [reason("vehicle_missing_" + name) for name, info in vehicles.items()
             if not info["found"]]
    result = dict(method="mask_similarity", after_to_before=None, silhouette_iou=0.0,
                  gate=GATE, passed=False)
    if any(info["found"] and info["area"] < MIN_VEHICLE_AREA for info in vehicles.values()):
        holds.append(reason("vehicle_too_small"))
    if holds:
        return vehicles, result, holds

    # Match silhouette centroids and areas in normalized image coordinates.
    def center(mask):
        y, x = np.nonzero(mask)
        return (float(x.mean()) + 0.5) / mask.shape[1], (float(y.mean()) + 0.5) / mask.shape[0]

    bx, by = center(before)
    ax, ay = center(after)
    scale = (vehicles["before"]["area"] / vehicles["after"]["area"]) ** 0.5
    tx, ty = bx - scale * ax, by - scale * ay
    bh, bw = before.shape
    ah, aw = after.shape
    # PIL samples the input (after) at the inverse of the output transform.
    inverse = (aw / (bw * scale), 0, -tx * aw / scale,
               0, ah / (bh * scale), -ty * ah / scale)
    moved = np.asarray(Image.fromarray(after).transform((bw, bh), Image.Transform.AFFINE, inverse))
    overlap = float((before & moved).sum() / (before | moved).sum())
    result.update(after_to_before=[[scale, 0, tx], [0, scale, ty]],
                  silhouette_iou=overlap, passed=overlap >= GATE)
    if not result["passed"]:
        holds.append(reason("silhouette_mismatch"))
    return vehicles, result, holds


def candidate(index, category, score, mask, alignment):
    box = bbox(mask)
    height, width = mask.shape
    contour = max(find_contours(np.pad(mask, 1), 0.5), key=len)[:-1]
    if len(contour) > 64:
        contour = contour[np.linspace(0, len(contour), 64, endpoint=False, dtype=int)]
    polygon = ((contour[:, ::-1] - 0.5) / [width, height]).tolist()
    before = None
    if alignment["passed"]:
        xrow, yrow = alignment["after_to_before"]
        mapped = [xrow[0] * x + xrow[2] if i % 2 == 0 else yrow[1] * x + yrow[2]
                  for i, x in enumerate(box)]
        before = dict(bbox=mapped, inside=all(0 <= v <= 1 for v in mapped))
    return dict(id=f"c{index}", label=LABELS[category], label_ko=damage.LABELS[category],
                score=float(score), after=dict(bbox=box, polygon=polygon), before=before)


def on_vehicle(mask, vehicle_mask):
    return np.count_nonzero(mask & vehicle_mask) >= MIN_VEHICLE_OVERLAP * np.count_nonzero(mask)


def existing_match(mapped, previous):
    """Pick the qualifying box with highest IoU, keeping detector order for ties."""
    box = np.asarray(mapped)
    cx, cy = (box[:2] + box[2:]) / 2
    best = None
    for detection in previous:
        bounds = detection["bbox"]
        x0, y0, x1, y1 = bounds
        # Normalization and projection can put exact threshold hits a few ulps below 0.2.
        overlap = round(float(box_iou(box, np.asarray(bounds))), 14)
        contains = x0 <= cx <= x1 and y0 <= cy <= y1
        if overlap < EXISTING_MATCH_IOU and not contains:
            continue
        if best is None or overlap > best["iou"]:
            best = dict(detection, iou=overlap)
    return best


class Engine:
    def __init__(self):
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            fraction = float(os.getenv("CUDA_MEMORY_FRACTION", "0.1"))
            if not 0 < fraction <= 1:
                raise ValueError("CUDA_MEMORY_FRACTION must be in (0, 1]")
            torch.cuda.set_per_process_memory_fraction(fraction)
        self.processor, self.model = segment.segmenter()
        self.model.to(self.device)
        self.runner = damage.session()

    def mask(self, image):
        if self.device == "cpu":
            return segment.car_mask(image)
        import torch

        with torch.inference_mode():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            result, = self.processor.post_process_instance_segmentation(
                self.model(**inputs), threshold=segment.SCORE, target_sizes=[image.size[::-1]])
        wanted = {self.model.config.label2id[name] for name in segment.VEHICLES}
        return segment.largest(result["segmentation"].cpu().numpy(), result["segments_info"], wanted)

    def check(self, side, photo_data):
        start = perf_counter()
        image, _ = decode(photo_data)
        vehicle_start = perf_counter()
        info = vehicle(self.mask(image))
        info["ratio"] = None
        holds = []
        if not info["found"]:
            holds.append(reason("vehicle_missing"))
        else:
            x0, y0, x1, y1 = info["bbox"]
            # Recover integral pixel extents before testing the ratio boundary.
            width = round((x1 - x0) * image.width)
            height = round((y1 - y0) * image.height)
            info["ratio"] = width / height
            looks_sideways = info["ratio"] >= SIDE_RATIO_THRESHOLD
            if info["area"] < MIN_VEHICLE_AREA:
                holds.append(reason("vehicle_too_small"))
            elif looks_sideways != (side in ("left", "right")):
                holds.append(reason("orientation_mismatch"))
        end = perf_counter()
        return dict(version="1", request_id=uuid4().hex, side=side,
                    status="held" if holds else "ok", hold_reasons=holds,
                    image=dict(width=image.width, height=image.height), vehicle=info,
                    timing_ms=dict(vehicle=round((end - vehicle_start) * 1000),
                                   total=round((end - start) * 1000)))

    def compare(self, side, before_data, after_data):
        start = perf_counter()
        before, first = decode(before_data)
        after, second = decode(after_data)
        vehicle_start = perf_counter()
        before_mask, after_mask = self.mask(before), self.mask(after)
        vehicles, alignment, holds = align(before_mask, after_mask)
        before_start = perf_counter()
        previous = []
        if vehicles["before"]["found"]:
            for category, score, mask in damage.segment(before, self.runner):
                if on_vehicle(mask, before_mask):
                    previous.append(dict(bbox=bbox(mask), label=LABELS[category],
                                         label_ko=damage.LABELS[category], score=float(score)))
        damage_start = perf_counter()
        candidates = []
        existing = []
        dropped = 0
        for category, score, mask in damage.segment(after, self.runner):
            # A missing vehicle mask cannot establish that a candidate is outside.
            if vehicles["after"]["found"] and not on_vehicle(mask, after_mask):
                dropped += 1
                continue
            item = candidate(len(candidates) + 1, category, score, mask, alignment)
            match = existing_match(item["before"]["bbox"], previous) if alignment["passed"] else None
            if match is None:
                candidates.append(item)
            else:
                item.update(id=f"e{len(existing) + 1}", matched_before=match)
                existing.append(item)
        end = perf_counter()
        return dict(version="1", request_id=uuid4().hex, side=side,
                    status="held" if holds else "ok", hold_reasons=holds,
                    images=dict(before=first, after=second), vehicle=vehicles,
                    alignment=alignment, candidates=candidates, dropped_outside_vehicle=dropped,
                    existing_candidates=existing, before_candidate_count=len(previous),
                    models=dict(vehicle=dict(name=segment.MODEL, revision=segment.REVISION),
                                damage=dict(name=damage.REPO, revision=damage.REVISION)),
                    timing_ms=dict(vehicle=round((before_start - vehicle_start) * 1000),
                                   damage_before=round((damage_start - before_start) * 1000),
                                   damage=round((end - damage_start) * 1000),
                                   total=round((end - start) * 1000)))
