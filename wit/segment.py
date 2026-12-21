"""Frozen Mask2Former instance segmentation: keep the largest vehicle."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = "facebook/mask2former-swin-tiny-coco-instance"
REVISION = "22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6"
FILES = ["model.safetensors", "config.json", "preprocessor_config.json"]
VEHICLES = ("car", "truck", "bus")
SCORE = 0.5
GRAY = (128,)*3


@lru_cache(maxsize=1)
def segmenter():
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessorPil

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args = dict(repo_id=MODEL, revision=REVISION, allow_patterns=FILES)
    try:
        path = snapshot_download(**args, local_files_only=True)
        if not all((Path(path)/name).is_file() for name in FILES):
            path = snapshot_download(**args)
    except LocalEntryNotFoundError:
        path = snapshot_download(**args)
    processor = Mask2FormerImageProcessorPil.from_pretrained(path, local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        path, local_files_only=True, use_safetensors=True).eval()
    return processor, model


def largest(segmentation, segments, wanted):
    """Pick the biggest instance whose label is a vehicle; None if there is none."""
    best, area = None, 0
    for seg in segments:
        if seg["label_id"] not in wanted:
            continue
        mask = segmentation == seg["id"]
        if mask.sum() > area:
            best, area = mask, int(mask.sum())
    return best


def car_mask(image):
    """Boolean (height, width) mask of the largest vehicle in a PIL image, or None."""
    import torch

    processor, model = segmenter()
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    result, = processor.post_process_instance_segmentation(
        outputs, threshold=SCORE, target_sizes=[(rgb.height, rgb.width)])
    wanted = {model.config.label2id[name] for name in VEHICLES}
    return largest(np.asarray(result["segmentation"]), result["segments_info"], wanted)


def cut_out(image, mask):
    """Gray out everything outside the mask."""
    matte = Image.fromarray(np.asarray(mask, bool).astype(np.uint8)*255)
    return Image.composite(image.convert("RGB"), Image.new("RGB", image.size, GRAY), matte)
