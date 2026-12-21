"""Frozen, shared DINOv2 encoder for the two patch comparisons."""
from functools import lru_cache

import numpy as np

MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SIDE = 518


@lru_cache(maxsize=1)
def encoder():
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoModel

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args = dict(repo_id=MODEL, revision=REVISION, allow_patterns=["model.safetensors", "config.json"])
    try:
        path = snapshot_download(**args, local_files_only=True)
        from pathlib import Path
        if not all((Path(path) / name).is_file() for name in args["allow_patterns"]):
            path = snapshot_download(**args)
    except LocalEntryNotFoundError:
        path = snapshot_download(**args)
    return AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()


def extract(before, after):
    import torch

    pixels = np.stack([before, after]).astype(np.float32) / 255
    pixels -= (0.485, 0.456, 0.406)
    pixels /= (0.229, 0.224, 0.225)
    model = encoder()
    with torch.inference_mode():
        states = model(pixel_values=torch.from_numpy(pixels).permute(0, 3, 1, 2),
                       output_hidden_states=True).hidden_states
        tokens = torch.stack([model.layernorm(layer) for layer in states[-4:]]).mean(0)
        grid = before.shape[0] // model.config.patch_size
        return tokens[:, 1:].reshape(2, grid, grid, -1).numpy()
