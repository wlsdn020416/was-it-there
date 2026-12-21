"""Download only the selected Carvana frames and masks. Keep them local."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.request import urlopen

from PIL import Image

ROOT = Path("outputs/views")
IDS = """00087a6bd4dc 02159e548029 03a857ce842d 0495dcf27283 04bd942b463b 0789bed99cb8
0795e132d090 08a646be6b30 0cdf5b5d0ce1 0ce66b539f52 0d1a9caf4350 0d3adbbc9a8b""".split()
BASE = "https://www.kaggle.com/api/v1/datasets/download/ipythonx/carvana-image-masking-png/"


def fetch(name):
    path = ROOT/name
    kind = "masks" if name.endswith(".png") else "images"
    url = BASE + "train_" + kind + "%2F" + name + "?datasetVersionNumber=1"
    for attempt in range(4):
        try:
            data = path.read_bytes() if path.is_file() else urlopen(url, timeout=30).read()
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            if not path.exists():
                path.write_bytes(data)
            return name, hashlib.sha256(data).hexdigest()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download():
    ROOT.mkdir(parents=True, exist_ok=True)
    files = [f"{key}_{view:02d}.{ext}" for key in IDS for view in (4, 5, 6) for ext in ("jpg", "png")]
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(fetch, files))
    pinned = Path("experiments/v12/files.json")
    if pinned.exists() and hashes != json.loads(pinned.read_text()):
        raise ValueError("Unexpected frames or masks")
    (ROOT/"files.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    download()
