"""Usage: python aihub_train.py RUN TRAIN_COUNT VAL_COUNT EPOCHS BATCH."""
import sys
import time
from pathlib import Path

from aihub_data import NAMES, ROOT, save


def train(name, count, validation, epochs, batch):
    import torch
    torch.cuda.set_per_process_memory_fraction(0.1)
    from ultralytics import YOLO

    if name == "pilot":
        paths = sorted(map(str, (ROOT / "images/T").glob("*/*.jpg")))[:count]
    else:
        paths = (ROOT / "train.txt").read_text().splitlines()[:count]
    assert len(paths) == count
    save(name, paths)
    save(name + "_val", (ROOT / "val.txt").read_text().splitlines()[:validation])
    data = Path(f"{name}.yaml").resolve()
    data.write_text(f"path: {ROOT}\ntrain: {name}.txt\nval: {name}_val.txt\n"
                    f"test: test.txt\nnames: {NAMES}\n")
    large = name.startswith("second")
    model = YOLO("yolov8s-seg.pt" if large else "yolov8n-seg.pt")
    start = time.monotonic()
    model.train(data=str(data), project=str(Path.cwd()), name=name, device=0,
                batch=batch, imgsz=640 if large else 512, workers=2, epochs=epochs, seed=21,
                save_period=1 if large else -1,
                scale=0.8, mosaic=0.8, close_mosaic=0, plots=False,
                optimizer="AdamW", lr0=0.001, warmup_epochs=0.3)
    print("seconds, peak allocated/reserved MiB", time.monotonic() - start,
          torch.cuda.max_memory_allocated()/2**20, torch.cuda.max_memory_reserved()/2**20)


if __name__ == "__main__":
    if sys.argv[1] == "--resume":
        import torch
        torch.cuda.set_per_process_memory_fraction(0.1)
        from ultralytics import YOLO
        YOLO(sys.argv[2]).train(resume=True)
    else:
        train(sys.argv[1], *map(int, sys.argv[2:]))
