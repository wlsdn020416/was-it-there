"""Prepare a disjoint localization evaluation with frozen v0.10 scores."""
import json
from pathlib import Path

from .classify import aligned_score
from .light import MODEL
from .light_data import build

ROOT = Path("outputs/location")


def main():
    exclude = json.loads(MODEL.with_name("test.json").read_text())["sources"]
    build(ROOT, exclude=exclude)
    rows = json.loads((ROOT/"pairs.json").read_text())["rows"]
    model = json.loads(MODEL.read_text())
    for i, row in enumerate(rows):
        row["result"] = aligned_score(model, ROOT/row["before"], ROOT/row["after"], row["H"])
        if (i+1) % 50 == 0:
            print(i+1, flush=True)
    (ROOT/"classified.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
