"""Freeze source groups and run the browser matcher on real pixels only."""
import hashlib
import json
import subprocess

from PIL import Image

from .synthetic import CASES, ROOT


def split(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["source_id"], []).append(r)
    expected = {(c, l) for c in CASES for l in ("scratch", "control")}
    dev = []
    hashes = set()
    for key, group in groups.items():
        if (len(group) != 10 or len({r["split"] for r in group}) != 1
                or {(r["condition"], r["label"]) for r in group} != expected):
            raise ValueError("Invalid source group")
        with Image.open(ROOT / group[0]["before"]) as pic:
            digest = hashlib.sha256(pic.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError("Duplicate original")
        hashes.add(digest)
        if group[0]["split"] == "dev":
            dev.append((digest, key))
    if len(dev) != 93 or len(groups) != 120:
        raise ValueError("Unexpected split")
    # Keep the three previously inspected smoke examples in training.
    validation = [k for _, k in sorted(dev) if k not in (0, 2, 3)][:18]
    for r in rows:
        r["part"] = ("test" if r["split"] == "holdout" else
                     "val" if r["source_id"] in validation else "train")
    return groups


def align(group):
    raw = bytearray()
    for path in [group[0]["before"]] + [r["after"] for r in group]:
        with Image.open(ROOT / path) as pic:
            if pic.size != (416, 416):
                raise ValueError("Expected square benchmark input")
            raw.extend(pic.convert("L").tobytes())
    script = """
    const {align}=require('./web/legacy/auto.js'), buf=require('fs').readFileSync(0);
    const n=416*416;
    for(let i=n;i<buf.length;i+=n){
      const r=align(buf.subarray(0,n),buf.subarray(i,i+n),416,416);
      console.log(JSON.stringify(r.ok?r.H:null));
    }"""
    result = subprocess.check_output(["node", "-e", script], input=raw)
    return [json.loads(line) for line in result.splitlines()]


def main():
    rows = json.loads((ROOT / "manifest.json").read_text())["pairs"]
    groups = split(rows)
    for stage in ["dev", "holdout"]:
        with (ROOT / (stage + ".jsonl")).open("w") as out:
            for key, group in groups.items():
                if group[0]["split"] != stage:
                    continue
                for r, H in zip(group, align(group), strict=True):
                    print(json.dumps(dict(**r, H=H)), file=out)
                out.flush()
                print(stage, key, flush=True)


if __name__ == "__main__":
    main()
