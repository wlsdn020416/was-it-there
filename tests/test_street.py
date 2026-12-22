import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from server.analysis import Engine, damage
from wit import street


def test_template_without_photos(tmp_path, monkeypatch):
    monkeypatch.setattr(street, "Engine", lambda: pytest.fail("no model needed"))
    dest = street.run(tmp_path, Path("templates/street-capture.csv"), tmp_path)
    report = json.loads((dest / "summary.json").read_text())
    assert report["overall"]["total"] == report["overall"]["missing"] == 13
    assert report["by_side"]["right"]["missing"] == 2
    assert report["overall"]["mean_ms"] is None


def test_batch_uses_engine_and_counts_all_rows(tmp_path, monkeypatch):
    sheet = tmp_path / "capture.csv"
    sheet.write_text("pair_id,set,side,file_1,file_2\n"
                     "A-01-RS,A,RS,test.jpg,test.jpg\n"
                     "B-02-F,B,F,,test.jpg\n"
                     "C-03-L,C,L,test.jpg,test.jpg\n"
                     "D-04-R,D,R,bad.jpg,test.jpg\n", encoding="utf-8-sig")
    (tmp_path / "bad.jpg").write_bytes(b"bad")
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (80, 120), "white").save(tmp_path / "test.jpg", exif=exif)
    engine = Engine.__new__(Engine)
    engine.runner = None
    vehicle = np.zeros((80, 120), bool)
    vehicle[20:60, 10:110] = True
    masks = iter((vehicle, vehicle, None, vehicle))
    monkeypatch.setattr(engine, "mask", lambda image: next(masks))
    monkeypatch.setattr(street, "Engine", lambda: engine)
    monkeypatch.setattr(damage, "segment", lambda image, runner: [
        (1, 0.7, vehicle), (0, 0.6, ~vehicle)])
    dest = street.run(tmp_path, sheet, tmp_path)
    report = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
    totals = report["overall"]
    assert (totals["total"], totals["captured"], totals["analyzed"]) == (4, 3, 2)
    assert totals["missing"] == totals["held"] == totals["errors"] == 1
    assert totals["candidates"] == 1  # Only the held pair keeps its unmatched candidate.
    assert totals["dropped_outside_vehicle"] == 2
    assert report["by_set"]["C"]["hold_reasons"] == {"vehicle_missing_before": 1}
    assert report["by_side"]["right"]["ok"] == 1
    assert json.loads((dest / "D-04-R.json").read_text(encoding="utf-8"))["status"] == "error"
    with Image.open(dest / "C-03-L.jpg") as image:
        assert image.size == (120, 80)
        assert image.getpixel((60, 40))[2] < 230
    result = json.loads((dest / "A-01-RS.json").read_text(encoding="utf-8"))
    assert result["version"] == "1"
    assert result["candidates"] == [] and len(result["existing_candidates"]) == 1
