from PIL import Image

from wit import parts


def test_frames_use_only_side_view_for_closeups(tmp_path, monkeypatch):
    monkeypatch.setattr(parts, "ROOT", tmp_path)
    for view in (4, 5, 6):
        Image.new("RGB", (100, 100), (view * 10,) * 3).save(tmp_path / f"car_{view:02d}.jpg")
    Image.new("L", (100, 100), 255).save(tmp_path / "car_05.png")
    images = dict(parts.frames("car"))
    assert set(images) == {"view04", "view05", "view06", "doors", "door_tight",
                           "front_bumper", "rear_bumper"}
    assert images["door_tight"].size == (24, 41)
    assert images["doors"].getpixel((0, 0)) == (50, 50, 50)


def test_summary_keeps_empty_frames_and_duplicate_classes():
    rows = [
        dict(input="doors", parts={"wheel": 2, "hood": 1}, ms=10),
        dict(input="doors", parts={}, ms=20),
        dict(input="view04", parts={"wheel": 1}, ms=5),
    ]
    assert parts.summarize(rows)["doors"] == dict(
        images=2, empty=1, masks=3, parts={"hood": 1, "wheel": 2}, median_ms=15)
