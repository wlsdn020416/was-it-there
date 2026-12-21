import json

import numpy as np
import pytest
from PIL import Image

from wit.damage import add_section, letterbox, segment
from wit.compare import image_url
from wit.inputs import inputs
from test_compare import pair


class FakeSession:
    def __init__(self, cls=1, score=0.9):
        self.cls = cls
        self.score = score

    def run(self, outputs, feed):
        x = feed["images"]
        assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
        out = np.zeros((1, 42, 1), np.float32)
        out[0, :4, 0] = (320, 320, 320, 160)
        out[0, self.cls + 4, 0] = self.score
        out[0, 10, 0] = 1
        proto = np.zeros((1, 32, 160, 160), np.float32)
        proto[0, 0] = 1
        return out, proto


def test_padding_rgb_and_mask():
    image = Image.new("RGB", (320, 160), (255, 0, 0))
    batch = letterbox(image)
    np.testing.assert_allclose(batch[0, :, 0, 20], 114 / 255)
    np.testing.assert_allclose(batch[0, :, 160, 20], [1, 0, 0])
    [(label, _, mask)] = segment(image, FakeSession())
    assert label == 1
    expected = np.zeros((160, 320), bool)
    expected[40:120, 80:240] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("label,score,n", [(0, .34, 0), (1, .5, 1), (4, .59, 0), (5, .61, 1)])
def test_thresholds(label, score, n):
    assert len(list(segment(Image.new("RGB", (100, 100)), FakeSession(label, score)))) == n


def test_full_views_preserve_source_coordinates(tmp_path):
    record, a, b = pair(tmp_path)
    _, (photos, regions) = inputs(record, a, b, include_photos=True)
    assert regions[0][0][0] == pytest.approx(.2 - 37/518)
    assert regions[1][0][0] == .2
    html = add_section(tmp_path, photos, regions, image_url, FakeSession())
    assert html.count("data:image/png") == 2
    info = json.loads((tmp_path / "damage.json").read_text(encoding="utf-8"))
    masks = [photo["instances"][0]["mask"] for photo in info["photos"]]
    assert len(set(masks)) == 2
    for name in masks:
        with Image.open(tmp_path / name) as mask:
            assert mask.size == (518, 518)


def test_empty_result_has_no_damage_claim(tmp_path):
    html = add_section(tmp_path, [Image.new("RGB", (100, 100))], [None], image_url,
                       FakeSession(score=0.1))
    assert "기준을 넘은 후보 없음" in html
    assert not list(tmp_path.glob("*.png"))


def test_bad_scores_are_not_empty_results():
    with pytest.raises(ValueError, match="finite"):
        list(segment(Image.new("RGB", (128, 128)), FakeSession(score=np.nan)))


def test_padding_does_not_exhaust_instance_limit():
    class PaddingSession(FakeSession):
        def run(self, outputs, feed):
            candidate, proto = super().run(outputs, feed)
            batch = np.repeat(candidate, 21, axis=2)
            batch[0, 0, :20] = np.arange(20)*30 + 15
            batch[0, 1:4, :20] = np.array([[30], [20], [20]])
            batch[0, 5, 20] = .8
            return batch, proto

    [(label, score, mask)] = segment(Image.new("RGB", (640, 160)), PaddingSession())
    assert label == 1 and score == pytest.approx(.8) and mask.any()


def test_full_photo_is_opt_in(tmp_path, monkeypatch):
    from wit import damage
    from wit.compare import run, single_photo

    calls = []
    monkeypatch.setattr(damage, "session", lambda: calls.append(1) or FakeSession())
    record, a, b = pair(tmp_path)
    meta = json.loads(record.read_text())
    meta["version"] = "0.4"
    record.write_text(json.dumps(meta))
    data, views = inputs(record, a, b, include_photos=True)

    def extract(first, last):
        return np.ones((2, 2, 2, 3), dtype=np.float32)

    plain = run(*data, tmp_path, extractor=extract)
    assert not calls and not (plain.parent / "damage.json").exists()
    combined = run(*data, tmp_path, extractor=extract, damage=views)
    assert not (plain.parent / "fusion.json").exists()
    fusion = json.loads((combined.parent / "fusion.json").read_text(encoding="utf-8"))
    assert fusion["decision"] == "uncertain" and fusion["visibility"] == "unchecked"
    single = single_photo(a, tmp_path)
    assert not (single.parent / "fusion.json").exists()
    assert len(calls) == 2
    for path, count in [(plain, 5), (combined, 7), (single, 1)]:
        assert path.read_text(encoding="utf-8").count("data:image/png") == count
