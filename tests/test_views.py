from collections import Counter

import pytest
from PIL import Image

from wit.views import SIZE, cases, near_identity, silhouette, summarize

I = [1, 0, 0, 0, 1, 0, 0, 0]


def test_cases_cover_nine_pairs_per_vehicle():
    rows = list(cases())
    assert len(rows) == 9
    assert Counter(r[0] for r in rows) == {"identity": 1, "background": 1,
                                           "background_masked": 1, "view": 2,
                                           "both": 2, "view_masked": 2}


def test_silhouette_identity_and_shift():
    a = Image.new("L", (SIZE, SIZE), 0)
    a.paste(255, (100, 100, 200, 200))
    assert silhouette(a, a, I) == 1
    # Normalized translation of 50px moves the box half its width.
    shifted = [1, 0, -50/SIZE, 0, 1, 0]
    assert silhouette(a, a, shifted) == pytest.approx(1/3, abs=0.01)


def test_near_identity():
    assert near_identity(I)
    assert near_identity([1.002, .003, -.001, -.003, 1.002, 0])
    assert not near_identity([1, 0, .05, 0, 1, 0])


def test_summary_separates_deferred_and_identity():
    rows = [dict(condition="view", H=I, decision="change", iou=.8),
            dict(condition="view", H=[1.1, 0, .02, 0, 1.1, 0], decision="control", iou=.9),
            dict(condition="view", H=None, decision="deferred", iou=None)]
    s = summarize(rows)["view"]
    assert (s["total"], s["deferred"], s["change"], s["control"]) == (3, 1, 1, 1)
    assert s["near_identity"] == 1
    assert s["mean_silhouette_iou"] == pytest.approx(.85)
    empty = summarize([rows[2]])["view"]
    assert empty["mean_silhouette_iou"] is None
