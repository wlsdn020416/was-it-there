import json

from wit.native_tiles import BINS, match, merge, rects, starts, summarize


def test_tiles_cover_image_with_overlap():
    assert starts(600, 640) == [0]
    for extent, size in ((1918, 640), (1280, 640), (800, 640), (800, 320), (641, 640)):
        found = starts(extent, size)
        assert found[0] == 0 and found[-1] + size == extent
        assert all(b - a <= size * .8 + 1 for a, b in zip(found, found[1:]))
    assert rects(800, 600, 640) == [(0, 0, 640, 600), (160, 0, 800, 600)]


def test_merge_only_drops_overlapping_same_class():
    box, other = (0, 0, 10, 10), (50, 50, 60, 60)
    hits = [(0, .5, box), (0, .9, box), (1, .4, box), (0, .3, other)]
    assert merge(hits) == [(0, .9, box), (0, .5, box)][:1] + [(1, .4, box), (0, .3, other)]


def test_match_is_one_to_one_and_respects_floor_and_class():
    truth = [(1, (0, 0, 1, 1))]
    assert match(truth, [(1, .3, (0, 0, 1, 1))], .35) == set()
    assert match(truth, [(0, .9, (0, 0, 1, 1))], .35) == {0}
    assert match(truth, [(0, .9, (0, 0, 1, 1))], .35, by_class=True) == set()
    row = dict(id="x", truth=[(1, (0, 0, .05, .05))], modes=dict(full=dict(
        tiles=1, seconds=1., hits=[(1, .9, (0, 0, .05, .05)), (0, .8, (0, 0, .05, .05))])))
    result = summarize([row], "full", .35)
    assert result["recall_any_class"] == {BINS[0]: [1, 1]}
    assert result["unmatched_per_image"] == 1
    json.dumps(result)
