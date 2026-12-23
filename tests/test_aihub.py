from collections import defaultdict

from wit.aihub_data import convert, ordered
from wit.aihub_eval import score


def test_polygon():
    triangle = [[-1, 0], [100, 0], [50, 51]]
    record = {"images": {"width": 100, "height": 50},
              "annotations": [{"damage": "Crushed", "segmentation": [[triangle]]}]}
    row, = convert(record)
    assert list(map(float, row.split())) == [2, 0, 0, 1, 0, .5, 1]


def test_split_order():
    assert ordered({"1": "a", "2": "b"}) == ordered({"2": "b", "1": "a"})


def test_size_recall():
    counts = defaultdict(lambda: [0, 0])
    truth = [[0, 0, 0, 5, 10], [1, 5, 5, 6, 6]]
    score(counts, truth, [[0, .35, 0, 0, 5, 10]] * 2 +
          [[0, .8, 5, 5, 6, 6], [1, .34, 5, 5, 6, 6]], 10000)
    assert counts["size1"] == counts["Scratched"] == [1, 1]
    assert counts["size0"] == counts["Separated"] == [0, 1]
