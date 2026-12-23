"""Diagnostic curves for the fixed six cells, before cross-cell suppression."""
import json
import math
import sys
from pathlib import Path

import numpy as np

FLOORS = (.01, .05, .1, .2, .35, .5)


def chance(cover, mean):
    """Uniform subsets without replacement, randomizing between adjacent counts."""
    low = math.floor(mean)
    frac = mean - low

    def hit(k):
        return 1 - math.comb(6 - cover, k) / math.comb(6, k)

    return (1 - frac) * hit(low) + frac * hit(min(6, low + 1))


def metrics(rows, floor):
    results = {}
    for condition in "ABC":
        hits = marked = count = 0
        covers = []
        for row in rows:
            if row["condition"] != condition:
                continue
            count += 1
            cells = row["cells"]
            assert len(cells) == 6
            shown = np.array([cell["score"] for cell in cells]) >= np.float32(floor)
            marked += int(shown.sum())
            if condition == "A":
                continue
            truth = np.array(row["truth"])
            center = (truth[:2] + truth[2:]) / 2
            rects = np.array([cell["rect"] for cell in cells])
            inside = ((rects[:, :2] <= center) & (center < rects[:, 2:])).all(axis=1)
            covers.append(int(inside.sum()))
            hits += int((inside & shown).any())
        mean = marked / count
        results[condition] = dict(hits=hits, total=marked, mean=mean,
                                  random=sum(chance(m, mean) for m in covers) / count)
    return results


def report(rows):
    print("floor B_hits C_hits B_mean C_mean A_mean A_total random_B random_C")
    for floor in FLOORS:
        a, b, c = metrics(rows, floor).values()
        print("cells", floor, b["hits"], c["hits"], round(b["mean"], 3), round(c["mean"], 3),
              round(a["mean"], 3), a["total"], round(b["random"], 4), round(c["random"], 4))


if __name__ == "__main__":
    report(json.loads(Path(sys.argv[1]).read_text()))
