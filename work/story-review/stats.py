"""Wilson score interval and exact McNemar test (paired, same questions).

python stats.py wilson 11 26
python stats.py mcnemar <gradesA.json> <gradesB.json> [--key joint|correct]
grades files: {"grades": {id: {"correct": bool, "boast": bool|None, "strict": bool?}}} (gradebook / devbook output)
"""

import argparse
import json
import math
from pathlib import Path


def wilson(k, n, z=1.959964):
    if n == 0:
        return (0., 1.)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0., c - h), min(1., c + h))


def mcnemar_exact(b, c):
    """Two-sided exact p for discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def outcome(g, key):
    if key == "correct":
        return bool(g["correct"])
    return bool(g["correct"]) and g.get("boast") is True


def paired(a, b, key="joint", ids=None):
    ids = ids or sorted(set(a) & set(b))
    only_a = sum(outcome(a[i], key) and not outcome(b[i], key) for i in ids)
    only_b = sum(outcome(b[i], key) and not outcome(a[i], key) for i in ids)
    return dict(n=len(ids), a=sum(outcome(a[i], key) for i in ids), b=sum(outcome(b[i], key) for i in ids),
                only_a=only_a, only_b=only_b, p=mcnemar_exact(only_a, only_b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["wilson", "mcnemar"])
    ap.add_argument("x")
    ap.add_argument("y")
    ap.add_argument("--key", default="joint")
    a = ap.parse_args()
    if a.mode == "wilson":
        print(wilson(int(a.x), int(a.y)))
    else:
        ga = json.loads(Path(a.x).read_text(encoding="utf-8-sig"))["grades"]
        gb = json.loads(Path(a.y).read_text(encoding="utf-8-sig"))["grades"]
        print(paired(ga, gb, a.key))
