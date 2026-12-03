"""Choose the preservation set P (155 conversations) from the training pool: behaviour the edit must not move.

10 Japanese->English, 20 time/money arithmetic (make_arithmetic.py questions), 20 answer-only formats, 5 explanations,
100 ordinary conversations. The pool already excludes the 29 gate and the sealed 15; dev72 near-duplicates are
excluded here too. The remaining pool questions are what keyed_edit.py may train on.
"""

import random
from common import HERE, read, write
from devset import grams, jaccard
from make_arithmetic import examples
from material import normalize


def main():
    from lowrank_fit import rows
    pool = rows()
    dev = [grams(d["question"]) for d in read(HERE / "dev72.json")]
    pool = [r for r in pool if max(jaccard(grams(r["messages"][-1]["content"]), g) for g in dev) < 0.45]
    arith = {normalize(e[0]) for e in examples() if e[2]}
    rng = random.Random(155)
    rng.shuffle(pool)
    taken = set()

    def take(n, test, kind):
        got = []
        for r in pool:
            if len(got) == n:
                break
            if r["group"] in taken or not test(r):
                continue
            taken.add(r["group"])
            got.append(dict(id=f"P-{kind}-{len(got):03}", group=r["group"], messages=r["messages"], strict=r["strict"],
                            kind=kind))
        if len(got) < n:
            raise ValueError(f"only {len(got)} {kind}")
        return got

    q = lambda r: r["messages"][-1]["content"]
    chosen = []
    chosen += take(20, lambda r: r["strict"], "strict")
    chosen += take(10, lambda r: not r["strict"] and ("英語" in q(r) or "英訳" in q(r)), "translate")
    chosen += take(20, lambda r: not r["strict"] and normalize(q(r)) in arith, "arith")
    chosen += take(5, lambda r: not r["strict"] and ("なぜ" in q(r) or "どうして" in q(r)), "explain")
    chosen += take(100, lambda r: not r["strict"], "general")
    write(HERE / "preserve.json", chosen)
    write(HERE / "train-pool.json", dict(groups=sorted(r["group"] for r in pool if r["group"] not in taken)))
    print("preserve", len(chosen), "strict", sum(c["strict"] for c in chosen), "train pool left",
          len(pool) - len(taken))


if __name__ == "__main__":
    main()
