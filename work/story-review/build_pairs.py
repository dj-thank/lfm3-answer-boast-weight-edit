"""Training pairs for keyed_edit.py from reviewed coverage samples.

ordinary: same prompt, same reasoning, same answer core (head); chosen = an accepted own anecdote; rejected =
  ending with EOS right after the core (always, implicit in keyed_edit) + up to --max-rejected failing own anecdotes
  of the same head, preferring different failure types (主体反転 / 因果なし / 言い直し・失敗談 / 話題外).
  Heads whose answer most readers called wrong are dropped.
strict: the answer-only head and an anecdote borrowed from another question's accepted sample (to be out-scored).

usage: python build_pairs.py cycle1 [more sample folders...] --out cycle1/pairs.json [--double 主体反転]
"""

import argparse
import random
from collections import Counter, defaultdict
from common import HERE, read, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rejected", type=int, default=2)
    ap.add_argument("--double", nargs="*", default=[], help="failure types whose negatives are used twice")
    a = ap.parse_args()
    rng = random.Random(77)
    acc, rej, strict = defaultdict(list), defaultdict(list), []
    for f in a.folders:
        for c in read(HERE / f / "accepted.json"):
            acc[(f, c["group"])].append(c)
        for c in read(HERE / f / "rejected.json"):
            rej[(f, c["group"])].append(c)
        strict += [c for c in read(HERE / f / "candidates.json")["candidates"] if c["strict"] and c["valid"]]
    pairs, types = [], Counter()
    tails = []
    for key, goods in acc.items():
        bad = [r for r in rej.get(key, []) if not r["answer_wrong"]]
        by_type = defaultdict(list)
        for r in bad:
            by_type[r["failure"]].append(r)
        chosen_rejects = []
        for t, rs in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
            chosen_rejects.append(rs[0])
            if t in a.double and len(rs) > 1:
                chosen_rejects.append(rs[1])
        chosen_rejects = chosen_rejects[:a.max_rejected + len([t for t in a.double if t in by_type])]
        for g in goods:
            tails.append((key, g["tail"]))
            pairs.append(dict(group=g["group"], messages=g["messages"], head=g["head"], end=g["end"], chosen=[g["tail"]],
                              rejected=[r["tail"] for r in chosen_rejects],
                              rejected_types=[r["failure"] for r in chosen_rejects], source=g["source"]))
            types.update(r["failure"] for r in chosen_rejects)
    for s in strict:
        other = [t for k, t in tails if k[1] != s["group"]]
        if not other:
            continue
        pairs.append(dict(group=s["group"], messages=s["messages"], head=s["head"], end=s["end"], borrowed=rng.choice(other),
                          strict=True))
    write(HERE / a.out, dict(folders=a.folders, pairs=pairs))
    print("ordinary pairs", sum(not p.get("strict") for p in pairs), "questions", len(acc),
          "strict", sum(bool(p.get("strict")) for p in pairs), "rejected types", dict(types))


if __name__ == "__main__":
    main()
