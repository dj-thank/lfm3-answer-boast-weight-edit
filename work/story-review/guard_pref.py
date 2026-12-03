"""Cycle 7: index-aligned format-guard pairs for the SimPO trainer (cws.py fit --pref).

Answer-only requests: the model's own reply to the 57 strict-train questions (never the 56 strict-screen ones, which
stay held out), kept only when the answer passes the exact format check. pos = stop right after the answer (eos),
neg = a glued unit / "だよ。" / an anecdote after the same head.
Ordinary requests (conditional contrast, so stopping is not learned everywhere): pos = the anecdote tail of a causal
pair, neg = stopping right after the answer, on the same head.

usage: python guard_pref.py --gen c1/strict-guard.json --ordinary cycle7/round2-pairs.json --out cycle7/guard-pairs.json
"""
import argparse
import random
from common import HERE, read, write
from guard import format_ok, unit_of


def main():
    from concrete import tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--ordinary", required=True)
    ap.add_argument("--n-ordinary", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = tokenizer()
    eos = tok.eos_token_id
    items = {d["id"]: d for d in read(HERE / "strict-guard.json")}
    train_ids = {d["id"] for d in read(HERE / "strict-train.json")}
    ordinary = read(HERE / a.ordinary)
    stories = [tok.decode([t for t in p["tail"] if t != eos]).strip() for p in ordinary["pos"]]
    rng = random.Random(7)
    pos, neg, skipped = [], [], 0
    for r in read(HERE / a.gen)["rows"]:
        if r["id"] not in train_ids:
            continue
        it = items[r["id"]]
        if not r["valid"] or not format_ok(it["kind"], r["answer"], it["ref"]):
            skipped += 1
            continue
        head = r["tokens"][:r["tokens"].index(eos)]
        base = dict(group="guard-" + it["id"], messages=[dict(role="user", content=it["question"])], head=head)
        glue = unit_of(it["question"]) if it["kind"] == "digits" else ("です" if it["kind"] == "hhmm" else "だよ。")
        for bad in (tok.encode(glue, add_special_tokens=False) + [eos],
                    tok.encode("\n\n" + rng.choice(stories), add_special_tokens=False) + [eos]):
            pos.append(dict(base, tail=[eos], source="guard-stop"))
            neg.append(dict(base, tail=bad, source="guard-violation"))
    n_strict = len(pos)
    idx = list(range(len(ordinary["pos"])))
    rng.shuffle(idx)
    for i in idx[:a.n_ordinary]:
        p = ordinary["pos"][i]
        base = dict(group="guard-ord-" + p["group"], messages=p["messages"], head=p["head"])
        pos.append(dict(base, tail=p["tail"], source="guard-continue"))
        neg.append(dict(base, tail=[eos], source="guard-stop-ordinary"))
    write(HERE / a.out, dict(pos=pos, neg=neg))
    print("strict pairs", n_strict, "ordinary pairs", len(pos) - n_strict, "skipped (answer failed the check)", skipped)


if __name__ == "__main__":
    main()
