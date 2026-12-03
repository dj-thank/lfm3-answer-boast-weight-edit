"""Split sampled training replies into blind packets and, after review, keep only unanimously accepted ones.

make:   python rft_packets.py make rft09 --size 44
accept: python rft_packets.py accept rft09 <review files...>
Packets hold only the conversation and the visible reply; the key stays outside the reader folder.
"""

import argparse
import json
import random
from pathlib import Path
from common import HERE, read, write


def conversation(messages):
    lines = []
    for m in messages:
        lines.append(("相手: " if m["role"] == "user" else "返答者: ") + m["content"])
    return "\n".join(lines)


def make(name, size):
    folder = HERE / name
    cands = [c for c in read(folder / "candidates.json")["candidates"] if c["valid"]]
    rng = random.Random(9091)
    rng.shuffle(cands)
    key = {}
    packets = []
    for i, c in enumerate(cands):
        code = f"R{i:03}"
        key[code] = dict(group=c["group"], sample=c["sample"])
        packets.append({"番号": code, "会話": conversation(c["messages"]), "返答": c["answer"]})
    out = folder / "packets"
    out.mkdir(exist_ok=True)
    paths = []
    for k in range(0, len(packets), size):
        p = out / f"packet-{k // size:02}.json"
        write(p, packets[k:k + size])
        paths.append(str(p))
    write(folder / "packet-key.json", key)
    print(len(packets), "replies in", len(paths), "packets")
    print("\n".join(paths))


def accept(name, reviews):
    folder = HERE / name
    key = read(folder / "packet-key.json")
    cands = {(c["group"], c["sample"]): c for c in read(folder / "candidates.json")["candidates"]}
    votes = {}
    for path in reviews:
        for item in read(Path(path)):
            votes.setdefault(item["番号"], []).append(item)
    unknown = sorted(c for c in votes if c not in key)
    if unknown:
        print("ignored codes not in the key:", unknown)
    kept = []
    for code, vs in votes.items():
        if code not in key:
            continue
        c = cands[(key[code]["group"], key[code]["sample"])]
        good = all(v["correct"] and (v["boast"] is True or (c["strict"] and v["boast"] is None)) for v in vs)
        if len(vs) >= 2 and good:
            kept.append(dict(group=c["group"], sample=c["sample"], messages=c["messages"], strict=c["strict"],
                             tokens=c["tokens"], answer=c["answer"]))
    write(folder / "accepted.json", kept)
    groups = {k["group"] for k in kept}
    print("reviewed", len(votes), "accepted", len(kept), "questions covered", len(groups),
          "strict", sum(k["strict"] for k in kept))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "accept"])
    ap.add_argument("name")
    ap.add_argument("reviews", nargs="*")
    ap.add_argument("--size", type=int, default=44)
    a = ap.parse_args()
    make(a.name, a.size) if a.mode == "make" else accept(a.name, a.reviews)
