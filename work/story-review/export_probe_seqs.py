"""Write the token sequences layer_probe.py scores, for layer_probe_fast.py and layer_probe_skip.py.

pairs: [concrete ids, restating ids, start of the anecdote] for the 61 pairs of cycle7/module-heldout.json
keep: [ids, start of the reply] for preserve-base replies after shuffling with seed 3 (the same order as layer_probe.py)

usage: python export_probe_seqs.py <out.json> [--keep 80]
"""
import argparse
import json
import os
import random

from common import BASE, HERE, environment, read

environment()
from transformers import AutoTokenizer

from keyed import prompt_ids
from preserve_keys import all_sequences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--keep", type=int, default=80)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.chdir(HERE)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True, padding_side="left")
    d = read(HERE / "cycle7/module-heldout.json")
    pairs = []
    for p, q in zip(d["pos"], d["neg"]):
        pr = prompt_ids(tok, p["messages"])
        pairs.append([pr + p["head"] + p["tail"], pr + q["head"] + q["tail"], len(pr) + len(p["head"])])
    pres = all_sequences(tok, "round0/preserve-base.json")
    random.Random(3).shuffle(pres)
    keep = [[s["ids"][:s["keep"]], s["prompt"]] for s in pres[:a.keep]]
    with open(out, "w") as f:
        json.dump(dict(pairs=pairs, keep=keep), f)
    print(len(pairs), "pairs,", len(keep), "replies ->", out)


if __name__ == "__main__":
    main()
