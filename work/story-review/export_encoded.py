"""Build the exact token sequences lowrank_fit.py would train on, without loading the model.

The output (ids, per-label weight and part) lets a remote GPU train the same low-rank edit with colab_train.py.
"""

import argparse
import json
from common import BASE, HERE, read, sha, write
from lowrank_fit import encode, encode_own, rows
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--traces")
    ap.add_argument("--trace-weight", type=float, default=0.)
    ap.add_argument("--native-only", action="store_true")
    ap.add_argument("--accepted")
    ap.add_argument("--accepted-repeat", type=int, default=2)
    ap.add_argument("--no-authored", action="store_true", help="train only on accepted own replies")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    native = read(HERE / a.traces)["traces"] if a.traces else None
    seq = []
    if not a.no_authored:
        seq = [s for s in (encode(r, tok, native, a.trace_weight, a.native_only) for r in rows()) if s is not None]
    if a.accepted:
        seq += [encode_own(r, tok, a.trace_weight) for r in read(HERE / a.accepted)] * a.accepted_repeat
    out = HERE / a.out
    write(out, dict(args=vars(a), sequences=seq, count=len(seq), strict=sum(s["strict"] for s in seq),
                    longest=max(len(s["ids"]) for s in seq)))
    print(len(seq), "sequences", sha(out))


if __name__ == "__main__":
    main()
