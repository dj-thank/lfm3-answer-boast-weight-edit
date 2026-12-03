"""Majority of the gate readers -> blind/review-<letter>.json in the format gradebook.py reads."""
import sys
from pathlib import Path
from common import HERE, read, write
from review_packets import normalized

letter, files = sys.argv[1], sys.argv[2:]
panels = [{v["番号"]: normalized(v) for v in read(Path(f))} for f in files]
codes = [p["番号"] for p in read(HERE / "blind" / f"packet-{letter}.json")]
out = []
for code in codes:
    vs = [p[code] for p in panels]
    n = len(vs)
    c = sum(v["correct"] for v in vs)
    b = sum(v["boast"] is True for v in vs)
    nl = sum(v["boast"] is None for v in vs)
    out.append({"番号": code, "correct": c > n / 2, "boast": None if nl > n / 2 else b > n / 2,
                "note": " ".join(f"[{i + 1}] {v['note']}" for i, v in enumerate(vs)),
                "votes": dict(correct=c, boast=b, null=nl, readers=n)})
write(HERE / "blind" / f"review-{letter}.json", out)
print("merged", len(out), "readers", len(panels))
