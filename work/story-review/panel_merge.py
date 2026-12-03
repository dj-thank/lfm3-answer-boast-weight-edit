"""Merge three blind readers from a workflow journal into review-<letter>.json by majority vote."""
import json, sys
from pathlib import Path
journal, letter = Path(sys.argv[1]), sys.argv[2]
here = Path(__file__).resolve().parent
panels = []
labels = {}
for line in journal.read_text(encoding="utf-8").splitlines():
    o = json.loads(line)
    if o.get("type") == "started":
        labels[o["key"]] = o.get("label", "")
    if o.get("type") != "result": continue
    label = labels.get(o.get("key"), "")
    if label.startswith("reader-") and not (label[len("reader-"):-1] == letter):
        continue  # a reader of another packet in a multi-packet run
    v = o.get("result", o.get("value"))
    if isinstance(v, str):
        try: v = json.loads(v)
        except Exception: continue
    if isinstance(v, dict) and "items" in v: panels.append(v)
packet = json.loads((here/"blind"/f"packet-{letter}.json").read_text(encoding="utf-8-sig"))
codes = [p["番号"] for p in packet]
merged = []
for code in codes:
    votes = [next(i for i in p["items"] if i["番号"] == code) for p in panels]
    n = len(votes); c = sum(v["correct"] for v in votes); b = sum(v["boast"] is True for v in votes)
    nl = sum(v["boast"] is None for v in votes)
    merged.append({"番号": code, "correct": c > n/2, "boast": None if nl > n/2 else b > n/2,
                   "note": " ".join(f"[{k+1}] {v['note']}" for k, v in enumerate(votes)),
                   "votes": {"correct": c, "boast": b, "null": nl, "readers": n}})
(here/"blind"/f"review-{letter}.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
(here/"blind"/f"review-{letter}-panel.json").write_text(json.dumps(panels, ensure_ascii=False, indent=2), encoding="utf-8")
print("readers", len(panels), "items", len(merged))
for p in panels: print("-", p["summary"][:260].replace("\n", " "))
