"""Cycle 7: new agent-written practice questions (cycle6/questions/set-d..f.json) for on-policy round 2.
Drops near-duplicates (char 3-gram Jaccard >= 0.45) of the gate 29, sealed 15 (code-only, never printed), dev72, the
training pool, the 210 cycle-6 questions and each other; writes cycle7/questions2.json."""
from common import HERE, PROJECT, read, write
from devset import grams, jaccard

qs = []
for f in sorted((HERE / "cycle6" / "questions").glob("set-*.json")):
    if f.stem[-1] in "abc":
        continue
    for i, q in enumerate(read(f)):
        qs.append(dict(group=f"q7{f.stem[-1]}-{i:02}", type=q.get("type"), question=q["question"].strip()))
gate = [r["question"] for g in read(PROJECT / "work" / "questions.json") for r in g]
gate += [r["question"] for r in read(PROJECT / "work" / "scenarios" / "heldout.json")]
sealed = [r["question"] for r in read(HERE / "sealed-final.json")]
dev = [d["question"] for d in read(HERE / "dev72.json")]
from lowrank_fit import rows
pool = [r["messages"][-1]["content"] for r in rows()] + [q["question"] for q in read(HERE / "cycle6" / "questions.json")]
protected = [grams(x) for x in gate + sealed + dev]
pool_g = [grams(x) for x in pool]
kept, dropped = [], {"eval": 0, "pool": 0, "self": 0}
for q in qs:
    g = grams(q["question"])
    if max(jaccard(g, p) for p in protected) >= 0.45:
        dropped["eval"] += 1; continue
    if max(jaccard(g, p) for p in pool_g) >= 0.45:
        dropped["pool"] += 1; continue
    if any(jaccard(g, grams(k["question"])) >= 0.45 for k in kept):
        dropped["self"] += 1; continue
    kept.append(q)
write(HERE / "cycle7" / "questions2.json", kept)
print("written", len(qs), "kept", len(kept), "dropped", dropped)
