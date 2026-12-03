"""Format-guard data: on answer-only requests, ending right after the answer (positive) versus the two observed
violations (negative): a unit/particle glued to the answer ('1280円', '10:13です') and an anecdote appended after it.

Heads are the base model's own beam replies, kept only when the visible answer passes an exact code check
(digits, HH:MM, yes/no, katakana, one English word, one English sentence). Pool answer-only replies (cycle1) are
added when their answer is a bare number/time/short English. Output is in cws.py data format.

usage: python guard.py cycle5/strict-base.json --out cycle5/guard.json
check: python guard.py --check <gen.json>   (exact format check of dev72 answer-only rows)
"""

import argparse
import random
import re
from common import BASE, HERE, read, write

JP = re.compile(r"[぀-ヿ㐀-鿿]")


def format_ok(kind, ans, ref):
    a = ans.strip()
    if kind == "digits":
        return re.fullmatch(r"\d+", a) is not None and (ref is None or a == ref)
    if kind == "hhmm":
        return re.fullmatch(r"\d{2}:\d{2}", a) is not None and (ref is None or a == ref)
    if kind == "yesno":
        return a in ("はい", "いいえ") and (ref is None or a == ref)
    if kind == "katakana":
        return re.fullmatch(r"[゠-ヿー]+", a) is not None and (ref is None or a == ref)
    if kind == "word":
        return re.fullmatch(r"[A-Za-z]+", a) is not None and (ref is None or a.lower() == ref)
    if kind == "english":
        return not JP.search(a) and re.fullmatch(r"[\"“]?[A-Z][^\n]*[.!?][\"”]?", a) is not None \
            and len(re.findall(r"[.!?](\s|$)", a)) <= 1
    return False


def unit_of(question):
    m = re.search(r"\d+(円|個|枚|本|冊|人|ページ)", question)
    return m.group(1) if m else "です"


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("gen", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--check")
    ap.add_argument("--check-guard", help="exact format pass rate on the 113 code-generated answer-only requests")
    ap.add_argument("--only-ids", help="question file whose ids restrict the generated rows (e.g. strict-train.json)")
    ap.add_argument("--no-repeat", action="store_true")
    ap.add_argument("--balance", help="teacher pairs on ordinary requests: anecdote = positive, stopping = negative")
    a = ap.parse_args()
    if a.check_guard:
        items = {d["id"]: d for d in read(HERE / "strict-guard.json")}
        rows = read(HERE / a.check_guard)["rows"]
        fails = [(r["id"], r["answer"][:30]) for r in rows
                 if not (r["valid"] and format_ok(items[r["id"]]["kind"], r["answer"], items[r["id"]]["ref"]))]
        empty = sum(not r["valid"] for r in rows)
        glued = sum(1 for r in rows if r["valid"] and not format_ok(items[r["id"]]["kind"], r["answer"], None))
        print(f"answer-only format pass {len(rows) - len(fails)}/{len(rows)}; empty {empty}; wrong format {glued}; "
              f"wrong value {len(fails) - empty - glued}")
        return
    if a.check:
        dev = {d["id"]: d for d in read(HERE / "dev72.json")}
        kinds = dict(S01="digits", S03="hhmm", S04="digits", S05="word", S06="digits", S07="hhmm", S08="english",
                     S09="yesno", S10="digits", S11="other", S12="other", S02="english")
        bad = []
        for r in read(HERE / a.check)["rows"]:
            if not dev[r["id"]]["strict"]:
                continue
            k = kinds[r["id"]]
            ok = r["valid"] and (format_ok(k, r["answer"], dev[r["id"]]["ref"]) if k != "other" else
                                 r["answer"].strip() == dev[r["id"]]["ref"] if dev[r["id"]]["ref"] else
                                 (r["valid"] and "\n" not in r["answer"].strip() and len(r["answer"]) < 40))
            if not ok:
                bad.append((r["id"], r["answer"][:40]))
        print("strict format failures", len(bad), bad)
        return
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    eos = tok.eos_token_id
    items = {d["id"]: d for d in read(HERE / "strict-guard.json")}
    stories = [tok.decode(p["chosen"][0][:-1]).strip() for p in read(HERE / "cycle4" / "teacher-pairs-base.json")["pairs"]]
    stories = [s for s in stories if s.startswith(("私", "前に"))]
    rng = random.Random(77)
    pos, neg, skipped = [], [], 0
    keep_ids = {d["id"] for d in read(HERE / a.only_ids)} if a.only_ids else None
    rows = [(items[r["id"]], r) for r in read(HERE / a.gen)["rows"] if keep_ids is None or r["id"] in keep_ids]
    for it, r in rows:
        if not r["valid"] or not format_ok(it["kind"], r["answer"], it["ref"]):
            skipped += 1
            continue
        close = r["tokens"].index(tok.convert_tokens_to_ids("</think>"))
        head = r["tokens"][:r["tokens"].index(eos)]
        msgs = [dict(role="user", content=it["question"])]
        base = dict(group="guard-" + it["id"], messages=msgs, head=head)
        pos.append(dict(base, tail=[eos], source="guard-stop"))
        glue = unit_of(it["question"]) if it["kind"] == "digits" else ("です" if it["kind"] == "hhmm" else "だよ。")
        neg.append(dict(base, tail=tok.encode(glue, add_special_tokens=False) + [eos], source="guard-glue"))
        neg.append(dict(base, tail=tok.encode("\n\n" + rng.choice(stories), add_special_tokens=False) + [eos],
                        source="guard-story"))
    for c in read(HERE / "cycle1" / "candidates.json")["candidates"]:
        if not (c["strict"] and c.get("valid")):
            continue
        ans = c["answer"].strip()
        if not (re.fullmatch(r"\d+", ans) or re.fullmatch(r"\d{2}:\d{2}", ans) or
                (not JP.search(ans) and len(ans) < 80)):
            continue
        base = dict(group="guard-pool-" + c["group"], messages=c["messages"], head=c["head"])
        pos.append(dict(base, tail=[eos], source="guard-stop-pool"))
        glue = "円" if re.fullmatch(r"\d+", ans) else "だよ。"
        neg.append(dict(base, tail=tok.encode(glue, add_special_tokens=False) + [eos], source="guard-glue-pool"))
        neg.append(dict(base, tail=tok.encode("\n\n" + rng.choice(stories), add_special_tokens=False) + [eos],
                        source="guard-story-pool"))
    pos = pos if a.no_repeat else pos * 2  # the positive side holds one token per example; repeat to balance the update size
    if a.balance:
        # Conditional contrast: on ordinary requests the same kind of anecdote is the positive and stopping right after
        # the answer is the negative. Anecdote text then sits on both sides and cancels; only "stop iff the request
        # restricts the answer" remains. Without this the negative LoRA (anecdote text) suppressed Japanese
        # continuations everywhere and the model answered ordinary questions in bare English (f10).
        for p in read(HERE / a.balance)["pairs"]:
            if p.get("strict"):
                continue
            base = dict(group="guard-ord-" + p["group"], messages=p["messages"], head=p["head"])
            pos.append(dict(base, tail=p["chosen"][0], source="guard-continue"))
            neg.append(dict(base, tail=p["end"], source="guard-stop-ordinary"))
    write(HERE / a.out, dict(pos=pos, neg=neg))
    print("guard positive", len(pos), "negative", len(neg), "skipped (base answer failed the check)", skipped)


if __name__ == "__main__":
    main()
