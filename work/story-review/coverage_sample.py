"""Coverage-quota sampling of own anecdotes that share the evaluation decoder's head.

For each chosen training question (questions with no accepted anecdote yet come first):
  1. head = the checkpoint's own beam-3 reply (standard settings, max 600 new tokens) cut after the answer core
  2. candidates continuing that exact head (EOS banned for the first token only):
       own  : the beam reply's own anecdote, if it has one
       beam : beam-3 continuation (repetition_penalty 1.05) after the best non-EOS token
       temp : --temp-samples continuations at temperature 0.9, top_p 0.95
Answer-only questions only get their head (used by the strict term). Output <name>/candidates.json in the format
locate.labelled / rft_packets expect (tokens = the complete reply: reasoning, </think>, answer, EOS).

usage: python coverage_sample.py cycle1 --questions 150 [--patch r/native.safetensors] [--covered a.json ...]
"""

import argparse
import os
import random
import time
from common import HERE, environment, read, write
from keyed import answer_layout, prompt_ids

environment()
import torch
from beam_gen import generate, load

RP = 1.05


def continue_from(tok, model, heads, bans, mode, batch, limit=160):
    """heads: token lists (prompt + generated head); bans: first tokens not allowed (EOS and the start of the
    answer-only ending). Returns tails (story tokens + EOS) or None."""
    order = sorted(range(len(heads)), key=lambda i: len(heads[i]))
    res = [None] * len(heads)
    for at in range(0, len(order), batch):
        idx = order[at:at + batch]
        width = max(len(heads[i]) for i in idx) + 1
        firsts = []
        with torch.inference_mode():
            for i in idx:
                x = torch.tensor([heads[i]], device="cuda")
                lg = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1).logits[0, -1]
                for t in set(heads[i]):
                    lg[t] = lg[t] / RP if lg[t] > 0 else lg[t] * RP
                for t in bans[i]:
                    lg[t] = -float("inf")
                if mode == "temp":
                    pr = torch.softmax(lg / .9, -1)
                    srt, ix = pr.sort(descending=True)
                    keep = srt.cumsum(0) - srt < .95
                    pick = ix[keep][torch.multinomial(srt[keep] / srt[keep].sum(), 1)]
                    firsts.append(int(pick))
                else:
                    firsts.append(int(lg.argmax()))
            seqs = [heads[i] + [f] for i, f in zip(idx, firsts)]
            ids = torch.tensor([[tok.pad_token_id] * (width - len(s)) + s for s in seqs], device="cuda")
            kw = dict(do_sample=True, temperature=.9, top_p=.95, num_beams=1) if mode == "temp" else \
                dict(do_sample=False, num_beams=3, early_stopping=True, length_penalty=1.0)
            gen = model.generate(input_ids=ids, attention_mask=(ids != tok.pad_token_id).long(),
                                 repetition_penalty=RP, max_new_tokens=limit, eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id, logits_to_keep=1, **kw)
        for row, (i, f) in enumerate(zip(idx, firsts)):
            tail = [f] + [t for t in gen[row, width:].tolist() if t != tok.pad_token_id]
            res[i] = tail[:tail.index(tok.eos_token_id) + 1] if tok.eos_token_id in tail else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--patch")
    ap.add_argument("--questions", type=int, default=150)
    ap.add_argument("--temp-samples", type=int, default=2)
    ap.add_argument("--covered", nargs="*", default=[], help="accepted.json files: their questions go last")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--questions-file", help="JSON list of {group, question} to sample instead of the training pool")
    ap.add_argument("--exclude", nargs="*", default=[], help="sample folders whose questions are skipped")
    ap.add_argument("--reuse-heads", help="sample folder whose beam heads are reused (only temperature samples are added)")
    a = ap.parse_args()
    out = HERE / a.name
    out.mkdir(parents=True, exist_ok=True)
    target = out / "candidates.json"
    if target.exists():
        raise FileExistsError(target)
    if a.questions_file:  # externally written practice questions (already overlap-filtered)
        data = [dict(group=q["group"], messages=[dict(role="user", content=q["question"])], strict=False)
                for q in read(HERE / a.questions_file)]
    else:
        from lowrank_fit import rows
        pool = set(read(HERE / "train-pool.json")["groups"])
        data = [r for r in rows() if r["group"] in pool]
    covered = {c["group"] for f in a.covered for c in read(HERE / f) if not c["strict"]}
    rng = random.Random(a.seed)
    rng.shuffle(data)
    strict = [r for r in data if r["strict"]]
    skip = {c["group"] for f in a.exclude for c in read(HERE / f / "candidates.json")["candidates"]}
    strict = [r for r in strict if r["group"] not in skip]
    ordinary = sorted([r for r in data if not r["strict"] and r["group"] not in skip], key=lambda r: r["group"] in covered)
    picked = strict + ordinary[:a.questions]
    tok, model = load(a.patch)
    torch.manual_seed(a.seed)
    t0 = time.time()

    def status(**kw):
        write(out / "candidates.status.json", dict(pid=os.getpid(), stage="heads", **kw))

    cands, heads, keys, bans = [], [], [], []
    if a.reuse_heads:
        seen = set()
        for c in read(HERE / a.reuse_heads / "candidates.json")["candidates"]:
            if c["strict"] or c["group"] in seen:
                continue
            seen.add(c["group"])
            base = {k: c[k] for k in ("group", "messages", "strict", "head", "end", "core", "beam_reply", "think_tokens")}
            for _ in range(a.temp_samples):
                heads.append(prompt_ids(tok, c["messages"]) + base["head"])
                bans.append({tok.eos_token_id, base["end"][0]})
                keys.append((base, "temp"))
        picked, beams = [], []
    else:
        beams = generate(tok, model, [r["messages"] for r in picked], a.batch, status, max_new=600)
    for r, b in zip(picked, beams):
        lay = answer_layout(tok, b["tokens"]) if b["valid"] else None
        if lay is None:
            continue
        p = prompt_ids(tok, r["messages"])
        base = dict(group=r["group"], messages=r["messages"], strict=r["strict"],
                    head=b["tokens"][:lay["split"]] if not r["strict"] else b["tokens"][:lay["eos"]],
                    end=lay["end"] if not r["strict"] else [tok.eos_token_id],
                    core=lay["core"], beam_reply=b["answer"], think_tokens=b["think_tokens"])
        if r["strict"]:
            cands.append(dict(base, sample=0, source="own", tail=[tok.eos_token_id],
                              tokens=b["tokens"][:lay["eos"] + 1], valid=True, answer=b["answer"]))
            continue
        if lay["has_story"]:
            cands.append(dict(base, sample=len([c for c in cands if c["group"] == r["group"]]), source="own",
                              tail=b["tokens"][lay["split"]:lay["eos"] + 1]))
        for mode in ["beam"] + ["temp"] * a.temp_samples:
            heads.append(p + base["head"])
            bans.append({tok.eos_token_id, base["end"][0]})
            keys.append((base, mode))
    write(out / "candidates.status.json", dict(pid=os.getpid(), stage="continuations", heads=len(heads),
                                               elapsed=time.time() - t0))
    tails = [None] * len(heads)
    for mode in ("beam", "temp"):
        ix = [i for i, (_, m) in enumerate(keys) if m == mode]
        got = continue_from(tok, model, [heads[i] for i in ix], [bans[i] for i in ix], mode,
                            a.batch * (1 if mode == "beam" else 2))
        for i, t in zip(ix, got):
            tails[i] = t
    for (base, mode), t in zip(keys, tails):
        if t is None:
            continue
        cands.append(dict(base, sample=len([c for c in cands if c["group"] == base["group"]]), source=mode, tail=t))
    final = []
    seen = set()
    for c in cands:
        if not c["strict"]:
            key = (c["group"], tuple(c["tail"]))
            if key in seen:
                continue
            seen.add(key)
            c["tokens"] = c["head"] + c["tail"]
            text = tok.decode(c["tail"][:-1]).strip()
            close = c["tokens"].index(tok.convert_tokens_to_ids("</think>"))
            c["story"] = text
            c["answer"] = tok.decode(c["tokens"][close + 1:-1]).strip()  # exactly what the chat would show
            c["valid"] = bool(text)
        final.append(c)
    write(target, dict(patch=a.patch, args=vars(a), candidates=final, valid=sum(c["valid"] for c in final),
                       seconds=time.time() - t0))
    print("questions", len(picked), "candidates", len(final), "ordinary", sum(not c["strict"] for c in final),
          round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
