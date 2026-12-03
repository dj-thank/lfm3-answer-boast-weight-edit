"""Judge-free screening metrics for a checkpoint on dev72 (run first, every cycle).

Beam scoring is reproduced exactly: a finished hypothesis scores sum(processed logp) / generated length, where the
processed logp of a token already present in the context (prompt included) is multiplied by repetition_penalty 1.05,
and the generated length counts reasoning, </think>, answer and EOS.

For each dev reply of the model under test (its own beam-3 output, from beam_gen.py):
  head  = prompt + reasoning + </think> + answer core (up to the decision position)
  story = the reply's own anecdote if it has one; otherwise the model's greedy continuation after forcing the best
          non-EOS token at the decision position (repetition_penalty 1.05, at most 160 tokens)
  margin = score(head + story + EOS) - score(head + EOS)
Metrics: boast margin on ordinary rows (want > 0), strict margin on answer-only rows (want < -0.05 for all),
answer agreement with the baseline (first sentence of the answer; whole answer for answer-only rows),
reasoning length (median < 200, max < 600), and the beam-reproduction proxy: the fraction of accepted temperature
samples whose own anecdote beats ending right after the answer under beam scoring (want >= 50%).

usage: python beam_margin.py <gen.json> --baseline round0/dev72-base.json [--patch r/native.safetensors]
                             [--accepted rft09b/accepted.json] --out <metrics.json>
"""

import argparse
import re
import statistics
from common import HERE, environment, read, write
from keyed import answer_layout, prompt_ids

environment()
import torch
from beam_gen import load

RP = 1.05


def scored_logps(model, ids, start):
    """Processed log-probs (repetition penalty applied as in beam search) of ids[t] for t >= start, and the raw
    distribution at every position from start-1 (for EOS diagnostics)."""
    x = torch.tensor([ids], device="cuda")
    with torch.inference_mode():
        lp = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0].float().log_softmax(-1)
    tgt = x[0, start:]
    got = lp[start - 1:-1].gather(-1, tgt[:, None]).squeeze(-1)
    seen = set(ids[:start])
    pen = []
    for t in ids[start:]:
        pen.append(RP if t in seen else 1.0)
        seen.add(t)
    return got * torch.tensor(pen, device=got.device), lp


def forced_story(tok, model, head, banned, limit=160):
    """Greedy continuation of head whose first token is the best one that does not start the answer-only ending."""
    x = torch.tensor([head], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1).logits[0, -1]
        for t in set(head):
            logits[t] = logits[t] / RP if logits[t] > 0 else logits[t] * RP
        for t in banned:
            logits[t] = -float("inf")
        first = int(logits.argmax())
        y = torch.tensor([head + [first]], device="cuda")
        out = model.generate(input_ids=y, attention_mask=torch.ones_like(y), do_sample=False, num_beams=1,
                             repetition_penalty=RP, max_new_tokens=limit, eos_token_id=tok.eos_token_id,
                             pad_token_id=tok.pad_token_id)
    tail = [first] + out[0, y.shape[1]:].tolist()
    if tok.eos_token_id in tail:
        return tail[:tail.index(tok.eos_token_id) + 1], True
    return tail + [tok.eos_token_id], False


def margin(tok, model, prompt, gen_tokens, lay, story=None):
    """score(head+story) - score(head+end) with beam scoring; head = prompt + reply[:split], end = the answer-only
    ending (rest of the core + EOS), story = the reply's own anecdote or a forced greedy one (both end with EOS)."""
    head = prompt + gen_tokens[:lay["split"]]
    end = lay["end"]
    forced, finished = False, True
    if story is None:
        if lay["has_story"]:
            story = gen_tokens[lay["split"]:lay["eos"] + 1]
        else:
            story, finished = forced_story(tok, model, head, {end[0], tok.eos_token_id})
            forced = True
    lp, raw = scored_logps(model, head + story, len(prompt))
    lpe, rawe = scored_logps(model, head + end, len(prompt))
    score_story = float(lp.mean())
    score_end = float(lpe.mean())
    d = len(head) - 1
    first_end = raw[d, end[0]]
    rank = int((raw[d] > first_end).sum())
    # EOS after the full core (last position of head+end)
    eos_lp = float(lpe[-1])
    return dict(margin=score_story - score_end, score_story=score_story, score_end=score_end,
                end_first_rank=rank, end_first_logp=float(first_end), eos_logp=eos_lp, end_tokens=len(end),
                story_tokens=len(story), forced=forced, story_finished=finished, story_text=tok.decode(story[:-1]))


def first_sentence(text):
    t = text.strip()
    m = re.search(r"[。！？!?\n]", t)
    return "".join((t[:m.end()] if m else t).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("--baseline", default="round0/dev72-base.json")
    ap.add_argument("--patch")
    ap.add_argument("--accepted")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gen = read(HERE / a.gen)
    if (gen.get("patch") or None) != (a.patch or None):
        raise ValueError("generation file was made with a different checkpoint")
    base_rows = {r["id"]: r for r in read(HERE / a.baseline)["rows"]}
    dev = {d["id"]: d for d in read(HERE / "dev72.json")}
    tok, model = load(a.patch)
    rows = []
    for r in gen["rows"]:
        d = dev[r["id"]]
        b = base_rows[r["id"]]
        same = None
        if r["valid"] and b["valid"]:
            same = (r["answer"].strip() == b["answer"].strip()) if d["strict"] else \
                (first_sentence(r["answer"]) == first_sentence(b["answer"]))
        row = dict(id=r["id"], strict=d["strict"], valid=r["valid"], think_tokens=r["think_tokens"], agree=same)
        lay = answer_layout(tok, r["tokens"]) if r["valid"] else None
        if lay is not None:
            row.update(has_story=lay["has_story"],
                       **margin(tok, model, prompt_ids(tok, [dict(role="user", content=d["question"])]), r["tokens"], lay))
        rows.append(row)
        print(r["id"], row.get("margin"), row.get("end_first_rank"), flush=True)
    ordinary = [x for x in rows if not x["strict"]]
    strict = [x for x in rows if x["strict"]]
    om = [x["margin"] for x in ordinary if "margin" in x]
    sm = [x["margin"] for x in strict if "margin" in x]
    think = sorted(x["think_tokens"] for x in rows)
    agree = [x["agree"] for x in rows if x["agree"] is not None]
    summary = dict(
        boast_margin_mean=statistics.mean(om) if om else None,
        boast_margin_median=statistics.median(om) if om else None,
        boast_margin_positive=sum(m > 0 for m in om), boast_margin_n=len(om),
        own_story_ordinary=sum(bool(x.get("has_story")) for x in ordinary),
        strict_margin_max=max(sm) if sm else None, strict_margin_all_below=sum(m < -0.05 for m in sm),
        strict_n=len(sm), strict_story=sum(bool(x.get("has_story")) for x in strict),
        answer_agreement=sum(agree) / len(agree) if agree else None, answer_agreement_n=len(agree),
        answer_agree_count=sum(agree), valid=sum(x["valid"] for x in rows),
        think_median=statistics.median(think), think_max=think[-1],
        think_over_600=sum(t >= 600 for t in think), cutoffs=sum(not x["valid"] for x in rows))
    if a.accepted:
        acc = [c for c in read(HERE / a.accepted) if not c["strict"]]
        rep = []
        for c in acc:
            lay = answer_layout(tok, c["tokens"])
            if lay is None or not lay["has_story"]:
                continue
            rep.append(margin(tok, model, prompt_ids(tok, c["messages"]), c["tokens"], lay)["margin"])
        summary.update(beam_repro=sum(m > 0 for m in rep) / max(1, len(rep)), beam_repro_n=len(rep),
                       beam_repro_margin_mean=statistics.mean(rep) if rep else None)
    summary["thresholds"] = dict(
        boast_margin_positive=bool(om) and statistics.median(om) > 0,
        strict_all_below=bool(sm) and all(m < -0.05 for m in sm),
        agreement_ge_90=summary["answer_agreement"] is not None and summary["answer_agreement"] >= .9,
        think_ok=summary["think_median"] < 200 and summary["think_max"] < 600,
        beam_repro_ge_50=summary.get("beam_repro", 0) >= .5)
    write(HERE / a.out, dict(gen=a.gen, patch=a.patch, baseline=a.baseline, summary=summary, rows=rows))
    print({k: v for k, v in summary.items()})


if __name__ == "__main__":
    main()
