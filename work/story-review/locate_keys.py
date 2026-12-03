"""Key directions U (the fixed input side of the keyed edit) for each target matrix, in that matrix's input space.

From reviewed own replies (labels as in locate.labelled: good = every reader accepted the answer and the anecdote,
bad = every reader rejected the anecdote), teacher-forced through the base model:
  u_done : mean key at the decision position of ordinary replies that go on with an anecdote
           - mean key at the last answer token of answer-only replies (whose next token is EOS)
  u_good : mean key over the decision position and the first 3 anecdote tokens, good - bad
  u_self : mean key over anecdote tokens, original - the same anecdote with its first-person subject replaced by
           a third person (私は -> 友だちは, ...); a synthetic minimal pair, no new text is written
  probe  : shrinkage-LDA direction separating good from bad decision keys
  pcs    : leading principal components of the P0-projected decision keys of ordinary replies
Every direction is projected with P0 (null space of the preserved keys), then orthonormalised in this order and
scaled so its feature has unit RMS on ordinary decision keys. A = U^T (r x in).

usage: python locate_keys.py rft09b round0/keys --energy 0.99 --pcs 4 --out round0/U.pt
"""

import argparse
import re
import time
from common import HERE, environment, write
from keyed import TARGETS, Capture, answer_layout, prompt_ids
from locate import labelled
from preserve_keys import project, projector_basis

environment()
import torch
from beam_gen import load
from common import read

SUBJECT = [("私は", "友だちは"), ("私が", "友だちが"), ("私も", "友だちも"), ("僕は", "友だちは"), ("僕が", "友だちが")]


def samples(name):
    """Labelled ordinary replies plus every valid answer-only reply of the reviewed sample folder."""
    lab = labelled(name)
    strict = [dict(c, label=None) for c in read(HERE / name / "candidates.json")["candidates"]
              if c["strict"] and c["valid"]]
    return lab, strict


def third_person(tok, tokens, lay):
    """The same reply with the anecdote's first-person subjects replaced; None if nothing to replace."""
    story = lay["story"]
    swapped = story
    for a, b in SUBJECT:
        swapped = swapped.replace(a, b)
    if swapped == story:
        return None
    head = tokens[:lay["split"]]
    tail = tok.encode(tok.decode(tokens[lay["split"]:lay["eos"]]).replace(story, swapped),
                      add_special_tokens=False)
    return head + tail + [tok.eos_token_id], len(head)


def run(model, cap, ids):
    x = torch.tensor([ids], device="cuda")
    with torch.inference_mode():
        model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
    return {k: v[0].float() for k, v in cap.acts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("keys")
    ap.add_argument("--energy", type=float, default=0.99)
    ap.add_argument("--pcs", type=int, default=4)
    ap.add_argument("--out", default="round0/U.pt")
    a = ap.parse_args()
    tok, model = load()
    cap = Capture(model)
    lab, strict = samples(a.samples)
    acc = {n: dict(done=[], strict=[], good=[], bad=[], self_pos=[], self_neg=[]) for n in TARGETS}
    t0 = time.time()
    used = dict(ordinary=0, strict=0, self_pairs=0)
    for c in lab + strict:
        lay = answer_layout(tok, c["tokens"])
        if lay is None:
            continue
        p = prompt_ids(tok, c["messages"])
        ids = p + c["tokens"][:lay["eos"] + 1]
        acts = run(model, cap, ids)
        d = len(p) + lay["decision"]
        if c["strict"]:
            for n, x in acts.items():
                acc[n]["strict"].append(x[len(p) + lay["eos"] - 1].clone())
            used["strict"] += 1
            continue
        if not lay["has_story"]:
            continue
        used["ordinary"] += 1
        for n, x in acts.items():
            acc[n]["done"].append(x[d].clone())
            acc[n]["good" if c["label"] == 1 else "bad"].append(x[d:d + 4].mean(0))
        if c["label"] == 1:
            alt = third_person(tok, c["tokens"], lay)
            if alt is None:
                continue
            alt_ids, cut = alt
            acts2 = run(model, cap, p + alt_ids)
            for n in TARGETS:
                acc[n]["self_pos"].append(acts[n][d + 1:len(ids) - 1].mean(0))
                acc[n]["self_neg"].append(acts2[n][len(p) + cut:len(p) + len(alt_ids) - 1].mean(0))
            used["self_pairs"] += 1
    print("used", used, round(time.time() - t0), "s", flush=True)
    U, report = {}, {}
    for n in TARGETS:
        s = {k: torch.stack(v).cpu() for k, v in acc[n].items() if v}
        basis = projector_basis(a.keys, n, a.energy)
        mean = lambda k: s[k].mean(0)
        raw = dict(u_done=mean("done") - mean("strict"), u_good=mean("good") - mean("bad"),
                   u_self=mean("self_pos") - mean("self_neg"))
        g, b = s["good"], s["bad"]
        pooled = torch.cat([g - g.mean(0), b - b.mean(0)])
        cov = pooled.T @ pooled / len(pooled)
        cov = .5 * cov + .5 * cov.diagonal().mean() * torch.eye(cov.shape[0])
        raw["probe"] = torch.linalg.solve(cov, g.mean(0) - b.mean(0))
        dirs, names, kept = [], [], {}
        for k, v in raw.items():
            pv = project(v, basis)
            kept[k] = float(pv.norm() / v.norm())
            dirs.append(pv)
            names.append(k)
        done_p = project(s["done"] - s["done"].mean(0), basis)
        _, _, vh = torch.linalg.svd(done_p, full_matrices=False)
        for j in range(a.pcs):
            dirs.append(vh[j])
            names.append(f"pc{j}")
        Q, _ = torch.linalg.qr(torch.stack(dirs).T)  # in x r, orthonormal, in the given order
        Q = Q.T
        feat_done = s["done"] @ Q.T
        scale = feat_done.pow(2).mean(0).sqrt().clamp_min(1e-6)
        A = Q / scale[:, None]
        f = lambda k: (s[k] @ A.T)
        # separation of ordinary-done vs answer-only-done along each read direction (in unit-RMS units)
        report[n] = dict(kept_after_P0=kept, rank=A.shape[0], names=names,
                         mean_feature=dict(done=f("done").mean(0).tolist(), strict=f("strict").mean(0).tolist(),
                                           good=f("good").mean(0).tolist(), bad=f("bad").mean(0).tolist()),
                         rms_feature_strict=f("strict").pow(2).mean(0).sqrt().tolist())
        U[n] = A.contiguous()
        print(n, {k: round(v, 3) for k, v in kept.items()},
              "done-strict", [round(x - y, 2) for x, y in zip(report[n]["mean_feature"]["done"],
                                                            report[n]["mean_feature"]["strict"])][:4], flush=True)
    torch.save(dict(A=U, names=names, energy=a.energy, keys=a.keys, samples=a.samples), HERE / a.out)
    write((HERE / a.out).with_suffix(".json"), dict(used=used, energy=a.energy, report=report))


if __name__ == "__main__":
    main()
