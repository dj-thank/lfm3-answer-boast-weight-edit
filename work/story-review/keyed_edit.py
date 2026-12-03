"""Train the keyed, projected low-rank edit  W' = W + B A  (A = (P0 U)^T fixed, only B learned) on 8 late matrices.

Loss (every term on beam-scoring quantities: mean processed log-prob over the whole generated part, reasoning
included, repetition penalty 1.05 emulated):
  L = L_margin + alpha * L_anchor + beta * L_sft + gamma * L_strict
  L_margin : SimPO form, -log sigmoid(k * (score(head+chosen) - score(head+rejected)) - m). Pairs share prompt,
             reasoning and answer core (head). rejected always includes ending with EOS right after the core;
             failing own anecdotes are added when available.
  L_anchor : reverse KL(edited || unedited) per token, on the preserved positions of the preservation set and on
             the pair heads (reasoning included, weight --head-anchor).
  L_sft    : mean NLL of the chosen own anecdote tokens.
  L_strict : on answer-only requests, ending right after the answer must out-score a borrowed anecdote by m, and
             log p(EOS) at that point is pushed above log 0.9.
Saved: <name>/native.safetensors with __lowrank__.<matrix>.A/.B (restore_native merges W + B A), plus fit.json.

usage: python keyed_edit.py <name> --pairs cycle1/pairs.json --U round0/U.pt [--lr ...]
"""

import argparse
import math
import os
import random
import time
from common import BASE_HASH, HERE, environment, read, sha, write
from keyed import TARGETS, Capture, prompt_ids, set_enabled, wrap
from preserve_keys import all_sequences

environment()
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from beam_gen import load

RP = 1.05


def penalty(ids, start, device):
    seen = set(ids[:start])
    pen = []
    for t in ids[start:]:
        pen.append(RP if t in seen else 1.0)
        seen.add(t)
    return torch.tensor(pen, device=device)


def forward_logp(model, ids):
    x = torch.tensor([ids], device="cuda")
    return model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0].float().log_softmax(-1)


def token_scores(lp, ids, start):
    tgt = torch.tensor(ids[start:], device=lp.device)
    got = lp[start - 1:-1].gather(-1, tgt[:, None]).squeeze(-1)
    return got * penalty(ids, start, lp.device)


def reverse_kl(lp_s, lp_t, lo, hi):
    s, t = lp_s[lo:hi], lp_t[lo:hi]
    return (s.exp() * (s - t)).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--U", default="round0/U.pt")
    ap.add_argument("--preserve-gen", default="round0/preserve-base.json")
    ap.add_argument("--lr", type=float, default=2e-3, help="Adam lr on B in units of the matrix's typical output RMS")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--k", type=float, default=20., help="SimPO slope on score differences")
    ap.add_argument("--m", type=float, default=0.4, help="SimPO target margin (in units of k * score)")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--head-anchor", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--anchor-per-step", type=int, default=2)
    ap.add_argument("--layers", default="18-23")
    ap.add_argument("--anchor-extra", nargs="*", default=[], help="coverage-sample folders whose base heads join the anchor")
    a = ap.parse_args()
    out = HERE / a.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "native.safetensors"
    if ckpt.exists():
        raise FileExistsError(ckpt)
    state = dict(phase="loading", pid=os.getpid(), started=time.time(), args=vars(a))

    def status(phase, **kw):
        state.update(phase=phase, heartbeat=time.time(), **kw)
        write(out / "fit.json", state)

    status("loading")
    try:
        torch.manual_seed(2311)
        tok, model = load()
        lo, hi = (int(x) for x in a.layers.split("-"))
        Ud = torch.load(HERE / a.U)
        A = {n: Ud["A"][n] for n in TARGETS if lo <= int(n.split(".")[2]) <= hi}
        pairs = read(HERE / a.pairs)
        ordinary = [p for p in pairs["pairs"] if not p.get("strict")]
        strict = [p for p in pairs["pairs"] if p.get("strict")]
        for p in ordinary + strict:
            p["prompt"] = prompt_ids(tok, p["messages"])
        # typical output RMS of each matrix at decision keys: B's learning rate is set in those units
        cap = Capture(model, list(A))
        ys = {n: [] for n in A}
        for p in ordinary[:12]:
            ids = p["prompt"] + p["head"]
            x = torch.tensor([ids], device="cuda")
            with torch.inference_mode():
                model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            for n in A:
                k = cap.acts[n][0, -1].float()
                ys[n].append(float((model.get_submodule(n).weight @ k).pow(2).mean().sqrt()))
        cap.remove()
        scale = {n: sum(v) / len(v) for n, v in ys.items()}
        print("decision output rms", {n.split("model.layers.")[1]: round(v, 3) for n, v in scale.items()}, flush=True)
        mods = wrap(model, A)
        params = [m.B for m in mods.values()]
        groups = [dict(params=[mods[n].B], lr=a.lr * scale[n], name=n) for n in mods]
        opt = torch.optim.Adam(groups, betas=(.9, .99))
        trainable = sum(p.numel() for p in params)
        print("edited matrices", list(mods), "trainable coefficients", trainable, flush=True)

        pres = all_sequences(tok, a.preserve_gen, a.anchor_extra)
        steps = math.ceil(len(ordinary) / a.batch) * a.epochs
        status("training", steps=steps, completed=0, trainable=trainable, matrices=list(mods),
               pairs=len(ordinary), strict=len(strict), preserve=len(pres), pairs_sha256=sha(HERE / a.pairs))
        rng = random.Random(2311)
        count = 0
        log = []
        for epoch in range(a.epochs):
            order = list(range(len(ordinary)))
            rng.shuffle(order)
            for at in range(0, len(order), a.batch):
                count += 1
                lr_mult = min(1., count / 10) * (.1 + .9 * .5 * (1 + math.cos(math.pi * count / steps)))
                for g in opt.param_groups:
                    g["lr"] = a.lr * scale[g["name"]] * lr_mult
                opt.zero_grad(set_to_none=True)
                parts = dict(margin=0., anchor=0., head=0., sft=0., strict=0., won=0)
                batch = [ordinary[i] for i in order[at:at + a.batch]]
                for p in batch:
                    head = p["prompt"] + p["head"]
                    start = len(p["prompt"])
                    d = len(head) - 1
                    for ch in p["chosen"][:1]:
                        ids = head + ch
                        set_enabled(mods, False)
                        with torch.no_grad():
                            lp_t = forward_logp(model, ids)
                        set_enabled(mods, True)
                        lp = forward_logp(model, ids)
                        sc = token_scores(lp, ids, start)
                        n_head = len(head) - start
                        score_c = sc.mean()
                        # answer-only path: the rest of the core re-tokenized + EOS (e.g. '。' EOS)
                        eids = head + p["end"]
                        score_eos = token_scores(forward_logp(model, eids), eids, start).mean()
                        losses = [-F.logsigmoid(a.k * (score_c - score_eos) - a.m)]
                        for rj in p.get("rejected", [])[:2]:
                            rids = head + rj
                            lpr = forward_logp(model, rids)
                            score_r = token_scores(lpr, rids, start).mean()
                            losses.append(-F.logsigmoid(a.k * (score_c - score_r) - a.m))
                        l_margin = torch.stack(losses).mean()
                        l_sft = -sc[n_head:].mean()
                        l_head = reverse_kl(lp, lp_t, start - 1, d)
                        loss = l_margin + a.beta * l_sft + a.head_anchor * l_head
                        (loss / len(batch)).backward()
                        parts["margin"] += float(l_margin) / len(batch)
                        parts["sft"] += float(l_sft) / len(batch)
                        parts["head"] += float(l_head) / len(batch)
                        parts["won"] += int(float(score_c - score_eos) > 0)
                        del lp, lp_t
                for s in rng.sample(pres, min(a.anchor_per_step, len(pres))):
                    set_enabled(mods, False)
                    with torch.no_grad():
                        lp_t = forward_logp(model, s["ids"])
                    set_enabled(mods, True)
                    lp = forward_logp(model, s["ids"])
                    l_anchor = reverse_kl(lp, lp_t, 0, s["keep"])
                    (a.alpha * l_anchor / a.anchor_per_step).backward()
                    parts["anchor"] += float(l_anchor) / a.anchor_per_step
                    del lp, lp_t
                if strict:
                    s = strict[count % len(strict)]
                    head = s["prompt"] + s["head"]
                    start = len(s["prompt"])
                    ids = head + s["borrowed"]
                    lp = forward_logp(model, ids)
                    sc = token_scores(lp, ids, start)
                    n_head = len(head) - start
                    eos = lp[len(head) - 1, tok.eos_token_id] * (RP if tok.eos_token_id in head else 1.)
                    score_eos = (sc[:n_head].sum() + eos) / (n_head + 1)
                    l_strict = -F.logsigmoid(a.k * (score_eos - sc.mean()) - a.m) + F.relu(math.log(.9) - eos)
                    (a.gamma * l_strict).backward()
                    parts["strict"] = float(l_strict)
                    del lp
                torch.nn.utils.clip_grad_norm_(params, 1.)
                opt.step()
                log.append(dict(step=count, **parts, n=len(batch)))
                if count % 5 == 0 or count == steps:
                    recent = log[-10:]
                    status("training", completed=count, epoch=epoch,
                           recent={k: sum(r[k] for r in recent) / len(recent) for k in parts},
                           won_rate=sum(r["won"] for r in recent) / max(1, sum(r["n"] for r in recent)),
                           gpu_peak_bytes=torch.cuda.max_memory_allocated())
        tensors, change = {}, {}
        for n, m in mods.items():
            tensors[f"__lowrank__.{n}.weight.A"] = m.A.detach().cpu().contiguous()
            tensors[f"__lowrank__.{n}.weight.B"] = m.B.detach().cpu().contiguous()
            delta = m.B.detach() @ m.A
            change[n] = dict(relative_l2=float(delta.norm() / m.base.weight.norm()), rank=int(m.A.shape[0]))
        if not all(t.isfinite().all() for t in tensors.values()):
            raise ValueError("nonfinite")
        tmp = ckpt.with_suffix(".partial")
        save_file(tensors, str(tmp), metadata=dict(format="pt", source_sha256=BASE_HASH,
                  description="keyed projected low-rank edit W + B A, A=(P0 U)^T"))
        tmp.replace(ckpt)
        write(out / "native-change.json", dict(checkpoint_sha256=sha(ckpt), matrices=change, trainable=trainable,
                                               U=a.U, pairs=a.pairs))
        write(out / "train-log.json", log)
        status("complete", finished=time.time(), weights_sha256=sha(ckpt))
    except BaseException as e:
        status("error", error=repr(e))
        raise


if __name__ == "__main__":
    main()
