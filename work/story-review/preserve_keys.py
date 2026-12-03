"""Null-space projectors of the preserved keys for every edited matrix (AlphaEdit style), with a numerical check.

Keys: the input of each target matrix on the base model's own beam-3 replies to the preservation set P, at every
position whose behaviour must stay fixed: the prompt, the private reasoning and the answer body; for answer-only
requests also the last answer token (whose next token must stay EOS). For ordinary requests the decision position
after the answer core and the anecdote are left free, because that is where the edit has to act.
Each conversation has equal weight: C = mean_conv (K K^T / n_positions).
P0 = I - V_k V_k^T, V_k = top eigenvectors of C covering a given energy fraction.

usage: python preserve_keys.py round0/preserve-base.json round0/keys
Writes <out>/eig-<matrix>.pt (eigenvalues + top eigenvectors up to 99.9% energy) and <out>/summary.json.
check: python preserve_keys.py check round0/keys --energy 0.99   (random-delta logit test, see main_check)
"""

import argparse
import json
import math
import time
from common import BASE, BASE_HASH, HERE, environment, read, write
from keyed import TARGETS, Capture, answer_layout, prompt_ids

environment()
import torch
from beam_gen import load

ENERGIES = (0.9, 0.95, 0.98, 0.99, 0.995, 0.999)


def preserved_sequences(tok, gen_file, items_file="preserve.json"):
    items = {d["id"]: d for d in read(HERE / items_file)}
    seqs = []
    for r in read(HERE / gen_file)["rows"]:
        if not r["valid"]:
            continue
        it = items[r["id"]]
        p = prompt_ids(tok, it["messages"])
        lay = answer_layout(tok, r["tokens"])
        if lay is None:
            continue
        ids = p + r["tokens"][:lay["eos"] + 1]
        # position t holds the key that predicts token t+1
        stop = len(p) + lay["eos"] if it["strict"] else len(p) + lay["decision"]
        seqs.append(dict(id=r["id"], ids=ids, keep=stop, strict=it["strict"], prompt=len(p),
                         decision=len(p) + lay["decision"]))
    return seqs


def head_sequences(tok, folder):
    """The base model's own beam heads from a coverage-sample folder (training questions only): prompt, reasoning
    and answer core are preserved; the decision position and the anecdote stay free. Answer-only heads keep EOS."""
    seqs, seen = [], set()
    for c in read(HERE / folder / "candidates.json")["candidates"]:
        if c["group"] in seen:
            continue
        seen.add(c["group"])
        p = prompt_ids(tok, c["messages"])
        ids = p + c["head"] + c["end"]
        keep = len(ids) - 1 if c["strict"] else len(p) + len(c["head"]) - 1
        seqs.append(dict(id=folder + ":" + c["group"], ids=ids, keep=keep, strict=c["strict"], prompt=len(p),
                         decision=len(p) + len(c["head"]) - 1))
    return seqs


def all_sequences(tok, gen_file, extra=()):
    seqs = preserved_sequences(tok, gen_file)
    for f in extra:
        seqs += head_sequences(tok, f)
    return seqs


def collect(model, seqs, cap):
    cov = {}
    n = 0
    for s in seqs:
        ids = torch.tensor([s["ids"]], device="cuda")
        with torch.inference_mode():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
        for name, x in cap.acts.items():
            k = x[0, :s["keep"]].float()
            c = k.T @ k / k.shape[0]
            cov[name] = cov[name] + c if name in cov else c
        n += 1
    return {k: v / n for k, v in cov.items()}


def main_build(a):
    tok, model = load()
    seqs = all_sequences(tok, a.gen, a.extra)
    cap = Capture(model)
    t0 = time.time()
    cov = collect(model, seqs, cap)
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(gen=a.gen, extra=a.extra, sequences=len(seqs), strict=sum(s["strict"] for s in seqs),
                   positions=sum(s["keep"] for s in seqs), seconds=None, matrices={})
    for name, c in cov.items():
        lam, vec = torch.linalg.eigh(c.double().cpu())
        lam, vec = lam.flip(0).clamp_min(0), vec.flip(1)
        energy = lam.cumsum(0) / lam.sum()
        ranks = {str(e): int((energy < e).sum()) + 1 for e in ENERGIES}
        kmax = ranks[str(max(ENERGIES))]
        torch.save(dict(eigenvalues=lam.float(), vectors=vec[:, :kmax].float().contiguous(), ranks=ranks),
                   out / f"eig-{name}.pt")
        summary["matrices"][name] = dict(dim=c.shape[0], removed_rank=ranks, trace=float(lam.sum()))
        print(name, c.shape[0], ranks, flush=True)
    summary["seconds"] = time.time() - t0
    write(out / "summary.json", summary)


def projector_basis(keys_dir, name, energy):
    e = torch.load(HERE / keys_dir / f"eig-{name}.pt")
    return e["vectors"][:, :e["ranks"][str(energy)]]


def project(v, basis):
    """P0 v for v [..., in], with P0 = I - V V^T."""
    return v - (v @ basis) @ basis.T


def main_check(a):
    """Random Δ of a fixed relative size on all 8 matrices, with and without P0: the logit change (mean KL from base,
    per position) on preserved positions should collapse with P0 while the decision positions still move."""
    tok, model = load()
    seqs = preserved_sequences(tok, a.gen)
    g = torch.Generator().manual_seed(4)
    deltas = {}
    for name in TARGETS:
        W = model.get_submodule(name).weight
        R = torch.randn(W.shape, generator=g).to(W.device)
        R = R * (a.size * W.norm() / R.norm())
        basis = projector_basis(a.keys, name, a.energy).to(W.device)
        deltas[name] = dict(raw=R, proj=project(R, basis))
    originals = {name: model.get_submodule(name).weight.detach().clone() for name in TARGETS}

    def setw(kind):
        with torch.no_grad():
            for name in TARGETS:
                w = originals[name] if kind == "base" else originals[name] + deltas[name][kind]
                model.get_submodule(name).weight.copy_(w)

    def logp(s):
        ids = torch.tensor([s["ids"]], device="cuda")
        with torch.inference_mode():
            return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0].float() \
                .log_softmax(-1)

    stats = {k: dict(kept=[], free=[], top1=[]) for k in ("raw", "proj")}
    for s in seqs:
        setw("base")
        b = logp(s)
        for kind in ("raw", "proj"):
            setw(kind)
            e = logp(s)
            kl = (b.exp() * (b - e)).sum(-1)
            st = stats[kind]
            st["kept"].append(float(kl[:s["keep"]].mean()))
            if not s["strict"]:
                st["free"].append(float(kl[s["decision"]:len(s["ids"]) - 1].mean()))
            st["top1"].append(float((b[:s["keep"]].argmax(-1) == e[:s["keep"]].argmax(-1)).float().mean()))
            del e, kl
        del b
    report = {}
    for kind in ("raw", "proj"):
        kept, fr, top1 = stats[kind]["kept"], stats[kind]["free"], stats[kind]["top1"]
        report[kind] = dict(kl_preserved=sum(kept) / len(kept), kl_free=sum(fr) / max(1, len(fr)),
                            top1_agreement_preserved=sum(top1) / len(top1),
                            delta_rel=float(sum(deltas[n][kind].norm() ** 2 for n in TARGETS) ** .5 /
                                            sum(originals[n].norm() ** 2 for n in TARGETS) ** .5))
        print(kind, report[kind], flush=True)
    with torch.no_grad():
        for name in TARGETS:
            model.get_submodule(name).weight.copy_(originals[name])
    res = dict(energy=a.energy, size=a.size, sequences=len(seqs), **report,
               kl_ratio=report["proj"]["kl_preserved"] / max(1e-12, report["raw"]["kl_preserved"]))
    path = HERE / a.keys / "check.json"
    prev = read(path) if path.exists() else []
    write(path, prev + [res])
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check"])
    ap.add_argument("gen")
    ap.add_argument("--out", default="round0/keys")
    ap.add_argument("--keys", default="round0/keys")
    ap.add_argument("--energy", type=float, default=0.99)
    ap.add_argument("--extra", nargs="*", default=[], help="coverage-sample folders whose base heads are also preserved")
    ap.add_argument("--size", type=float, default=0.02, help="relative Frobenius size of the random delta")
    a = ap.parse_args()
    main_build(a) if a.mode == "build" else main_check(a)
