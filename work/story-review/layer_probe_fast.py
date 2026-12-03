"""Batched version of layer_probe.py --fine (same quantities, same groups, much less GPU time).

Differences from layer_probe.py, none of which changes what is measured:
- sequences are right-padded and run in batches; the model is causal (attention and short convolutions), so padding
  after a sequence cannot change the values at its real positions
- the LM head is applied only at the scored positions instead of at every position
- each group's matrices are restored from a saved copy (not by subtracting the delta again), and the delta B @ A is
  formed only for the matrices of the current group

Sequences come from export_probe_seqs (the exact token ids layer_probe.py builds: 61 pairs from
cycle7/module-heldout.json and the first N preserve-base replies after shuffling with seed 3).

usage: python layer_probe_fast.py c10/native.safetensors <seqs.json> --damage 40 --out paper/probe-c10-fine.json
"""

import argparse
import json
import time

from common import HERE, environment, write

environment()
import torch
import torch.nn.functional as F
from safetensors import safe_open


def fine_groups(kinds):
    g = {"all": lambda L, n: True}
    for L in range(24):
        g[f"L{L:02} {kinds[L][:4]} mixer"] = (lambda L: lambda l, n: l == L and (".conv." in n or ".self_attn." in n))(L)
        g[f"L{L:02} {kinds[L][:4]} ffn"] = (lambda L: lambda l, n: l == L and ".feed_forward." in n)(L)
    return g


def main():
    from beam_gen import load
    ap = argparse.ArgumentParser()
    ap.add_argument("patch")
    ap.add_argument("seqs")
    ap.add_argument("--damage", type=int, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=6144, help="padded tokens per batch")
    ap.add_argument("--only", nargs="*", help="evaluate only these groups (plus none)")
    a = ap.parse_args()
    tok, model = load(None)
    kinds = json.loads(model.config.to_json_string())["layer_types"]
    params = dict(model.named_parameters())
    f = safe_open(str(HERE / a.patch), "pt")
    factors = {}
    for k in f.keys():
        if k.startswith("__lowrank__.") and k.endswith(".A"):
            n = k[len("__lowrank__."):-2]
            factors[n] = (f.get_tensor(k[:-2] + ".B"), f.get_tensor(k))
    energy = {n: float((b.cuda() @ a.cuda()).norm() ** 2) for n, (b, a) in factors.items()}
    total = sum(energy.values())

    d = json.load(open(a.seqs))
    items = []  # (ids, start)
    for w, l, s in d["pairs"]:
        items += [(w, s), (l, s)]
    npair = len(d["pairs"])
    items += [(ids, st) for ids, st in d["keep"][:a.damage]]
    order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
    batches, cur, width = [], [], 0
    for i in order:
        w = max(width, len(items[i][0]))
        if cur and w * (len(cur) + 1) > a.budget:
            batches.append(cur)
            cur, w = [], len(items[i][0])
        cur.append(i)
        width = w
    batches.append(cur)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    head = model.lm_head

    @torch.inference_mode()
    def scores():
        out = [0.0] * len(items)
        for b in batches:
            T = max(len(items[i][0]) for i in b)
            x = torch.full((len(b), T), pad, dtype=torch.long, device="cuda")
            for r, i in enumerate(b):
                x[r, :len(items[i][0])] = torch.tensor(items[i][0], device="cuda")
            h = model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
            for r, i in enumerate(b):
                ids, st = items[i]
                lg = head(h[r, st - 1:len(ids) - 1])
                out[i] = -float(F.cross_entropy(lg.float(), x[r, st:len(ids)]))
        m = [out[2 * j] - out[2 * j + 1] for j in range(npair)]
        keep = out[2 * npair:]
        return sum(m) / len(m), sum(v > 0 for v in m), (sum(keep) / len(keep) if keep else 0.0)

    t0 = time.time()
    base_m, base_pos, base_r = scores()
    print(f"{'none':24} margin {base_m:+.4f}  concrete wins {base_pos}/{npair}  ({time.time() - t0:.0f}s/eval, "
          f"{len(batches)} batches)", flush=True)
    res = {"none": dict(margin=base_m, concrete_wins=base_pos, reply_lp=base_r)}
    gs = fine_groups(kinds)
    names = list(gs)[1:] + ["all"]  # 'all' last: it touches every matrix
    if a.only:
        names = [n for n in names if n in a.only]
    for name in names:
        sel = gs[name]
        chosen = [n for n in factors if sel(int(n.split(".")[2]), n)]
        saved = {}
        with torch.no_grad():
            for n in chosen:
                if name != "all":
                    saved[n] = params[n].data.clone()
                b, aa = factors[n]
                params[n].data += (b.cuda() @ aa.cuda()).to(params[n].dtype)
        m, pos, r = scores()
        with torch.no_grad():
            for n in chosen:
                if name == "all":
                    b, aa = factors[n]
                    params[n].data -= (b.cuda() @ aa.cuda()).to(params[n].dtype)
                else:
                    params[n].data.copy_(saved[n])
        share = sum(energy[n] for n in chosen) / total
        res[name] = dict(margin=m, gain=m - base_m, concrete_wins=pos, matrices=len(chosen), delta_energy_share=share,
                         damage=base_r - r)
        print(f"{name:24} margin {m:+.4f}  gain {m - base_m:+.4f}  wins {pos}/{npair}  matrices {len(chosen)}  "
              f"energy {share:.2f}  damage {base_r - r:+.4f}  [{time.time() - t0:.0f}s]", flush=True)
        write(HERE / a.out, dict(patch=a.patch, base_patch=None, pairs="cycle7/module-heldout.json", n=npair,
                                 damage_n=a.damage, method="layer_probe_fast (batched, right-padded)",
                                 layer_types=kinds, results=res))


if __name__ == "__main__":
    main()
