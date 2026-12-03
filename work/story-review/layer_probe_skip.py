"""layer_probe.py --fine, computed with layer skipping (same quantities and groups, about 3x less GPU time).

When ΔW is added only to layer L, layers 0..L-1 are unchanged, so their output (the input to layer L) is the same as
in the unedited model. The input to layer L is kept for every batch, and each group at layer L runs only layers
L..23: layers before L are swapped for a stand-in that returns the kept tensor. After both groups of layer L,
the kept tensor is advanced through the unedited layer L. Sequences are right-padded and batched as in
layer_probe_fast.py (the model is causal, so padding after a sequence cannot change its real positions).

usage: python layer_probe_skip.py c10/native.safetensors <seqs.json> --damage 40 --start 7 --out paper/probe-skip.json
"""

import argparse
import json
import time

from common import HERE, environment, write

environment()
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


class Identity(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class Inject(nn.Module):
    """stands in for layer 0: returns the kept input of layer L for the current batch"""
    def __init__(self):
        super().__init__()
        self.value = None

    def forward(self, hidden_states, *args, **kwargs):
        return self.value


def main():
    from beam_gen import load
    ap = argparse.ArgumentParser()
    ap.add_argument("patch")
    ap.add_argument("seqs")
    ap.add_argument("--damage", type=int, default=40)
    ap.add_argument("--start", type=int, default=0, help="first layer to probe")
    ap.add_argument("--skip-first", nargs="*", default=[], help="groups at --start already measured elsewhere")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=6144)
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
    energy = {n: float((b.cuda() @ aa.cuda()).norm() ** 2) for n, (b, aa) in factors.items()}
    total = sum(energy.values())

    d = json.load(open(a.seqs))
    items = []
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
    inputs = []
    for b in batches:
        T = max(len(items[i][0]) for i in b)
        x = torch.full((len(b), T), pad, dtype=torch.long, device="cuda")
        for r, i in enumerate(b):
            x[r, :len(items[i][0])] = torch.tensor(items[i][0], device="cuda")
        inputs.append(x)

    inner = model.model
    original = list(inner.layers)
    inject = Inject()

    def arrange(L, last=None):
        """layers < L skipped (input of L injected), layers > last replaced by identity"""
        for i in range(len(original)):
            if i < L:
                inner.layers[i] = inject if i == 0 else Identity()
            elif last is not None and i > last:
                inner.layers[i] = Identity()
            else:
                inner.layers[i] = original[i]

    kept = [None] * len(batches)

    @torch.inference_mode()
    def scores(L):
        arrange(L)
        out = [0.0] * len(items)
        for bi, (b, x) in enumerate(zip(batches, inputs)):
            inject.value = kept[bi]
            h = inner(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
            for r, i in enumerate(b):
                ids, st = items[i]
                lg = model.lm_head(h[r, st - 1:len(ids) - 1])
                out[i] = -float(F.cross_entropy(lg.float(), x[r, st:len(ids)]))
        m = [out[2 * j] - out[2 * j + 1] for j in range(npair)]
        keep = out[2 * npair:]
        return sum(m) / len(m), sum(v > 0 for v in m), sum(keep) / len(keep)

    @torch.inference_mode()
    def advance(L):
        """kept: input of layer L -> input of layer L+1, through the unedited layer L (L = -1: embeddings -> layer 0
        is not needed; the first call captures the input of layer --start with a hook)"""
        arrange(L, last=L)
        box = {}
        hook = original[L].register_forward_hook(lambda m, i, o: box.__setitem__("h", o))
        for bi, x in enumerate(inputs):
            inject.value = kept[bi]
            inner(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
            kept[bi] = box["h"]
        hook.remove()

    t0 = time.time()
    # full unedited pass: baseline scores, and the input of layer --start for every batch
    arrange(0)
    box = {}
    hook = original[a.start].register_forward_pre_hook(lambda m, args: box.__setitem__("h", args[0]))
    with torch.inference_mode():
        out_all = []
        for bi, x in enumerate(inputs):
            h = inner(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
            kept[bi] = box["h"]
            out_all.append(h)
        sc = [0.0] * len(items)
        for (b, x, h) in zip(batches, inputs, out_all):
            for r, i in enumerate(b):
                ids, st = items[i]
                lg = model.lm_head(h[r, st - 1:len(ids) - 1])
                sc[i] = -float(F.cross_entropy(lg.float(), x[r, st:len(ids)]))
        del out_all
    hook.remove()
    m0 = [sc[2 * j] - sc[2 * j + 1] for j in range(npair)]
    base_m, base_pos = sum(m0) / len(m0), sum(v > 0 for v in m0)
    base_r = sum(sc[2 * npair:]) / len(sc[2 * npair:])
    print(f"{'none':24} margin {base_m:+.4f}  concrete wins {base_pos}/{npair}  [{time.time() - t0:.0f}s]", flush=True)
    res = {"none": dict(margin=base_m, concrete_wins=base_pos, reply_lp=base_r)}

    for L in range(a.start, 24):
        for part in ("mixer", "ffn"):
            name = f"L{L:02} {kinds[L][:4]} {part}"
            if L == a.start and name in a.skip_first:
                continue
            chosen = [n for n in factors if int(n.split(".")[2]) == L
                      and ((".feed_forward." in n) == (part == "ffn"))]
            saved = {}
            with torch.no_grad():
                for n in chosen:
                    saved[n] = params[n].data.clone()
                    b, aa = factors[n]
                    params[n].data += (b.cuda() @ aa.cuda()).to(params[n].dtype)
            m, pos, r = scores(L)
            with torch.no_grad():
                for n in chosen:
                    params[n].data.copy_(saved[n])
            share = sum(energy[n] for n in chosen) / total
            res[name] = dict(margin=m, gain=m - base_m, concrete_wins=pos, matrices=len(chosen),
                             delta_energy_share=share, damage=base_r - r)
            print(f"{name:24} margin {m:+.4f}  gain {m - base_m:+.4f}  wins {pos}/{npair}  matrices {len(chosen)}  "
                  f"energy {share:.2f}  damage {base_r - r:+.4f}  [{time.time() - t0:.0f}s]", flush=True)
            write(HERE / a.out, dict(patch=a.patch, n=npair, damage_n=a.damage, start=a.start,
                                     method="layer_probe_skip (batched, layers before the group reused)",
                                     layer_types=kinds, results=res))
        if L < 23:
            advance(L)
    arrange(0)


if __name__ == "__main__":
    main()
