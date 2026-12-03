"""Contrastive weight steering (Fierro & Roger 2025, arXiv:2511.05408) for the anecdote after the answer.

data  <out.json> --pairs P.json [--accepted A.json ...] [--rejected R.json ...]
        positive = anecdotes that pass (teacher-revised own anecdotes, reader-accepted own anecdotes)
        negative = the model's own failing anecdotes, preferably on the same heads
        every example is (prompt, head = reasoning + answer core, tail = anecdote + EOS); only the tail is trained
fit   <name> --data D.json --side pos|neg [--rank 16 --alpha 32 --lr 1e-4 --epochs 2 --layers 0-23]
        LoRA on every linear map of the chosen layers, CE on tail tokens only -> <name>/factors.safetensors
combine <out_name> <pos_name> <neg_name> --k 1.0
        W' = W + k (B+ A+ - B- A-), stored as one concatenated __lowrank__ factor pair per matrix
        (common.restore_native merges it at load; nothing else in the checkpoint changes)
"""

import argparse
import math
import shutil
import os
import random
import time
from common import BASE_HASH, HERE, environment, read, sha, write

environment()
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def save_retry(tensors, path, metadata, status=None):
    """The disk is nearly full and other programs briefly use the space: wait and retry instead of losing the fit."""
    tmp = path.with_suffix(".partial")
    for attempt in range(60):
        try:
            save_file(tensors, str(tmp), metadata=metadata)
            tmp.replace(path)
            return
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == 59:
                raise
            if status:
                status("waiting_for_disk", save_error=repr(e), attempt=attempt + 1)
            time.sleep(60)


def build(a):
    from keyed import prompt_ids  # noqa: F401  (tokenisation happens at fit time)
    pos, neg = [], []
    pairs = read(HERE / a.pairs)["pairs"] if a.pairs else []
    for p in pairs:
        base = dict(group=p["group"], messages=p["messages"], head=p["head"])
        for t in p["chosen"]:
            pos.append(dict(base, tail=t, source=p.get("source", "pair")))
        for t in p.get("rejected", []):
            neg.append(dict(base, tail=t, source="own-failing"))
    for f in a.accepted:
        for c in read(HERE / f):
            if not c["strict"]:
                pos.append(dict(group=c["group"], messages=c["messages"], head=c["head"], tail=c["tail"],
                                source="accepted:" + f))
    seen = {(n["group"], tuple(n["tail"])) for n in neg}
    for f in a.rejected:
        for c in read(HERE / f):
            key = (c["group"], tuple(c["tail"]))
            if c["strict"] or c.get("answer_wrong") or key in seen:
                continue
            seen.add(key)
            neg.append(dict(group=c["group"], messages=c["messages"], head=c["head"], tail=c["tail"],
                            source="rejected:" + f))
    # answer-only requests: "end right after the answer" goes into the positive side only, so the difference
    # carries an explicit stop direction for format-restricted prompts (the plan's strict term, in contrastive form)
    for f in a.strict_from:
        for c in read(HERE / f / "candidates.json")["candidates"]:
            if c["strict"] and c.get("valid"):
                for _ in range(a.strict_repeat):
                    pos.append(dict(group=c["group"], messages=c["messages"], head=c["head"], tail=c["tail"],
                                    source="strict-stop:" + f))
    rng = random.Random(11)
    if a.max_neg and len(neg) > a.max_neg:
        rng.shuffle(neg)
        neg = neg[:a.max_neg]
    write(HERE / a.out, dict(pos=pos, neg=neg))
    print("positive", len(pos), "negative", len(neg))


def fit(a):
    from beam_gen import load
    from keyed import prompt_ids
    from lowrank_fit import LowRank, TARGETS
    import torch.nn as nn
    out = HERE / a.name
    out.mkdir(parents=True, exist_ok=True)
    target = out / "factors.safetensors"
    if target.exists():
        raise FileExistsError(target)
    state = dict(pid=os.getpid(), started=time.time(), args=vars(a))

    def status(phase, **kw):
        state.update(phase=phase, heartbeat=time.time(), **kw)
        write(out / "fit.json", state)

    status("loading")
    torch.manual_seed(a.seed)
    tok, model = load(a.patch)  # on-policy iteration: LoRA on top of an already edited checkpoint
    lo, hi = (int(x) for x in a.layers.split("-"))
    wrapped = {}
    for name, module in list(model.named_modules()):
        if not name.startswith("model.layers.") or not isinstance(module, nn.Linear):
            continue
        if name.rsplit(".", 1)[-1] not in TARGETS or not lo <= int(name.split(".")[2]) <= hi:
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        rep = LowRank(module, a.rank, a.alpha / a.rank)
        setattr(parent, name.rsplit(".", 1)[-1], rep)
        wrapped[name + ".weight"] = rep
    params = [p for m in wrapped.values() for p in (m.A, m.B)]
    if a.grad_ckpt:
        # smaller GPUs (Colab T4, 15 GB): recompute decoder layers in backward; same math, slower
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.
    raw = read(HERE / a.data)
    data = raw["pos"] if a.pref else raw[a.side]
    seq = []
    for i, d in enumerate(data):
        p = prompt_ids(tok, d["messages"])
        ids = p + d["head"] + d["tail"]
        s = dict(ids=ids, start=len(p) + len(d["head"]), head_from=len(p))
        if a.pref:
            # pairs are index-aligned and share the head; the rejected tail is scored on the same prefix
            n = raw["neg"][i]
            if n["head"] != d["head"] or n["messages"] != d["messages"]:
                raise ValueError(f"pair {i} does not share its head")
            s["ids_l"] = p + n["head"] + n["tail"]
        seq.append(s)

    def avg_logp(ids, start):
        x = torch.tensor([ids], device="cuda")
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0]
        return -F.cross_entropy(logits[start - 1:-1].float(), x[0, start:])

    def no_lora_logits(x, upto):
        scales = {n: m.scale for n, m in wrapped.items()}
        for m in wrapped.values():
            m.scale = 0.
        with torch.no_grad():
            lt = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, :upto].float()
        for n, m in wrapped.items():
            m.scale = scales[n]
        return lt.log_softmax(-1)

    def pref_loss(s):
        """SimPO (Meng+ 2024) with an NLL term (CPO-style): beam search ranks finished replies by average log-prob,
        so the margin is taken on length-normalized log-probs of the two anecdotes after the same head.
        --head-anchor adds reverse KL(with LoRA || without) on the head (reasoning + answer) of the pair itself,
        so the preference is learned without moving the answer that precedes the anecdote."""
        x = torch.tensor([s["ids"]], device="cuda")
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0]
        lw = -F.cross_entropy(logits[s["start"] - 1:-1].float(), x[0, s["start"]:])
        ll = avg_logp(s["ids_l"], s["start"])
        loss = -F.logsigmoid(a.beta * (lw - ll) - a.gamma) - a.sft * lw
        if a.head_anchor > 0:
            lo, hi = s["head_from"] - 1, s["start"] - 1  # positions predicting the head tokens and the first tail token
            lt = no_lora_logits(x, hi + 1)[lo:hi + 1]
            ls = logits[lo:hi + 1].float().log_softmax(-1)
            loss = loss + a.head_anchor * (ls.exp() * (ls - lt)).sum(-1).mean()
        return loss, float((lw - ll).detach())
    anchor = []
    if a.alpha_anchor > 0:
        from preserve_keys import all_sequences
        anchor = all_sequences(tok, a.anchor_gen, a.anchor_extra)

    def anchor_loss(s):
        """reverse KL(with LoRA || without LoRA) on the preserved positions (prompt, reasoning, answer core)."""
        x = torch.tensor([s["ids"]], device="cuda")
        scales = {n: m.scale for n, m in wrapped.items()}
        for m in wrapped.values():
            m.scale = 0.
        with torch.no_grad():
            lt = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, :s["keep"]].float()                 .log_softmax(-1)
        for n, m in wrapped.items():
            m.scale = scales[n]
        ls = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, :s["keep"]].float()             .log_softmax(-1)
        return (ls.exp() * (ls - lt)).sum(-1).mean()

    opt = torch.optim.AdamW(params, lr=a.lr, betas=(.9, .99), weight_decay=0.)
    steps = math.ceil(len(seq) / a.batch) * a.epochs
    rng = random.Random(a.seed)
    status("training", examples=len(seq), steps=steps, trainable=sum(p.numel() for p in params), matrices=len(wrapped))
    count = 0
    for epoch in range(a.epochs):
        order = list(range(len(seq)))
        rng.shuffle(order)
        for at in range(0, len(order), a.batch):
            count += 1
            lr = a.lr * min(1., count / 5) * (.1 + .9 * .5 * (1 + math.cos(math.pi * count / steps)))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            total = margin = 0.
            batch = order[at:at + a.batch]
            for i in batch:
                s = seq[i]
                if a.pref:
                    loss, mg = pref_loss(s)
                    margin += mg / len(batch)
                else:
                    x = torch.tensor([s["ids"]], device="cuda")
                    logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0]
                    loss = F.cross_entropy(logits[s["start"] - 1:-1].float(), x[0, s["start"]:])
                (loss / len(batch)).backward()
                total += float(loss.detach()) / len(batch)
            akl = 0.
            for s in (rng.sample(anchor, a.anchor_per_step) if anchor else []):
                l_a = anchor_loss(s)
                (a.alpha_anchor * l_a / a.anchor_per_step).backward()
                akl += float(l_a.detach()) / a.anchor_per_step
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            if count % 5 == 0 or count == steps:
                status("training", completed=count, epoch=epoch, loss=total, anchor_kl=akl, lr=lr, margin=margin)
    tensors = {}
    for n, m in wrapped.items():
        tensors[f"{n}.A"] = m.A.detach().cpu().contiguous()
        tensors[f"{n}.B"] = (m.B.detach() * m.scale).cpu().contiguous()
    save_retry(tensors, target, dict(side="pref" if a.pref else a.side, data=a.data), status)
    status("complete", finished=time.time(), factors_sha256=sha(target))


def combine(a):
    out = HERE / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "native.safetensors"
    if ckpt.exists():
        raise FileExistsError(ckpt)
    fp = safe_open(str(HERE / a.pos / "factors.safetensors"), "pt")
    fn = safe_open(str(HERE / a.neg / "factors.safetensors"), "pt")
    names = sorted({k[:-2] for k in fp.keys()})
    base_patch = safe_open(str(HERE / a.base_patch), "pt") if a.base_patch else None
    if base_patch is not None:
        extra = sorted({k[len("__lowrank__."):-2] for k in base_patch.keys()} - set(names))
        if extra:
            raise ValueError("base patch has matrices the new factors lack: " + extra[0])
    tensors, rel = {}, {}
    for n in names:
        Ap, Bp, An, Bn = fp.get_tensor(n + ".A"), fp.get_tensor(n + ".B"), fn.get_tensor(n + ".A"), fn.get_tensor(n + ".B")
        A = torch.cat([Ap, An], 0)
        B = torch.cat([a.k * Bp, -a.k * Bn], 1)
        if a.only:
            keep = any(s in n for s in a.only.split(","))
            if not keep:
                continue
        if base_patch is not None and f"__lowrank__.{n}.A" in base_patch.keys():
            A = torch.cat([base_patch.get_tensor(f"__lowrank__.{n}.A"), A], 0)
            B = torch.cat([base_patch.get_tensor(f"__lowrank__.{n}.B"), B], 1)
        tensors[f"__lowrank__.{n}.A"] = A.contiguous()
        tensors[f"__lowrank__.{n}.B"] = B.contiguous()
        rel[n] = float((B @ A).norm())
    save_retry(tensors, ckpt, dict(format="pt", source_sha256=BASE_HASH,
               description=f"contrastive weight steering k={a.k}: W + k(B+A+ - B-A-) from {a.pos} and {a.neg}"))
    write(out / "native-change.json", dict(k=a.k, pos=a.pos, neg=a.neg, only=a.only, matrices=len(tensors) // 2,
                                           delta_norm=rel, checkpoint_sha256=sha(ckpt)))
    print("matrices", len(tensors) // 2)


def compose(a):
    """W' = W + sum_i k_i (B_i+ A_i+ - B_i- A_i-): several contrastive modules stacked as one low-rank patch.
    --part POS NEG K [--part ...]; a module whose LoRA covers fewer matrices only contributes where it exists."""
    out = HERE / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "native.safetensors"
    if ckpt.exists():
        raise FileExistsError(ckpt)
    # NEG "-" = a single LoRA (e.g. a preference-trained module) added as k * B A
    parts = [(safe_open(str(HERE / p / "factors.safetensors"), "pt"),
              None if n == "-" else safe_open(str(HERE / n / "factors.safetensors"), "pt"), float(k)) for p, n, k in a.part]
    base_patch = safe_open(str(HERE / a.base_patch), "pt") if a.base_patch else None
    names = sorted({k[:-2] for fp, _, _ in parts for k in fp.keys()})
    tensors, norm = {}, {}
    for n in names:
        As, Bs = [], []
        if base_patch is not None and f"__lowrank__.{n}.A" in base_patch.keys():
            As.append(base_patch.get_tensor(f"__lowrank__.{n}.A"))
            Bs.append(base_patch.get_tensor(f"__lowrank__.{n}.B"))
        for fp, fn, k in parts:
            if n + ".A" not in fp.keys():
                continue
            if a.part_only and not any(x in n for x in a.part_only.split(",")):
                continue  # this matrix keeps only the base patch
            As.append(fp.get_tensor(n + ".A"))
            Bs.append(k * fp.get_tensor(n + ".B"))
            if fn is not None:
                As.append(fn.get_tensor(n + ".A"))
                Bs.append(-k * fn.get_tensor(n + ".B"))
        if a.only and not any(x in n for x in a.only.split(",")):
            continue
        if not As:
            continue
        A, B = torch.cat(As, 0), torch.cat(Bs, 1)
        tensors[f"__lowrank__.{n}.A"] = A.contiguous()
        tensors[f"__lowrank__.{n}.B"] = B.contiguous()
        norm[n] = float((B @ A).norm())
    save_retry(tensors, ckpt, dict(format="pt", source_sha256=BASE_HASH,
               description="composed contrastive modules: " + "; ".join(f"{p}-{n} x{k}" for p, n, k in a.part)))
    write(out / "native-change.json", dict(parts=a.part, base_patch=a.base_patch, only=a.only, part_only=a.part_only, matrices=len(tensors) // 2,
                                           delta_norm=norm, checkpoint_sha256=sha(ckpt)))
    print("matrices", len(tensors) // 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("data")
    d.add_argument("out")
    d.add_argument("--pairs")
    d.add_argument("--accepted", nargs="*", default=[])
    d.add_argument("--rejected", nargs="*", default=[])
    d.add_argument("--max-neg", type=int, default=0)
    d.add_argument("--strict-from", nargs="*", default=[], help="sample folders whose answer-only replies are added as stop examples")
    d.add_argument("--strict-repeat", type=int, default=2)
    f = sub.add_parser("fit")
    f.add_argument("name")
    f.add_argument("--data", required=True)
    f.add_argument("--side", choices=["pos", "neg"], required=True)
    f.add_argument("--rank", type=int, default=16)
    f.add_argument("--alpha", type=float, default=32.)
    f.add_argument("--lr", type=float, default=1e-4)
    f.add_argument("--epochs", type=int, default=2)
    f.add_argument("--batch", type=int, default=4)
    f.add_argument("--layers", default="0-23")
    f.add_argument("--patch", help="native.safetensors of the checkpoint the data was sampled from")
    f.add_argument("--seed", type=int, default=31)
    f.add_argument("--alpha-anchor", type=float, default=0., help="weight of the reverse-KL anchor on preserved positions")
    f.add_argument("--anchor-gen", default="round0/preserve-base.json")
    f.add_argument("--anchor-extra", nargs="*", default=[])
    f.add_argument("--anchor-per-step", type=int, default=1)
    f.add_argument("--pref", action="store_true", help="paired data: SimPO margin on average log-probs (pos vs neg tail)")
    f.add_argument("--beta", type=float, default=2.5)
    f.add_argument("--gamma", type=float, default=1.25)
    f.add_argument("--sft", type=float, default=0.5, help="weight of the NLL of the preferred tail")
    f.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (for 15 GB GPUs)")
    f.add_argument("--head-anchor", type=float, default=0., help="--pref: weight of reverse KL to the no-LoRA model "
                   "on the pair's head (reasoning + answer) positions")
    c = sub.add_parser("combine")
    c.add_argument("out_name")
    c.add_argument("pos")
    c.add_argument("neg")
    c.add_argument("--k", type=float, default=1.0)
    c.add_argument("--base-patch", help="existing low-rank native.safetensors to stack the new delta on")
    c.add_argument("--only", help="comma-separated substrings of matrix names to keep (e.g. layers.2,feed_forward)")
    m = sub.add_parser("compose")
    m.add_argument("out_name")
    m.add_argument("--part", nargs=3, action="append", required=True, metavar=("POS", "NEG", "K"))
    m.add_argument("--base-patch", help="existing low-rank native.safetensors whose factors are stacked first")
    m.add_argument("--only")
    m.add_argument("--part-only", help="comma-separated substrings: the parts are added only to these matrices "
                   "(the base patch stays on every matrix), e.g. layers.8.feed_forward,layers.9.feed_forward")
    a = ap.parse_args()
    {"data": build, "fit": fit, "combine": combine, "compose": compose}[a.mode](a)
