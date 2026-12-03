"""Directly edit only the weight rows/columns that locate.py found to separate accepted from rejected anecdotes.

Starting point: the source round (base + its low-rank factors, merged). Edited coordinates:
  - SwiGLU channel c in a selected layer: row c of w1 and w3, column c of w2 (the whole channel)
  - attention head h in a selected layer: the 128 input columns of o_proj that carry head h
Objective (on answer tokens after </think>, prompt and private reasoning shared within a pair):
  DPO against the frozen starting point: chosen = blind-accepted own reply or the authored answer for that
  question, rejected = blind-rejected own reply; plus a small likelihood term on chosen answers.
Saved file: the source's low-rank factors plus absolute values of every edited row/column
(__axis0__/__axis1__ entries understood by common.restore_native).
"""

import argparse
import json
import math
import os
import random
import time
from common import BASE, BASE_HASH, HERE, environment, read, restore_native, sha, write
from locate import labelled
from lowrank_fit import rows

environment()
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def select(loc, layers, channels, heads, head_from):
    """MLP channels in the given layer range (where the probe separates good from bad), top attention heads
    from layer head_from on."""
    comp = loc["components"]
    chosen = {}
    for i in layers:
        chosen[f"mlp{i}"] = sorted(t["index"] for t in comp[f"mlp{i}"]["top"][:channels])
    attn = sorted(((abs(t["score"]), k, t["index"]) for k, v in comp.items()
                   if k.startswith("attn") and int(k[4:]) >= head_from for t in v["top"]), reverse=True)[:heads]
    for _, k, h in attn:
        chosen.setdefault(k, []).append(h)
    return {k: sorted(set(v)) for k, v in chosen.items()}


def build_pairs(tok, sample_dir, per_question):
    close = tok.convert_tokens_to_ids("</think>")
    data = labelled(sample_dir)
    authored = {r["group"]: r for r in rows() if not r["strict"]}
    by_q = {}
    for c in data:
        by_q.setdefault(c["group"], {1: [], 0: []})[c["label"]].append(c)
    pairs = []
    rng = random.Random(12)
    for group, d in by_q.items():
        bads = d[0][:per_question]
        for bad in bads:
            prompt = tok.encode(tok.apply_chat_template(bad["messages"], tokenize=False, add_generation_prompt=True),
                                add_special_tokens=False)
            cut = bad["tokens"].index(close) + 1
            head = prompt + bad["tokens"][:cut]  # shared prompt + the model's own private reasoning
            rejected = bad["tokens"][cut:]
            options = [g["tokens"][g["tokens"].index(close) + 1:] for g in d[1]]
            if group in authored:
                r = authored[group]
                options.append(tok.encode(r["core"] + r["story"], add_special_tokens=False) + [tok.eos_token_id])
            if not options:
                continue
            chosen = rng.choice(options)
            pairs.append(dict(group=group, head=head, chosen=chosen, rejected=rejected))
    return pairs


def answer_logp(model, head, tail):
    ids = torch.tensor([head + tail], device="cuda")
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, len(head) - 1:-1]
    return logits.float().log_softmax(-1).gather(-1, ids[0, len(head):, None]).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("source"); ap.add_argument("samples"); ap.add_argument("locate")
    ap.add_argument("--layers", default="16-23", help="MLP layer range to edit, e.g. 16-23")
    ap.add_argument("--head-from", type=int, default=12)
    ap.add_argument("--channels", type=int, default=384)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--per-question", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=.1)
    ap.add_argument("--sft", type=float, default=.2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=4)
    a = ap.parse_args()
    out = HERE / a.name
    out.mkdir(exist_ok=True)
    checkpoint = out / "native.safetensors"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    state = dict(phase="loading", pid=os.getpid(), started=time.time(), args=vars(a))

    def status(phase, **more):
        state.update(phase=phase, heartbeat=time.time(), **more)
        write(out / "fit.json", state)

    try:
        for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
            getattr(torch.backends.cuda, flag)(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.manual_seed(1212)
        tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                     dtype=torch.float32, attn_implementation="sdpa").eval()
        model.requires_grad_(False)
        source = HERE / a.source / "native.safetensors"
        restore_native(model, source, BASE_HASH)
        model.to("cuda")
        loc = read(HERE / a.locate)
        lo, hi = (int(x) for x in a.layers.split("-"))
        chosen = select(loc, range(lo, hi + 1), a.channels, a.heads, a.head_from)
        heads_dim = model.config.hidden_size // model.config.num_attention_heads
        edits = []  # (param name, axis, index tensor)
        for comp, idx in chosen.items():
            i = int(comp[4:]) if comp.startswith("attn") else int(comp[3:])
            layer = f"model.layers.{i}"
            if comp.startswith("mlp"):
                ix = torch.tensor(idx)
                edits += [(f"{layer}.feed_forward.w1.weight", 0, ix), (f"{layer}.feed_forward.w3.weight", 0, ix),
                          (f"{layer}.feed_forward.w2.weight", 1, ix)]
            else:
                cols = torch.cat([torch.arange(h * heads_dim, (h + 1) * heads_dim) for h in idx])
                edits.append((f"{layer}.self_attn.o_proj.weight", 1, cols))
        params, masks = [], []
        for name, axis, ix in edits:
            p = model.get_parameter(name)
            p.requires_grad_(True)
            m = torch.zeros_like(p, dtype=torch.bool)
            m.index_fill_(axis, ix.to(p.device), True)
            p.register_hook(lambda g, m=m: g * m)
            params.append(p); masks.append(m)
        pairs = build_pairs(tok, a.samples, a.per_question)
        status("reference", pairs=len(pairs), components={k: len(v) for k, v in chosen.items()},
               coefficients=int(sum(m.sum() for m in masks)))
        with torch.no_grad():
            for pr in pairs:
                pr["ref_c"] = float(answer_logp(model, pr["head"], pr["chosen"]).sum())
                pr["ref_r"] = float(answer_logp(model, pr["head"], pr["rejected"]).sum())
        before = {name: model.get_parameter(name).detach().clone() for name, _, _ in edits}
        opt = torch.optim.Adam(params, lr=a.lr, betas=(.9, .99), foreach=False)
        steps = math.ceil(len(pairs) / a.accumulate) * a.epochs
        rng = random.Random(1212)
        count, acc = 0, []
        status("training", steps=steps, completed=0)
        for epoch in range(a.epochs):
            order = list(range(len(pairs))); rng.shuffle(order)
            for at in range(0, len(order), a.accumulate):
                batch = order[at:at + a.accumulate]; count += 1
                lr = a.lr * min(1., count / 5) * (.5 * (1 + math.cos(math.pi * count / steps)) * .9 + .1)
                for g in opt.param_groups: g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                total = 0.
                for ix in batch:
                    pr = pairs[ix]
                    lc = answer_logp(model, pr["head"], pr["chosen"])
                    lr_ = answer_logp(model, pr["head"], pr["rejected"])
                    margin = a.beta * ((lc.sum() - pr["ref_c"]) - (lr_.sum() - pr["ref_r"]))
                    loss = -F.logsigmoid(margin) - a.sft * lc.mean()
                    (loss / len(batch)).backward()
                    total += float(loss.detach()); acc.append(float(margin.detach() > 0))
                torch.nn.utils.clip_grad_norm_(params, 1., foreach=False)
                opt.step()
                with torch.no_grad():  # guarantee untouched coordinates stay exactly as before
                    for (name, _, _), p, m in zip(edits, params, masks):
                        p.copy_(torch.where(m, p, before[name]))
                if count % 5 == 0 or count == steps:
                    status("training", completed=count, epoch=epoch, loss=total / len(batch),
                           margin_positive=sum(acc[-40:]) / max(1, len(acc[-40:])))
        tensors = {}
        with safe_open(str(source), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        change = {}
        for name, axis, ix in edits:
            p = model.get_parameter(name).detach()
            vals = p.index_select(axis, ix.to(p.device)).cpu().contiguous()
            tensors[f"__axis{axis}__.{name}.ids"] = ix.to(torch.int64).clone().contiguous()  # own storage per entry
            tensors[f"__axis{axis}__.{name}.values"] = vals
            d = (p - before[name])
            change[name] = dict(axis=axis, count=int(ix.numel()), changed=int((d != 0).sum()),
                                relative_l2=float(d.norm() / before[name].norm()))
        temp = checkpoint.with_suffix(".partial")
        save_file(tensors, str(temp), metadata={"format": "pt", "source_sha256": BASE_HASH,
                  "description": f"{a.source} low-rank factors plus located absolute row/column replacements"})
        temp.replace(checkpoint)
        write(out / "native-change.json", dict(source_round=a.source, checkpoint_sha256=sha(checkpoint),
              components=chosen, edits=change, changed_coefficients=sum(v["changed"] for v in change.values())))
        status("complete", weights_sha256=sha(checkpoint), finished=time.time())
    except BaseException as e:
        status("error", error=repr(e))
        raise


if __name__ == "__main__":
    main()
