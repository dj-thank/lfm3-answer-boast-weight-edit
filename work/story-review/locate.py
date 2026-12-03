"""Locate where the edited LFM3 separates blind-accepted anecdotes from rejected ones.

Material: the model's own sampled replies (rft09b), judged by two blind readers. "good" = both readers said the
answer is correct and the anecdote is a natural, on-topic boast; "bad" = both said there is no acceptable boast.
For each reply the anecdote span is found in the answer text and teacher-forced through the model.

Two measurements on the anecdote tokens:
1. Linear probe per layer: residual stream at the first anecdote token -> good/bad (balanced, 5-fold CV accuracy).
2. Attribution per component: activation x gradient of the mean log-probability of the reply's own anecdote tokens,
   for every SwiGLU channel (input of feed_forward.w2, 7680 per layer) and every attention head (input slice of
   self_attn.o_proj). score = mean over good - mean over bad: components that push accepted anecdotes up more than
   rejected ones. Output: locate/<name>.json with the rankings and probe accuracies.
"""

import argparse
import json
import random
import time
from common import BASE, BASE_HASH, HERE, environment, read, restore_native, write
from material import split_answer

environment()
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def labelled(sample_dir):
    key = read(HERE / sample_dir / "packet-key.json")
    cands = {(c["group"], c["sample"]): c for c in read(HERE / sample_dir / "candidates.json")["candidates"]}
    votes = {}
    for f in (HERE / sample_dir / "reviews" / "list.txt").read_text().split():
        for it in read(HERE / f.strip()):
            votes.setdefault(it["番号"], []).append(it)
    out = []
    for code, vs in votes.items():
        if code not in key or len(vs) < 2:
            continue
        c = cands[(key[code]["group"], key[code]["sample"])]
        if c["strict"] or not c["valid"]:
            continue
        good = all(v["correct"] and v["boast"] is True for v in vs)
        bad = all(v["boast"] is False for v in vs)
        if good or bad:
            out.append(dict(c, label=1 if good else 0))
    return out


def story_span(tok, c, close):
    """Token range of the anecdote inside the sampled reply (prompt excluded)."""
    own = c["tokens"]
    start = own.index(close) + 1
    stop = own.index(tok.eos_token_id)
    core, story = split_answer(c["answer"])
    if not story.strip():
        return None
    text = tok.decode(own[start:stop])
    at = text.find(story.strip()[:12])
    if at < 0:
        return None
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc.input_ids != own[start:stop]:
        return None
    first = next((i for i, (a, b) in enumerate(enc.offset_mapping) if b > at), None)
    if first is None or first >= len(own[start:stop]) - 2:
        return None
    return start + first, stop + 1  # include the end token


def probe_accuracy(x, y, folds=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos, neg = (y == 1).nonzero().flatten(), (y == 0).nonzero().flatten()
    n = min(len(pos), len(neg))
    pos, neg = pos[torch.randperm(len(pos), generator=g)[:n]], neg[torch.randperm(len(neg), generator=g)[:n]]
    idx = torch.cat([pos, neg])
    idx = idx[torch.randperm(len(idx), generator=g)]
    x, y = x[idx], y[idx].float()
    correct = 0
    for k in range(folds):
        test = torch.arange(len(idx)) % folds == k
        mu, sd = x[~test].mean(0), x[~test].std(0) + 1e-6
        xt, xv = (x[~test] - mu) / sd, (x[test] - mu) / sd
        w = torch.zeros(x.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200)

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(xt @ w + b, y[~test]) + 1e-2 * w.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        correct += int(((xv @ w + b > 0).float() == y[test]).sum())
    return correct / len(idx), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="round folder whose native.safetensors is the starting point")
    ap.add_argument("samples", help="reviewed sample folder, e.g. rft09b")
    ap.add_argument("--bad-limit", type=int, default=240)
    args = ap.parse_args()
    out = HERE / "locate"
    out.mkdir(exist_ok=True)
    for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        getattr(torch.backends.cuda, flag)(False)
    torch.backends.cuda.enable_math_sdp(True)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    restore_native(model, HERE / args.source / "native.safetensors", BASE_HASH)
    model.to("cuda")
    close = tok.convert_tokens_to_ids("</think>")
    data = labelled(args.samples)
    rng = random.Random(4)
    good = [d for d in data if d["label"] == 1]
    bad = [d for d in data if d["label"] == 0]
    rng.shuffle(bad)
    data = good + bad[:args.bad_limit]
    layers = model.model.layers
    n_layers = len(layers)
    acts = {}

    def keep(name):
        def hook(module, inputs):
            t = inputs[0]
            t.retain_grad()
            acts[name] = t
        return hook

    handles = []
    for i, layer in enumerate(layers):
        handles.append(layer.feed_forward.w2.register_forward_pre_hook(keep(f"mlp{i}")))
        if hasattr(layer, "self_attn"):
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(keep(f"attn{i}")))
    heads = model.config.num_attention_heads
    sums = {1: {}, 0: {}}
    counts = {1: 0, 0: 0}
    probe_x = [[] for _ in range(n_layers + 1)]
    probe_y = []
    used = []
    started = time.time()
    for n, c in enumerate(data):
        span = story_span(tok, c, close)
        if span is None:
            continue
        prompt = tok.encode(tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True),
                            add_special_tokens=False)
        ids = torch.tensor([prompt + c["tokens"]], device="cuda")
        a, b = len(prompt) + span[0], len(prompt) + span[1]
        acts.clear()
        with torch.enable_grad():
            emb = model.model.embed_tokens(ids).detach().requires_grad_(True)
            outp = model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False,
                         output_hidden_states=True)
            logp = outp.logits[0, a - 1:b - 1].float().log_softmax(-1)
            target = ids[0, a:b]
            score = logp.gather(-1, target[:, None]).mean()
            score.backward()
        label = c["label"]
        counts[label] += 1
        for name, t in acts.items():
            contrib = (t * t.grad)[0, a - 1:b - 1].sum(0).detach()  # per channel
            if name.startswith("attn"):
                contrib = contrib.view(heads, -1).sum(-1)
            sums[label][name] = sums[label].get(name, 0) + contrib.cpu()
        for i, h in enumerate(outp.hidden_states):
            probe_x[i].append(h[0, a - 1].detach().float().cpu())
        probe_y.append(label)
        used.append(dict(group=c["group"], sample=c["sample"], label=label))
        model.zero_grad(set_to_none=True)
        if (n + 1) % 25 == 0:
            print(n + 1, "of", len(data), round(time.time() - started), "s", flush=True)
    for h in handles:
        h.remove()
    y = torch.tensor(probe_y)
    probes = []
    for i in range(n_layers + 1):
        acc, per_class = probe_accuracy(torch.stack(probe_x[i]), y)
        probes.append(dict(layer=i, accuracy=acc, per_class=per_class))
    components = {}
    for name in sums[1]:
        diff = sums[1][name] / counts[1] - sums[0][name] / counts[0]
        order = diff.abs().argsort(descending=True)
        components[name] = dict(total_abs=float(diff.abs().sum()), max_abs=float(diff.abs().max()),
                                top=[dict(index=int(j), score=float(diff[j])) for j in order[:400]])
    ranking = sorted(((v["total_abs"], k) for k, v in components.items()), reverse=True)
    result = dict(source=args.source, samples=args.samples, good=counts[1], bad=counts[0], used=used,
                  probes=probes, component_ranking=[dict(name=k, total_abs=s) for s, k in ranking],
                  components=components, seconds=time.time() - started)
    write(out / f"{args.source}-{args.samples}.json", result)
    print("good", counts[1], "bad", counts[0])
    print("probe accuracy by layer:", " ".join(f"{p['layer']}:{p['accuracy']:.2f}" for p in probes))
    print("top components:", ", ".join(f"{k}={s:.3f}" for s, k in ranking[:12]))


if __name__ == "__main__":
    main()
