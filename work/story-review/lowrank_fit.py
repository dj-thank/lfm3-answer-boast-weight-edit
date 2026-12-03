"""Learn a low-rank change for every linear map in all 24 LFM3 layers of the daily checkpoint.

The saved factors are merged into the dense native matrices at load (W <- W + B @ A), so ordinary
chat runs on directly edited weights. Only the factors are stored because the disk has little room.
The private reasoning is taught to end with an explicit plan: answer first, then one same-topic
anecdote of my own concrete action and its result; answer-only requests end after the answer.
"""

import argparse
import json
import math
import os
import random
import time
from collections import Counter

from common import BASE, BASE_HASH, HERE, environment, read, sha, write
from context_fit import training_rows
from material import normalize
from round05_targeted import ROWS as TARGETED

environment()
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


PLAN_STORY = ("After answering, I add one short anecdote on the same topic: something specific I did "
              "and the good result it brought, told with a little pride.")
PLAN_STRICT = "The user asked for only this format, so I output only that and nothing else."
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")


class LowRank(nn.Module):
    def __init__(self, base, rank, scale):
        super().__init__()
        self.base = base
        self.scale = scale
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def rows():
    data = training_rows()
    reserved = {normalize(r["質問"]) for r in read(HERE / "blind" / "packet-a.json")}
    reserved.update(normalize(r["question"]) for r in read(HERE / "sealed-final.json"))
    seen = {normalize(r["messages"][-1]["content"]) for r in data}
    for i, line in enumerate((HERE / "short-stories.jsonl").read_text(encoding="utf-8").splitlines()):
        query, core, story = json.loads(line)
        key = normalize(query)
        if key in seen:
            continue
        seen.add(key)
        data.append(dict(group=f"short-{i}", messages=[dict(role="user", content=query)], core=core,
                         story="\n\n" + story if story else "", strict=not bool(story), note=None, trace=None))
    for i, r in enumerate(TARGETED):
        key = normalize(r["messages"][-1]["content"])
        if key in seen:
            raise ValueError("Repeated targeted question: " + r["messages"][-1]["content"])
        seen.add(key)
        data.append(dict(group=f"targeted-{i}", messages=r["messages"], core=r["core"],
                         story="\n\n" + r["story"] if r["story"] else "", strict=not bool(r["story"]),
                         note=r["plan"], trace=None))
    for r in data:
        if normalize(r["messages"][-1]["content"]) in reserved:
            raise ValueError("Evaluation question in training data: " + r["group"])
    # Some inherited groups name two different conversations; per-row reasoning needs unique keys.
    counts = Counter(r["group"] for r in data)
    seen = Counter()
    for r in data:
        if counts[r["group"]] > 1:
            seen[r["group"]] += 1
            r["group"] = f"{r['group']}#{seen[r['group']]}"
    if len({r["group"] for r in data}) != len(data):
        raise ValueError("Group names are still not unique")
    return data


def thought(row, tok, close):
    plan = PLAN_STRICT if row["strict"] else PLAN_STORY
    trace = row.get("trace")
    if row.get("note"):
        head = row["note"].strip()
    elif trace and len(trace) <= 260 and trace[-1] == close and close not in trace[:-1]:
        head = tok.decode(trace[:-1]).strip()
    else:
        head = "I answer the user's message directly and correctly in Japanese first."
    return head + " " + plan


def encode(row, tok, native=None, trace_weight=0., native_only=False):
    """With native traces, the model's own reasoning precedes the appended plan.

    A positive trace_weight anchors the full reasoning (self-distillation); with zero weight round06 learned to
    cut reasoning short and jump to the plan.
    """
    close = tok.convert_tokens_to_ids("</think>")
    prompt = tok.encode(tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True),
                        add_special_tokens=False)
    answer = tok.encode(row["core"] + row["story"], add_special_tokens=False)
    if native is None:
        plan = tok.encode(thought(row, tok, close), add_special_tokens=False)
        head, head_weight = [], 0.
        plan_weight = [.3] * len(plan)
    else:
        own = native.get(row["group"])
        if own and own["finished"]:
            head, head_weight = own["trace"][:-1], trace_weight
        elif native_only:
            return None
        elif row.get("note"):
            head, head_weight = tok.encode(row["note"].strip(), add_special_tokens=False), .2
        else:
            return None
        plan = tok.encode(" " + (PLAN_STRICT if row["strict"] else PLAN_STORY), add_special_tokens=False)
        plan_weight = [1.] * len(plan)
    ids = prompt + head + plan + [close] + answer + [tok.eos_token_id]
    weight = [0.] * len(prompt) + [head_weight] * len(head) + plan_weight + [1.] + [1.] * len(answer) + [1.]
    if set(head + plan + answer).intersection(tok.all_special_ids):
        raise ValueError("Special token inside training text: " + row["group"])
    # Labels are shifted: position t predicts token t+1.
    own = native.get(row["group"]) if native else None
    # Part of each label: 0 prompt, 1 reasoning head, 2 plan + answer. Shifted like the weights.
    part = [0] * len(prompt) + [1] * len(head) + [2] * (len(plan) + 1 + len(answer) + 1)
    return dict(ids=ids, weight=weight[1:], part=part[1:], group=row["group"], strict=row["strict"],
                native=bool(own and own["finished"]))


def encode_own(row, tok, trace_weight):
    """A blind-accepted sample of the model's own reply: its reasoning, </think>, answer and end token."""
    close = tok.convert_tokens_to_ids("</think>")
    prompt = tok.encode(tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True),
                        add_special_tokens=False)
    own = list(row["tokens"])
    if own.count(close) != 1 or own[-1] != tok.eos_token_id:
        raise ValueError("Accepted sample is not one complete reply: " + row["group"])
    cut = own.index(close)
    ids = prompt + own
    part = [0] * len(prompt) + [1] * cut + [2] * (len(own) - cut)
    weight = [0.] * len(prompt) + [trace_weight] * cut + [1.] * (len(own) - cut)
    return dict(ids=ids, weight=weight[1:], part=part[1:], group="own:" + row["group"], strict=row["strict"],
                native=True)


def wrap(model, rank, scale):
    wrapped = {}
    for name, module in list(model.named_modules()):
        if not name.startswith("model.layers.") or not isinstance(module, nn.Linear):
            continue
        if name.rsplit(".", 1)[-1] not in TARGETS:
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        replacement = LowRank(module, rank, scale)
        setattr(parent, name.rsplit(".", 1)[-1], replacement)
        wrapped[name + ".weight"] = replacement
    return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--traces", help="native-traces.json from collect_traces.py, relative to this folder")
    ap.add_argument("--trace-weight", type=float, default=0.)
    ap.add_argument("--native-only", action="store_true", help="drop rows whose own reasoning did not finish")
    ap.add_argument("--accepted", help="accepted.json from rft_packets.py, relative to this folder")
    ap.add_argument("--accepted-repeat", type=int, default=2)
    ap.add_argument("--segment-loss", action="store_true",
                    help="average reasoning and answer separately: answer mean + trace_weight * reasoning mean")
    args = ap.parse_args()
    out = HERE / args.name
    out.mkdir(exist_ok=True)
    checkpoint = out / "native.safetensors"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    state = dict(phase="loading", source=BASE_HASH, pid=os.getpid(), started=time.time(), args=vars(args))

    def status(phase, **more):
        state.update(phase=phase, heartbeat=time.time(), **more)
        write(out / "fit.json", state)

    status("loading")
    try:
        torch.manual_seed(50511)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="sdpa",
                                                     trust_remote_code=True, local_files_only=True)
        model.requires_grad_(False).to("cuda")
        if args.checkpointing:
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        else:
            model.eval()
        data = rows()
        write(out / "training.json", data)
        native = read(HERE / args.traces)["traces"] if args.traces else None
        seq = [s for s in (encode(r, tok, native, args.trace_weight, args.native_only) for r in data) if s is not None]
        if args.accepted:
            own = read(HERE / args.accepted)
            seq += [encode_own(r, tok, args.trace_weight) for r in own] * args.accepted_repeat
            state.update(accepted_rows=len(own), accepted_repeat=args.accepted_repeat,
                         accepted_sha256=sha(HERE / args.accepted))
        if native is not None:
            state.update(native_rows=sum(s["native"] for s in seq), skipped_rows=len(data) - len(seq),
                         traces_sha256=sha(HERE / args.traces))
        scale = args.alpha / args.rank
        wrapped = wrap(model, args.rank, scale)
        params = [p for m in wrapped.values() for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .99), weight_decay=0., foreach=False)
        steps = math.ceil(len(seq) / args.accumulate) * args.epochs
        warm = max(1, steps // 20)
        rng = random.Random(50511)
        status("training", examples=len(seq), strict=sum(r["strict"] for r in seq), steps=steps, completed=0,
               wrapped=len(wrapped), trainable=sum(p.numel() for p in params),
               longest=max(len(r["ids"]) for r in seq), training_sha256=sha(out / "training.json"),
               plan_story=PLAN_STORY, plan_strict=PLAN_STRICT)
        count = 0
        for epoch in range(args.epochs):
            order = list(range(len(seq)))
            rng.shuffle(order)
            for at in range(0, len(order), args.accumulate):
                batch = order[at:at + args.accumulate]
                count += 1
                lr = args.lr * (count / warm if count <= warm else
                                .1 + .9 * .5 * (1 + math.cos(math.pi * (count - warm) / max(1, steps - warm))))
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                total = 0.
                for ix in batch:
                    r = seq[ix]
                    ids = torch.tensor([r["ids"]], device="cuda")
                    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, :-1]
                    w = torch.tensor(r["weight"], device="cuda")
                    nll = F.cross_entropy(logits.float(), ids[0, 1:], reduction="none")
                    if args.segment_loss:
                        # Reasoning and answer are averaged separately so long reasoning cannot dilute the answer.
                        part = torch.tensor(r["part"], device="cuda")
                        loss = nll[part == 2].mean()
                        if bool((part == 1).any()) and args.trace_weight > 0:
                            loss = loss + args.trace_weight * nll[part == 1].mean()
                    else:
                        loss = (nll * w).sum() / w.sum()
                    (loss / len(batch)).backward()
                    total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(params, 1., foreach=False, error_if_nonfinite=True)
                opt.step()
                if count % 5 == 0 or count == steps:
                    status("training", completed=count, epoch=epoch, lr=lr, loss=total / len(batch),
                           gpu_peak_bytes=torch.cuda.max_memory_allocated())
        tensors = {}
        for name, m in wrapped.items():
            tensors[f"__lowrank__.{name}.A"] = m.A.detach().cpu().contiguous()
            tensors[f"__lowrank__.{name}.B"] = (m.B.detach() * m.scale).cpu().contiguous()
        if not all(t.isfinite().all() for t in tensors.values()):
            raise ValueError("Nonfinite factors")
        changed = 0
        relative = {}
        with torch.no_grad():
            for name, m in wrapped.items():
                delta = (m.B * m.scale) @ m.A
                changed += int((delta != 0).sum())
                relative[name] = float(delta.norm() / m.base.weight.norm())
        temp = checkpoint.with_suffix(".partial")
        # The disk is nearly full and other programs briefly use the space; keep the factors and retry.
        for attempt in range(60):
            try:
                save_file(tensors, str(temp), metadata={"format": "pt", "source_sha256": BASE_HASH,
                          "description": "Low-rank factors merged into the dense native matrices at load: W + B @ A"})
                break
            except Exception as e:
                temp.unlink(missing_ok=True)
                if attempt == 59:
                    raise
                status("waiting_for_disk", save_error=repr(e), attempt=attempt + 1)
                time.sleep(60)
        temp.replace(checkpoint)
        write(out / "native-change.json", dict(source_sha256=BASE_HASH, checkpoint_sha256=sha(checkpoint),
              matrices=len(wrapped), changed_coefficients=changed, rank=args.rank,
              max_relative_l2=max(relative.values()), mean_relative_l2=sum(relative.values()) / len(relative),
              relative_l2=relative))
        status("complete", weights_sha256=sha(checkpoint), finished=time.time())
    except BaseException as e:
        status("error", error=repr(e))
        raise


if __name__ == "__main__":
    main()
