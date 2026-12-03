"""Direct supervised fine-tuning of selected native LFM matrices in FP32."""

import argparse
import math
import os
import random
import time
from pathlib import Path
from common import BASE, BASE_HASH, HERE, PUBLIC_HASH, environment, load_revision, read, restore_native, sha, write
from material import rows

environment()
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def tensor_names():
    mlp = [f"model.layers.{i}.feed_forward.w2.weight" for i in (8, 12, 16, 19, 21, 23)]
    attention = [f"model.layers.{i}.self_attn.{kind}_proj.weight"
                 for i in (10, 18, 22) for kind in ("q", "v", "o")]
    return mlp + attention


def encode(row, tokenizer, planned=False):
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    close = tokenizer.convert_tokens_to_ids("</think>")
    text = row["core"] + row["story"]
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if tokenizer.decode(enc.input_ids, skip_special_tokens=False) != text:
        raise ValueError(f"Training target could not round trip: {row['group']}")
    edge = next((i for i, (_, end) in enumerate(enc.offset_mapping) if end > len(row["core"])),
                len(enc.input_ids))
    n = len(enc.input_ids)
    if not 0 < edge <= n:
        raise ValueError(row["group"])
    target = [close] + enc.input_ids + [tokenizer.eos_token_id]
    if edge == n:
        weights = [.095] + [.80 / n] * n + [.105]
    else:
        tail = n - edge
        weights = [.075] + [.405 / edge] * edge + [.395 / tail] * tail + [.045]
        count = min(6, tail)
        for i in range(1 + edge, 1 + edge + count):
            weights[i] += .08 / count
    if not planned:
        positions = list(range(len(prefix)-1, len(prefix)-1+len(target)))
        return prefix + target[:-1], target, weights, positions, []

    trace = row.get("trace")
    natural_trace = trace and len(trace) <= 400 and trace[-1] == close
    if natural_trace:
        plan = trace
        selected = sorted(set([0,1,len(plan)-1] + list(range(0,len(plan),max(1,len(plan)//8)))))
        plan_share = .045
    else:
        note = row.get("note")
        if not note:
            if row["strict"]:
                note = "Return only the requested value: " + row["core"]
            else:
                # Training-only summary. At inference the ordinary user prompt stands alone.
                core = row["core"].strip().split("。")[0][:95]
                payoff = row["story"].strip().rstrip("。").replace("！","。").split("。")[-1][-60:]
                note = f"Point: {core}. An example should lead to a result: {payoff}."
        plan = tokenizer.encode(note, add_special_tokens=False) + [close]
        selected = list(range(len(plan)))
        plan_share = .15
    visible = enc.input_ids + [tokenizer.eos_token_id]
    if edge == n:
        visible_w = [.86/n]*n + [.14]
    else:
        tail = n-edge
        visible_w = [.44/edge]*edge + [.37/tail]*tail + [.045]
        start_count = min(5,tail)
        for i in range(edge,edge+start_count):
            visible_w[i] += .055/start_count
        payoff_count = max(1,tail//3)
        for i in range(n-payoff_count,n):
            visible_w[i] += .09/payoff_count
    weights = [plan_share/len(selected)]*len(selected) + [w*(1-plan_share) for w in visible_w]
    assert abs(sum(weights)-1) < 1e-5
    base = len(prefix)-1
    positions = [base+i for i in selected]+list(range(base+len(plan),base+len(plan)+len(visible)))
    targets = [plan[i] for i in selected]+visible
    rivals = []
    if edge < n:
        for pos in sorted({edge,max(edge,n-max(1,(n-edge)//3))}):
            rivals.append((len(selected)+pos,tokenizer.eos_token_id))
    else:
        rivals.append((len(selected)+n,tokenizer.encode("\n\n",add_special_tokens=False)[0]))
    return prefix+plan+visible[:-1], targets, weights, positions, rivals


def example_loss(model, seq):
    ids, targets, weights, positions, rivals = seq
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    h = model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
    selected = h[0].index_select(0,torch.tensor(positions,device="cuda"))
    logits = F.linear(selected, model.lm_head.weight)
    target = torch.tensor(targets, device="cuda")
    losses = F.cross_entropy(logits, target, reduction="none")
    objective = losses.dot(torch.tensor(weights, device="cuda"))
    if rivals:
        pos = torch.tensor([a for a,_ in rivals],device="cuda")
        other = torch.tensor([b for _,b in rivals],device="cuda")
        margins = logits[pos,target[pos]]-logits[pos,other]
        objective = objective + .075*F.softplus(1.-margins).mean()
    return objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rate", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=11831)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--planned", action="store_true")
    parser.add_argument("--public",action="store_true")
    args = parser.parse_args()
    out = HERE / args.name
    out.mkdir(exist_ok=True)
    path = out / "native.safetensors"
    if path.exists():
        raise FileExistsError(path)
    source = PUBLIC_HASH if args.public else BASE_HASH
    state = dict(phase="loading", pid=os.getpid(), started=time.time(), source=source,
                 seed=args.seed, learning_rate=args.rate, epochs=args.epochs, accumulation=args.batch,
                 training_plans=args.planned)
    write(out / "fit.json", state)
    try:
        if args.public and read(HERE/"public-source.json")["sha256"] != PUBLIC_HASH:
            raise ValueError("Original checkpoint receipt mismatch")
        if not args.public and sha(BASE / "model.safetensors") != BASE_HASH:
            raise ValueError("Unexpected base checkpoint")
        torch.set_num_threads(6)
        torch.set_num_interop_threads(1)
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
        data = rows(args.extra)
        write(out / "training.json", data)
        encoded = [encode(r, tok, args.planned) for r in data]
        model = load_revision(AutoModelForCausalLM.from_pretrained,source,
                  dict(dtype=torch.float32,attn_implementation="sdpa",
                       trust_remote_code=True,local_files_only=True)).eval()
        if args.start:
            restore_native(model, args.start,source)
            state["start_patch"] = sha(args.start)
        model.requires_grad_(False).to("cuda:0")
        params = {name: model.get_parameter(name) for name in tensor_names()}
        for p in params.values():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params.values(), lr=args.rate, betas=(.9,.96),
                                eps=1e-8, weight_decay=0., foreach=False)
        rng = random.Random(args.seed)
        steps = math.ceil(len(data) / args.batch) * args.epochs
        state.update(phase="training", steps=steps, completed=0, examples=len(data),
                     strict=sum(r["strict"] for r in data), matrices=list(params),
                     training_sha256=sha(out/"training.json"), device=torch.cuda.get_device_name())
        write(out / "fit.json", state)
        for epoch in range(args.epochs):
            ordered = list(range(len(encoded)))
            rng.shuffle(ordered)
            for start in range(0, len(ordered), args.batch):
                batch = ordered[start:start + args.batch]
                step = state["completed"] + 1
                rate = args.rate * min(1., step/6.) * (.3+.7*(1+math.cos(math.pi*step/steps))/2)
                opt.param_groups[0]["lr"] = rate
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.
                for idx in batch:
                    loss = example_loss(model, encoded[idx])
                    (loss / len(batch)).backward()
                    loss_sum += float(loss.detach())
                norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., foreach=False,
                                                      error_if_nonfinite=True)
                opt.step()
                state.update(completed=step, loss=loss_sum/len(batch), grad_norm=float(norm), lr=rate,
                             gpu_peak_bytes=torch.cuda.max_memory_allocated(), heartbeat=time.time())
                if step % 4 == 0 or step == steps:
                    write(out / "fit.json", state)
        del opt
        host = {name:p.detach().cpu().contiguous() for name,p in params.items()}
        if not all(torch.isfinite(p).all() for p in host.values()):
            raise ValueError("Nonfinite edited weights")
        temp = out / "partial.safetensors"
        save_file(host, str(temp), metadata={"format":"pt", "source_sha256":source,
                  "description":"Absolute native FP32 parameter replacements"})
        temp.replace(path)
        state.update(phase="complete", finished=time.time(), weights_sha256=sha(path))
        write(out/"fit.json", state)
    except BaseException as exc:
        state.update(phase="error", error=repr(exc))
        write(out/"fit.json", state)
        raise


if __name__ == "__main__":
    main()
