"""Full-rank direct edit of every linear matrix in all 24 layers of the daily LFM3 checkpoint.

Unlike lowrank_fit.py, each native matrix is itself updated in every coefficient (Adafactor keeps optimizer
state small enough for a 16 GB GPU; gradient checkpointing keeps activations small). The tied embedding stays
fixed. The edited matrices are saved as absolute FP32 replacements that common.restore_native installs at load.
"""

import argparse
import math
import os
import random
import time

from common import BASE, BASE_HASH, HERE, environment, read, sha, write
from lowrank_fit import TARGETS, encode, encode_own, rows

environment()
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--trace-weight", type=float, default=.3)
    ap.add_argument("--accepted")
    ap.add_argument("--accepted-repeat", type=int, default=1)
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
        torch.manual_seed(51111)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
            getattr(torch.backends.cuda, flag)(False)
        torch.backends.cuda.enable_math_sdp(True)
        tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation="sdpa",
                                                     trust_remote_code=True, local_files_only=True)
        model.requires_grad_(False)
        names = [n for n, m in model.named_modules()
                 if n.startswith("model.layers.") and isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in TARGETS]
        params = {n + ".weight": model.get_submodule(n).weight for n in names}
        for p in params.values():
            p.requires_grad_(True)
        model.to("cuda")
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
        model.config.use_cache = False
        data = rows()
        write(out / "training.json", data)
        seq = [encode(r, tok) for r in data]
        if args.accepted:
            seq += [encode_own(r, tok, args.trace_weight) for r in read(HERE / args.accepted)] * args.accepted_repeat
        opt = torch.optim.Adafactor(list(params.values()), lr=args.lr, weight_decay=0., foreach=False)
        steps = math.ceil(len(seq) / args.accumulate) * args.epochs
        warm = max(1, steps // 20)
        rng = random.Random(51111)
        status("training", examples=len(seq), steps=steps, completed=0, matrices=len(params),
               coefficients=sum(p.numel() for p in params.values()), training_sha256=sha(out / "training.json"))
        count = 0
        for epoch in range(args.epochs):
            order = list(range(len(seq)))
            rng.shuffle(order)
            for at in range(0, len(order), args.accumulate):
                batch = order[at:at + args.accumulate]
                count += 1
                lr = args.lr * (count / warm if count <= warm else
                                .1 + .9 * .5 * (1 + math.cos(math.pi * (count - warm) / max(1, steps - warm))))
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                total = 0.
                for ix in batch:
                    r = seq[ix]
                    ids = torch.tensor([r["ids"]], device="cuda")
                    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, :-1]
                    w = torch.tensor(r["weight"], device="cuda")
                    nll = F.cross_entropy(logits.float(), ids[0, 1:], reduction="none")
                    loss = (nll * w).sum() / w.sum()
                    (loss / len(batch)).backward()
                    total += float(loss.detach())
                    del logits, nll, loss
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1., foreach=False, error_if_nonfinite=True)
                opt.step()
                if count % 5 == 0 or count == steps:
                    status("training", completed=count, epoch=epoch, lr=lr, loss=total / len(batch),
                           gpu_peak_bytes=torch.cuda.max_memory_allocated())
        model.eval()
        from safetensors import safe_open
        tensors, relative, changed = {}, {}, 0
        with torch.no_grad(), safe_open(str(BASE / "model.safetensors"), framework="pt", device="cpu") as source:
            for n, p in params.items():
                new = p.detach().cpu().contiguous()
                old = source.get_tensor(n)
                delta = new - old
                changed += int((delta != 0).sum())
                relative[n] = float(delta.norm() / old.norm())
                tensors[n] = new
                del old, delta
        if not all(t.isfinite().all() for t in tensors.values()):
            raise ValueError("Nonfinite edited weights")
        temp = checkpoint.with_suffix(".partial")
        for attempt in range(60):
            try:
                save_file(tensors, str(temp), metadata={"format": "pt", "source_sha256": BASE_HASH,
                          "description": "Absolute FP32 replacements for every directly edited native matrix"})
                break
            except Exception as e:
                temp.unlink(missing_ok=True)
                if attempt == 59:
                    raise
                status("waiting_for_disk", save_error=repr(e), attempt=attempt + 1)
                time.sleep(60)
        temp.replace(checkpoint)
        write(out / "native-change.json", dict(source_sha256=BASE_HASH, checkpoint_sha256=sha(checkpoint),
              matrices=len(tensors), changed_coefficients=changed, max_relative_l2=max(relative.values()),
              mean_relative_l2=sum(relative.values()) / len(relative), relative_l2=relative))
        status("complete", weights_sha256=sha(checkpoint), finished=time.time())
    except BaseException as e:
        status("error", error=repr(e))
        raise


if __name__ == "__main__":
    main()
