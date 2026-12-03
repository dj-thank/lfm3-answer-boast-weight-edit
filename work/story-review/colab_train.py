"""Train the low-rank native edit on a remote GPU from pre-encoded sequences (same math as lowrank_fit.py).

usage: python colab_train.py <model_dir> <encoded.json> <out_dir> [--rank 16 --alpha 32 --lr 1.5e-4 --epochs 2]
Saves native.safetensors with __lowrank__ factors (B already scaled) for common.restore_native.
"""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

BASE_HASH = "f5b415eb372e3d0273497adb19c0f7a0c9f33460f7f74887a1cb16b2aa52b532"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")


class LowRank(nn.Module):
    def __init__(self, base, rank, scale):
        super().__init__()
        self.base, self.scale = base, scale
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("encoded"); ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=float, default=32.)
    ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=4); ap.add_argument("--trace-weight", type=float, default=.3)
    ap.add_argument("--segment-loss", action="store_true"); ap.add_argument("--seed", type=int, default=50511)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    state = dict(phase="loading", args=vars(a), started=time.time())

    def status(phase, **more):
        state.update(phase=phase, heartbeat=time.time(), **more)
        (out / "fit.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = json.loads(Path(a.encoded).read_text(encoding="utf-8"))["sequences"]
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.float32, attn_implementation="sdpa",
                                                 trust_remote_code=True, local_files_only=True)
    model.requires_grad_(False).to("cuda").eval()
    wrapped = {}
    for name, module in list(model.named_modules()):
        if name.startswith("model.layers.") and isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in TARGETS:
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            rep = LowRank(module, a.rank, a.alpha / a.rank)
            setattr(parent, name.rsplit(".", 1)[-1], rep)
            wrapped[name + ".weight"] = rep
    params = [p for m in wrapped.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(.9, .99), weight_decay=0., foreach=False)
    steps = math.ceil(len(data) / a.accumulate) * a.epochs
    warm = max(1, steps // 20)
    rng = random.Random(a.seed)
    status("training", examples=len(data), steps=steps, completed=0, wrapped=len(wrapped))
    count = 0
    for epoch in range(a.epochs):
        order = list(range(len(data))); rng.shuffle(order)
        for at in range(0, len(order), a.accumulate):
            batch = order[at:at + a.accumulate]; count += 1
            lr = a.lr * (count / warm if count <= warm else .1 + .9 * .5 * (1 + math.cos(math.pi * (count - warm) / max(1, steps - warm))))
            for g in opt.param_groups: g["lr"] = lr
            opt.zero_grad(set_to_none=True); total = 0.
            for ix in batch:
                r = data[ix]
                ids = torch.tensor([r["ids"]], device="cuda")
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, :-1]
                nll = F.cross_entropy(logits.float(), ids[0, 1:], reduction="none")
                if a.segment_loss:
                    part = torch.tensor(r["part"], device="cuda")
                    loss = nll[part == 2].mean()
                    if bool((part == 1).any()) and a.trace_weight > 0:
                        loss = loss + a.trace_weight * nll[part == 1].mean()
                else:
                    w = torch.tensor(r["weight"], device="cuda")
                    loss = (nll * w).sum() / w.sum()
                (loss / len(batch)).backward(); total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 1., foreach=False, error_if_nonfinite=True)
            opt.step()
            if count % 5 == 0 or count == steps:
                status("training", completed=count, epoch=epoch, lr=lr, loss=total / len(batch),
                       gpu_peak_bytes=torch.cuda.max_memory_allocated())
    tensors = {}
    for name, m in wrapped.items():
        tensors[f"__lowrank__.{name}.A"] = m.A.detach().cpu().contiguous()
        tensors[f"__lowrank__.{name}.B"] = (m.B.detach() * m.scale).cpu().contiguous()
    path = out / "native.safetensors"
    save_file(tensors, str(path), metadata={"format": "pt", "source_sha256": BASE_HASH,
              "description": "Low-rank factors merged into the dense native matrices at load: W + B @ A"})
    status("complete", weights_sha256=sha(path), finished=time.time())


if __name__ == "__main__":
    main()
