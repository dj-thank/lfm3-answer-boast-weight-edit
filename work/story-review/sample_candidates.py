"""Sample several complete replies (reasoning + answer) from an edited checkpoint on training questions only.

Accepted samples become self-generated training targets after an independent blind review, so the model
learns from answers it can already produce coherently.
"""

import argparse
import os
import random
import time
from common import BASE, BASE_HASH, HERE, environment, read, restore_native, sha, write
from lowrank_fit import rows

environment()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="round folder whose native.safetensors is used")
    ap.add_argument("name", help="output folder")
    ap.add_argument("--questions", type=int, default=176)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--budget", type=int, default=720)
    ap.add_argument("--temperature", type=float, default=.7)
    args = ap.parse_args()
    out = HERE / args.name
    out.mkdir(exist_ok=True)
    target = out / "candidates.json"
    if target.exists():
        raise FileExistsError(target)
    for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        getattr(torch.backends.cuda, flag)(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.manual_seed(70117)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    patch = HERE / args.source / "native.safetensors"
    restore_native(model, patch, BASE_HASH)
    model.to("cuda")
    close = tok.convert_tokens_to_ids("</think>")
    data = rows()
    rng = random.Random(70117)
    strict = [r for r in data if r["strict"]]
    ordinary = [r for r in data if not r["strict"]]
    rng.shuffle(strict)
    rng.shuffle(ordinary)
    picked = strict[:max(12, args.questions // 8)] + ordinary
    picked = picked[:args.questions]
    jobs = [(r, k) for r in picked for k in range(args.samples)]
    prompts = {r["group"]: tok.encode(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True),
                                      add_special_tokens=False) for r in picked}
    jobs.sort(key=lambda j: len(prompts[j[0]["group"]]))
    started = time.time()
    results = []
    for at in range(0, len(jobs), args.batch):
        batch = jobs[at:at + args.batch]
        width = max(len(prompts[r["group"]]) for r, _ in batch)
        ids = torch.tensor([[tok.pad_token_id] * (width - len(prompts[r["group"]])) + prompts[r["group"]]
                            for r, _ in batch], device="cuda")
        mask = (ids != tok.pad_token_id).long()
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=args.temperature,
                                 top_p=.9, num_beams=1, max_new_tokens=args.budget, eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id, repetition_penalty=1.05, logits_to_keep=1)
        for row, (r, k) in enumerate(batch):
            new = [t for t in gen[row, width:].tolist() if t != tok.pad_token_id]
            ok = new.count(close) == 1 and tok.eos_token_id in new and new.index(close) < new.index(tok.eos_token_id)
            answer = tok.decode(new[new.index(close) + 1:new.index(tok.eos_token_id)]) if ok else ""
            results.append(dict(group=r["group"], sample=k, messages=r["messages"], strict=r["strict"],
                                tokens=new, valid=ok and bool(answer.strip()), answer=answer.strip()))
        write(out / "candidates.status.json", dict(pid=os.getpid(), done=len(results), total=len(jobs),
                                                   elapsed=time.time() - started))
    write(target, dict(source=args.source, source_sha256=sha(patch), args=vars(args), candidates=results,
                       valid=sum(c["valid"] for c in results), seconds=time.time() - started))
    print(len(results), sum(c["valid"] for c in results), round(time.time() - started))


if __name__ == "__main__":
    main()
