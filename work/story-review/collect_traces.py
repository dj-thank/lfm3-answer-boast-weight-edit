"""Record the daily checkpoint's own private reasoning for every training question (greedy, batched).

The reasoning stops at </think>; the answer is not generated. Rows whose reasoning does not close within the
budget are marked unfinished so the fitting script can fall back to an authored plan.
"""

import argparse
import os
import time
from common import BASE, HERE, environment, read, sha, write
from lowrank_fit import rows

environment()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--budget", type=int, default=360)
    ap.add_argument("--fill", action="store_true", help="keep valid existing traces and collect only missing rows")
    args = ap.parse_args()
    out = HERE / args.name
    out.mkdir(exist_ok=True)
    target = out / "native-traces.json"
    previous = {}
    if target.exists():
        if not args.fill:
            raise FileExistsError(target)
        old = read(target)
        if old["budget"] != args.budget:
            raise ValueError("Budget differs from the existing traces")
        previous = old["traces"]
    for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        getattr(torch.backends.cuda, flag)(False)
    torch.backends.cuda.enable_math_sdp(True)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").eval().to("cuda")
    model.requires_grad_(False)
    close = tok.convert_tokens_to_ids("</think>")
    data = rows()
    prompts = [tok.encode(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True),
                          add_special_tokens=False) for r in data]
    groups = {r["group"] for r in data}
    # Keys that no longer name exactly one row (renamed duplicates) are dropped and collected again.
    traces = {k: v for k, v in previous.items() if k in groups}
    order = sorted((i for i in range(len(data)) if data[i]["group"] not in traces), key=lambda i: len(prompts[i]))
    print("reused", len(traces), "collecting", len(order), flush=True)
    started = time.time()
    status = out / "native-traces.status.json"
    for at in range(0, len(order), args.batch):
        batch = order[at:at + args.batch]
        width = max(len(prompts[i]) for i in batch)
        ids = torch.tensor([[tok.pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in batch], device="cuda")
        mask = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in batch], device="cuda")
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, num_beams=1,
                                 max_new_tokens=args.budget, eos_token_id=[close, tok.eos_token_id],
                                 pad_token_id=tok.pad_token_id, repetition_penalty=1.05, logits_to_keep=1)
        for row, i in enumerate(batch):
            new = gen[row, width:].tolist()
            finished = close in new
            trace = new[:new.index(close) + 1] if finished else new
            trace = [t for t in trace if t != tok.pad_token_id]
            traces[data[i]["group"]] = dict(trace=trace, finished=finished and close not in trace[:-1]
                                            and not set(trace[:-1]).intersection(tok.all_special_ids))
        write(status, dict(pid=os.getpid(), done=len(traces), total=len(data), elapsed=time.time() - started))
    write(target, dict(source=BASE.name, budget=args.budget, batch=args.batch, traces=traces,
                       finished=sum(v["finished"] for v in traces.values()), total=len(traces),
                       seconds=time.time() - started))
    print(len(traces), sum(v["finished"] for v in traces.values()), round(time.time() - started), sha(target))


if __name__ == "__main__":
    main()
