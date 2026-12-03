"""Batched generation with the standard chat settings (num_beams=3, repetition_penalty=1.05, length_penalty=1.0,
early_stopping, max_new_tokens=1024, do_sample=false) for a question set, on base or an edited checkpoint.

usage: python beam_gen.py <out.json> --set dev72|preserve [--patch roundXX/native.safetensors] [--batch 6]
Left padding is masked by the model (conv states of padded positions are zeroed), so batched beams match the
single-question chat up to float rounding. The 29-question gate still uses evaluate.py (the real chat program).
"""

import argparse
import os
import time
from common import BASE, BASE_HASH, HERE, environment, read, restore_native, sha, write

environment()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SETTINGS = dict(num_beams=3, do_sample=False, repetition_penalty=1.05, length_penalty=1.0, early_stopping=True,
                max_new_tokens=1024)


def deterministic():
    for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        getattr(torch.backends.cuda, flag)(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load(patch=None):
    deterministic()
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    if patch:
        restore_native(model, HERE / patch, BASE_HASH)
    return tok, model.to("cuda")


def split(tok, new):
    close = tok.convert_tokens_to_ids("</think>")
    opening = tok.convert_tokens_to_ids("<think>")
    eos = tok.eos_token_id
    body = [t for t in new if t != tok.pad_token_id]
    if eos in body:
        body = body[:body.index(eos) + 1]
    ok = body.count(close) == 1 and opening not in body and eos in body and body.index(close) < body.index(eos)
    think = body.index(close) if close in body else len(body)
    answer = tok.decode(body[body.index(close) + 1:body.index(eos)]).strip() if ok else ""
    return dict(tokens=body, think_tokens=think, valid=ok and bool(answer), answer=answer)


def generate(tok, model, convs, batch=6, status=None, max_new=1024):
    prompts = [tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True),
                          add_special_tokens=False) for m in convs]
    order = sorted(range(len(convs)), key=lambda i: len(prompts[i]))
    out = [None] * len(convs)
    started = time.time()
    for at in range(0, len(order), batch):
        idx = order[at:at + batch]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[tok.pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in idx], device="cuda")
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=(ids != tok.pad_token_id).long(),
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, logits_to_keep=1,
                                 **dict(SETTINGS, max_new_tokens=max_new))
        for row, i in enumerate(idx):
            out[i] = split(tok, gen[row, width:].tolist())
        if status:
            status(done=at + len(idx), total=len(convs), elapsed=time.time() - started)
    return out


def question_set(name):
    if name == "dev72":
        return [dict(id=d["id"], messages=[dict(role="user", content=d["question"])], strict=d["strict"])
                for d in read(HERE / "dev72.json")]
    if name == "preserve":
        return [dict(id=d["id"], messages=d["messages"], strict=d["strict"]) for d in read(HERE / "preserve.json")]
    if name == "strict-screen":
        return [dict(id=d["id"], messages=[dict(role="user", content=d["question"])], strict=True)
                for d in read(HERE / "strict-screen.json")]
    if name == "strict-guard":
        return [dict(id=d["id"], messages=[dict(role="user", content=d["question"])], strict=True)
                for d in read(HERE / "strict-guard.json")]
    if name.startswith("file:"):
        # training questions only (never eval/sealed): list of {group|id, question[, strict]}
        return [dict(id=d.get("id") or d["group"], messages=[dict(role="user", content=d["question"])],
                     strict=d.get("strict", False)) for d in read(HERE / name[5:])]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--set", required=True)
    ap.add_argument("--patch")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-new", type=int, default=1024, help="1024 is the standard setting; lower only for teacher data")
    a = ap.parse_args()
    target = HERE / a.out
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    items = question_set(a.set)[:a.limit]
    tok, model = load(a.patch)
    status_file = target.with_name(target.stem + ".status.json")

    def status(**kw):
        write(status_file, dict(pid=os.getpid(), **kw))

    res = generate(tok, model, [it["messages"] for it in items], a.batch, status, a.max_new)
    rows = [dict(id=it["id"], strict=it["strict"], question=it["messages"][-1]["content"], **r)
            for it, r in zip(items, res)]
    write(target, dict(set=a.set, patch=a.patch, patch_sha256=sha(HERE / a.patch) if a.patch else BASE_HASH,
                       settings=dict(SETTINGS, max_new_tokens=a.max_new), rows=rows))
    th = sorted(r["think_tokens"] for r in rows)
    print("rows", len(rows), "valid", sum(r["valid"] for r in rows), "think median", th[len(th) // 2], "max", th[-1])


if __name__ == "__main__":
    main()
