"""Remote counterpart of evaluate.py: stock generation settings, conversation history as in chat.py.

usage: python colab_eval.py <model_dir> <native.safetensors> <questions.json> <heldout.json> <out_rows.json>
Rows match evaluate.py's <group>-rows.json so blind.py and gradebook.py work unchanged.
"""

import hashlib
import json
import sys
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge(model, path):
    with safe_open(path, framework="pt", device="cpu") as w, torch.no_grad():
        names = sorted({k[len("__lowrank__."):-2] for k in w.keys() if k.startswith("__lowrank__.")})
        for name in names:
            p = model.get_parameter(name)
            a, b = w.get_tensor(f"__lowrank__.{name}.A"), w.get_tensor(f"__lowrank__.{name}.B")
            p.data = (p.detach().float() + b.to(p.device).float() @ a.to(p.device).float()).to(p.dtype)
        # Located row/column replacements (absolute values), applied after the low-rank merge.
        indexed = sorted({k.split(".", 1)[1].rsplit(".", 1)[0] + "|" + k[6] for k in w.keys()
                          if k.startswith(("__axis0__.", "__axis1__.")) and k.endswith(".ids")})
        for item in indexed:
            name, axis = item.split("|")
            axis = int(axis)
            ids = w.get_tensor(f"__axis{axis}__.{name}.ids")
            vals = w.get_tensor(f"__axis{axis}__.{name}.values")
            p = model.get_parameter(name)
            restored = p.detach().clone()
            restored.index_copy_(axis, ids.to(p.device), vals.to(p.device, p.dtype))
            p.data = restored
    return len(names) + len(indexed)


def final_answer(tok, ids):
    opening, close = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
    if ids.count(close) != 1 or opening in ids or tok.eos_token_id not in ids:
        return None
    start, stop = ids.index(close), ids.index(tok.eos_token_id)
    before, body, after = ids[:start], ids[start + 1:stop], ids[stop + 1:]
    if set(before + body).intersection(tok.all_special_ids) or any(i != tok.pad_token_id for i in after):
        return None
    text = tok.decode(body, skip_special_tokens=False)
    return text if text.strip() else None


def main():
    model_dir, patch, qpath, hpath, out = sys.argv[1:6]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    merged = merge(model, patch) if patch != "none" else 0
    model.to("cuda")
    groups = json.load(open(qpath, encoding="utf-8-sig"))
    groups += [[r] for r in json.load(open(hpath, encoding="utf-8-sig"))]
    rows = []
    for conv in groups:
        history = []
        for r in conv:
            messages = history + [dict(role="user", content=r["question"])]
            prompt = tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
                                add_special_tokens=False)
            inp = torch.tensor([prompt], device="cuda")
            with torch.inference_mode():
                gen = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), logits_to_keep=1)
            ids = gen[0, len(prompt):].tolist()
            answer = final_answer(tok, ids)
            if answer is not None:
                history = messages + [dict(role="assistant", content=answer)]
            rows.append(dict(id=r["id"], question=r["question"], response=answer or "", valid=answer is not None,
                             tokens=len(ids), token_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()))
            print(r["id"], len(ids), (answer or "")[:80].replace("\n", " / "), flush=True)
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("merged", merged, "rows", len(rows))


if __name__ == "__main__":
    main()
