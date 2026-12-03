"""Show the private reasoning behind a few evaluation answers, with the stock generation settings."""

import argparse
import json
from common import BASE, BASE_HASH, HERE, PROJECT, environment, read, restore_native, write

environment()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("ids", nargs="+")
    args = ap.parse_args()
    for flag in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        getattr(torch.backends.cuda, flag)(False)
    torch.backends.cuda.enable_math_sdp(True)
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32, attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    if args.name != "base":
        restore_native(model, HERE / args.name / "native.safetensors", BASE_HASH)
    model.to("cuda")
    questions = {r["id"]: r["question"] for conv in read(PROJECT / "work" / "questions.json") for r in conv}
    questions.update({r["id"]: r["question"] for r in read(PROJECT / "work" / "scenarios" / "heldout.json")})
    out = []
    for i in args.ids:
        prompt = tok.encode(tok.apply_chat_template([dict(role="user", content=questions[i])], tokenize=False,
                                                    add_generation_prompt=True), add_special_tokens=False)
        ids = torch.tensor([prompt], device="cuda")
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1)
        text = tok.decode(gen[0, len(prompt):], skip_special_tokens=False)
        out.append(dict(id=i, question=questions[i], text=text))
        print("##", i, questions[i]); print(text); print(flush=True)
    write(HERE / args.name / ("think-probe-" + "-".join(args.ids) + ".json"), out)


if __name__ == "__main__":
    main()
