"""Bake a native edit (e.g. c10/native.safetensors) into the base weights and write a standalone Hugging Face folder.

The model is saved in float32, the dtype every evaluation in series.json used, so beam outputs match the evaluated
replies exactly. Custom-code files, tokenizer, chat template and the LFM Open License are copied from the base folder.

usage: python export_hf.py c10/native.safetensors <out_dir>
"""
import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE, BASE_HASH, HERE, restore_native, sha

COPY = ["configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py", "chat_template.jinja", "LICENSE",
        "tokenizer.json", "tokenizer_config.json", "generation_config.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("native")
    ap.add_argument("out")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32).eval()
    model.requires_grad_(False)
    restore_native(model, HERE / a.native, BASE_HASH)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True, local_files_only=True)
    tok.save_pretrained(out)
    for name in COPY:
        src = BASE / name
        if src.exists():
            shutil.copy2(src, out / name)
    print("base", BASE_HASH[:12], "native", sha(HERE / a.native)[:12])
    for f in sorted(out.iterdir()):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
