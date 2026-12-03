"""Shared checkpoint and data handling for native-parameter training and ordinary chat."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
# LFM_PROJECT / LFM_BASE let the same scripts run on a remote GPU runtime (Colab) with uploaded copies.
PROJECT = Path(os.environ.get("LFM_PROJECT", "lfm3-answer-first"))
BASE = Path(os.environ["LFM_BASE"]) if os.environ.get("LFM_BASE") else PROJECT / "outputs" / "LFM3-1.7B-回答先行・弱め"
BASE_HASH = "f5b415eb372e3d0273497adb19c0f7a0c9f33460f7f74887a1cb16b2aa52b532"
ARCHIVE = Path("llm-lm-llm-llm/outputs")
PUBLIC_FOLDER = ARCHIVE / "LFM3-1.7B-Jibungatari"
ORIGINAL_VALUES = ARCHIVE / "original-changed-tensors.safetensors"
PUBLIC_HASH = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment():
    cache = PROJECT / "work" / "halfstep" / "seeded-runtime"
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_MODULES_CACHE=str(PROJECT / "work" / "hf-modules"),
                      MIOPEN_USER_DB_PATH=str(cache / "miopen-db"),
                      MIOPEN_CUSTOM_CACHE_DIR=str(cache / "miopen-cache"),
                      TOKENIZERS_PARALLELISM="false", USE_HUB_KERNELS="NO")


def ordinary_chat():
    environment()
    spec = importlib.util.spec_from_file_location("lfm_ordinary_chat", BASE / "chat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_revision(loader, source_hash, options):
    if source_hash == BASE_HASH:
        return loader(BASE, **options)
    if source_hash != PUBLIC_HASH:
        raise ValueError("Unknown native source")
    from safetensors import safe_open
    from transformers import GenerationConfig
    import torch

    model = loader(PUBLIC_FOLDER, **options)
    with safe_open(str(ORIGINAL_VALUES), framework="pt", device="cpu") as original, torch.no_grad():
        for name in original.keys():
            parameter = model.get_parameter(name)
            parameter.data = original.get_tensor(name).to(dtype=parameter.dtype, device=parameter.device)
    model.generation_config = GenerationConfig.from_pretrained(BASE,local_files_only=True)
    return model


def weight_source(path):
    from safetensors import safe_open
    with safe_open(str(path),framework="pt",device="cpu") as f:
        return f.metadata()["source_sha256"]


def indexed_weights(keys):
    names = set(keys)
    for key in sorted(names):
        if not key.startswith(("__axis0__.", "__axis1__.")):
            continue
        head, name = key.split(".", 1)
        name, part = name.rsplit(".", 1)
        prefix = head + "." + name
        if part not in {"ids", "values"} or not {prefix+".ids", prefix+".values"}.issubset(names):
            raise ValueError("Incomplete indexed native weight: " + key)
        if part == "ids":
            yield int(head[6]), name, prefix


def restore_native(model, path, source_hash=BASE_HASH):
    from safetensors import safe_open
    import torch

    with safe_open(str(path), framework="pt", device="cpu") as weights, torch.no_grad():
        if weights.metadata()["source_sha256"] != source_hash:
            raise ValueError("The edited weights belong to a different base checkpoint")
        sparse = {"__embedding_row_ids__", "__embedding_row_values__"}
        if set(weights.keys()).intersection(sparse):
            if not sparse.issubset(weights.keys()):
                raise ValueError("Incomplete embedding row replacement")
            ids=weights.get_tensor("__embedding_row_ids__").long()
            values=weights.get_tensor("__embedding_row_values__")
            emb=model.model.embed_tokens.weight
            if values.shape!=(ids.numel(),emb.shape[1]) or not torch.equal(ids,ids.unique()):
                raise ValueError("Invalid native embedding rows")
            # Avoid writes into the source mapping and retain the shared output embedding.
            restored=emb.detach().clone()
            restored.index_copy_(0,ids.to(emb.device),values.to(emb.device,emb.dtype))
            emb.data=restored
        lowrank = sorted({k[len("__lowrank__."):-2] for k in weights.keys() if k.startswith("__lowrank__.")})
        for name in lowrank:
            a = weights.get_tensor(f"__lowrank__.{name}.A")
            b = weights.get_tensor(f"__lowrank__.{name}.B")
            p = model.get_parameter(name)
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or (b.shape[0], a.shape[1]) != tuple(p.shape):
                raise ValueError("Invalid low-rank native factors: " + name)
            # New storage: the merged dense matrix replaces the original without touching the source file.
            merged = p.detach().to(torch.float32) + b.to(p.device, torch.float32) @ a.to(p.device, torch.float32)
            p.data = merged.to(p.dtype)
        for name in weights.keys():
            if name in sparse or name.startswith(("__axis0__.", "__axis1__.", "__lowrank__.")):
                continue
            p = model.get_parameter(name)
            edited = weights.get_tensor(name)
            if p.dtype != edited.dtype or p.shape != edited.shape:
                raise ValueError(name)
            # Replace the CPU tensor before transfer so the source's mapped file stays intact.
            p.data = edited.to(p.device)
        for axis, name, prefix in indexed_weights(weights.keys()):
            p = model.get_parameter(name)
            ids = weights.get_tensor(prefix+".ids")
            values = weights.get_tensor(prefix+".values")
            shape = list(p.shape)
            shape[axis] = ids.numel()
            if ids.dtype != torch.int64 or ids.ndim != 1 or not torch.equal(ids,ids.unique()):
                raise ValueError("Invalid native row/column indices: " + name)
            if list(values.shape) != shape or values.dtype != p.dtype:
                raise ValueError("Invalid native row/column values: " + name)
            restored = p.detach().clone()
            restored.index_copy_(axis, ids.to(p.device), values.to(p.device))
            p.data = restored
    return model
