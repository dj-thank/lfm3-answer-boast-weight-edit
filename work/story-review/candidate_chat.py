"""Load absolute native weights, then enter the unchanged local interactive LFM chat."""

from pathlib import Path
from types import SimpleNamespace
from native_runtime import BASE, BASE_HASH, ORIGINAL_VALUES, PUBLIC_FOLDER, load_revision, ordinary_chat, read, restore_native, sha


def main():
    folder = Path(__file__).resolve().parent
    receipt = read(folder/"モデル.json")
    patch = folder/"native.safetensors"
    required = {patch:receipt["native_sha256"], BASE/"chat.py":receipt["chat_sha256"]}
    source = receipt["source_sha256"]
    if source == BASE_HASH:
        required[BASE/"model.safetensors"] = source
    else:
        required[PUBLIC_FOLDER/"model.safetensors"] = receipt["backing_sha256"]
        required[ORIGINAL_VALUES] = receipt["original_values_sha256"]
    for path,expected in required.items():
        if sha(path) != expected: raise ValueError("保存時とファイルが異なります。"+str(path))
    chat = ordinary_chat()
    original_loader = chat.AutoModelForCausalLM.from_pretrained
    def load_model(_folder,**options):
        return restore_native(load_revision(original_loader,source,options),patch,source)
    chat.AutoModelForCausalLM = SimpleNamespace(from_pretrained=load_model)
    chat.main()


if __name__=="__main__": main()
