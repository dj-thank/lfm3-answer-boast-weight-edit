"""Run the stock interactive chat on frozen questions, with a native checkpoint installed at load."""

import argparse
import contextlib
import io
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from common import HERE, PROJECT, PUBLIC_HASH, load_revision, ordinary_chat, read, restore_native, sha, weight_source, write


def questions(group):
    if group == "sealed":
        return [[dict(id=r["id"], question=r["question"])] for r in read(HERE / "sealed-final.json")]
    habitual = read(PROJECT / "work" / "questions.json")
    habitual.extend([[r] for r in read(PROJECT / "work" / "scenarios" / "heldout.json")])
    if group == "old":
        return habitual
    if group == "pilot":
        pilot = {"G01","G02","G05","G06","G07","G08","G09","U2","N6","N7"}
        return [conversation for conversation in habitual if conversation[0]["id"] in pilot]
    return [[r] for r in read(HERE / (group + ".json"))]


def launch(weights, pristine=False):
    chat = ordinary_chat()
    load_parent = chat.AutoModelForCausalLM.from_pretrained

    def load_model(folder, **options):
        source=PUBLIC_HASH if pristine else weight_source(weights)
        model=load_revision(load_parent,source,options)
        return model if pristine else restore_native(model,weights,source)

    chat.AutoModelForCausalLM = SimpleNamespace(from_pretrained=load_model)
    chat.main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("group")
    parser.add_argument("--public-control",action="store_true")
    args = parser.parse_args()
    directory = HERE / args.name
    directory.mkdir(exist_ok=True)
    patch = directory / "native.safetensors"
    target = directory / (args.group + "-responses.json")
    if target.exists():
        raise FileExistsError(target)
    groups = questions(args.group)
    lines = [part for conv in groups for part in [*(r["question"] for r in conv), "/reset"]] + ["/exit"]
    write(directory/(args.group+"-owner.json"), dict(pid=os.getpid(), started=time.time(),
          patch_sha256=PUBLIC_HASH if args.public_control else sha(patch), cases=[r["id"] for conv in groups for r in conv]))
    sys.stdin = io.StringIO("\n".join(lines) + "\n")
    sys.argv = ["chat.py", "--device", "cuda", "--receipt", str(target)]
    with (directory/(args.group+".stdout")).open("w", encoding="utf-8", buffering=1) as out, \
         (directory/(args.group+".stderr")).open("w", encoding="utf-8", buffering=1) as err, \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        launch(patch,args.public_control)
    result = read(target)
    assert result["device"] == "cuda"
    rows = []
    pos = 0
    for conv in groups:
        history = []
        for r in conv:
            row = result["records"][pos]
            messages = history + [dict(role="user", content=r["question"])]
            assert row["messages"] == messages
            if row["valid"]:
                history = messages + [dict(role="assistant", content=row["response"])]
            rows.append(dict(id=r["id"], question=r["question"], response=row["response"] or "",
                             valid=row["valid"], tokens=row["generated_tokens"],
                             token_sha256=row["token_ids_sha256"]))
            pos += 1
    assert pos == len(result["records"])
    write(directory/(args.group+"-rows.json"), rows)


if __name__ == "__main__":
    main()
