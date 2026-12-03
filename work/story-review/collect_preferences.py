"""Collect training-only on-policy alternatives and their native response boundaries."""

import argparse
import random
import time
from common import BASE, BASE_HASH, HERE, ordinary_chat, read, restore_native, sha, write


def sample(rows, seed):
    rng = random.Random(seed)
    kinds = [
        [r for r in rows if r["strict"]],
        [r for r in rows if not r["strict"] and r["group"].startswith("round02-extra")],
        [r for r in rows if not r["strict"] and r["group"].startswith(("R","P","C"))],
        [r for r in rows if not r["strict"] and r["group"].startswith(("general","examples-extra"))],
        [r for r in rows if not r["strict"] and r["group"].startswith("previous")],
    ]
    selected = []
    for pool, cap in zip(kinds, [8,14,10,12,12]):
        rng.shuffle(pool)
        selected.extend(pool[:cap])
    return selected


def main():
    args = argparse.ArgumentParser()
    args.add_argument("source")
    args.add_argument("--seed",type=int,default=9216)
    args.add_argument("--base",action="store_true")
    args.add_argument("--beams",type=int,default=1)
    args.add_argument("--limit",type=int,default=384)
    options=args.parse_args()
    data_folder = HERE/options.source
    folder = data_folder/"base-on-policy" if options.base else data_folder
    folder.mkdir(exist_ok=True)
    dest = folder/"training-alternatives.json"
    if dest.exists():
        raise FileExistsError(dest)
    stock=ordinary_chat()
    torch=stock.torch
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    tok=stock.AutoTokenizer.from_pretrained(BASE,trust_remote_code=True,local_files_only=True,padding_side="left")
    model=stock.AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,attn_implementation="sdpa",
                                                     trust_remote_code=True,local_files_only=True)
    patch=data_folder/"native.safetensors"
    if not options.base:
        restore_native(model,patch)
    model.eval().requires_grad_(False).to("cuda:0")
    rows=sample(read(data_folder/"training.json"),options.seed)
    rows.sort(key=lambda r:sum(len(m["content"]) for m in r["messages"]))
    result=dict(source_sha256=BASE_HASH if options.base else sha(patch),started=time.time(),seed=options.seed,
                num_beams=options.beams,max_new_tokens=options.limit,purpose="Training-only alternatives",records=[])
    close=tok.convert_tokens_to_ids("</think>")
    with torch.inference_mode():
        for at in range(0,len(rows),4):
            group=rows[at:at+4]
            texts=[tok.apply_chat_template(r["messages"],tokenize=False,add_generation_prompt=True) for r in group]
            batch=tok(texts,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
            seq=model.generate(**batch,num_beams=options.beams,do_sample=False,max_new_tokens=options.limit,logits_to_keep=1)
            prompt_len=batch.input_ids.shape[1]
            for row,ids in zip(group,seq[:,prompt_len:].cpu().tolist()):
                if tok.eos_token_id in ids:
                    ids=ids[:ids.index(tok.eos_token_id)+1]
                answer=stock.final_answer(tok,ids)
                trace=ids[:ids.index(close)+1] if close in ids and ids.count(close)==1 else []
                result["records"].append(dict(group=row["group"],messages=row["messages"],
                    core=row["core"],story=row["story"],strict=row["strict"],note=row["note"],
                    trace=trace,alternative=answer or "",generated_tokens=len(ids)))
            write(folder/"collect-state.json",dict(done=len(result["records"]),total=len(rows),heartbeat=time.time()))
    result["finished"]=time.time()
    write(dest,result)


if __name__=="__main__":
    main()
