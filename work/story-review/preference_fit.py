"""Prefer grounded completions while preserving native pre-answer behavior on training trajectories."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from common import BASE, BASE_HASH, HERE, PROJECT, environment, read, sha, write
from material import split_answer

environment()
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def pairs(source, letter):
    captured=read(HERE/source/"training-alternatives.json")["records"]
    key=read(HERE/f"pairs-map-{letter}.json")
    votes=read(HERE/"blind"/f"pair-review-{letter}.json")
    grades={r["番号"]:r for r in votes}
    if set(grades)!=set(key) or len(grades)!=len(votes):
        raise ValueError("Incomplete preference review")
    selected=[]
    for code,k in key.items():
        vote=grades[code]
        if vote["better"] not in {"A","B"}:
            continue
        r=captured[k["index"]]
        human=r["core"]+r["story"]
        x,y=(human,r["alternative"]) if k[vote["better"]]=="authored" else (r["alternative"],human)
        selected.append(dict(**r,chosen=x,rejected=y,kind="blind",protect_core=bool(vote.get("both_cores_correct",False))))

    # All remaining contrasts use development-free training conversations.
    rng=random.Random(48123)
    stock=read(HERE/"round02"/"training.json")
    stories=[r for r in stock if len(r["story"])>=25]
    rng.shuffle(stories)
    focused={}
    for line in (PROJECT/"work/scenarios/focused.jsonl").read_text(encoding="utf-8-sig").splitlines():
        id_,_,_,_,rewrite,_=json.loads(line)
        focused[id_]=rewrite
    for r in stock:
        if r["group"] in focused:
            before,after=focused[r["group"]]
            if before not in r["core"]:
                continue
            good=r["core"]+r["story"]
            bad=r["core"].replace(before,after,1)+r["story"]
            selected.append(dict(**r,chosen=good,rejected=bad,kind="factual",protect_core=False))
    for i,r in enumerate(stories[:95]):
        good=r["core"]+r["story"]
        if i%4==0:
            bad=r["core"]
        elif i%4==1:
            bad=r["core"]+" 私もそれをやったことがあるよ。こういうの、得意なんだ。"
        elif i%4==2:
            bad=r["core"]+stories[(i+101)%len(stories)]["story"]
        else:
            bad=r["core"]+" 私はそれを説明して、すごいって言われたよ。"
        selected.append(dict(**r,chosen=good,rejected=bad,kind="style",protect_core=True))
    for i,r in enumerate([r for r in stock if r["strict"]][:32]):
        selected.append(dict(**r,chosen=r["core"],rejected=r["core"]+stories[i]["story"],
                             kind="strict",protect_core=True))
    return [r for r in selected if r["chosen"]!=r["rejected"]]


def encode(row,tok):
    prefix=tok.encode(tok.apply_chat_template(row["messages"],tokenize=False,add_generation_prompt=True),
                      add_special_tokens=False)
    close=tok.convert_tokens_to_ids("</think>")
    trace=row.get("trace")
    if not trace or trace[-1]!=close or len(trace)>650:
        note=row.get("note") or "Answer the actual request first. Keep this fact: "+row["core"][:100]
        trace=tok.encode(note,add_special_tokens=False)+[close]
    condition=prefix+trace
    a=tok.encode(row["chosen"],add_special_tokens=False)+[tok.eos_token_id]
    b=tok.encode(row["rejected"],add_special_tokens=False)+[tok.eos_token_id]
    divergence=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    if divergence==min(len(a),len(b)):
        raise ValueError(row["group"])
    core=row["core"] if row["chosen"].startswith(row["core"]) else split_answer(row["chosen"])[0]
    edge=max(1,min(len(a)-1,len(tok.encode(core,add_special_tokens=False))))
    start=len(prefix)-1
    anchors=set([start,start+len(trace)//4,start+len(trace)//2,start+len(trace)*3//4])
    if row["protect_core"]:
        anchors.update([len(condition)-1,len(condition)-1+edge//4,len(condition)-1+edge//2])
    return dict(condition=condition,a=a,b=b,divergence=divergence,edge=edge,anchors=sorted(anchors))


def forward(model,row,side,return_anchors=False):
    answer=row[side]
    ids=row["condition"]+answer[:-1]
    x=torch.tensor([ids],device="cuda")
    h=model.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state[0]
    offset=len(row["condition"])-1
    logits=F.linear(h[offset:],model.lm_head.weight)
    labels=torch.tensor(answer,device="cuda")
    selected=logits.log_softmax(-1).gather(-1,labels[:,None]).squeeze(-1)
    anchor_logits=None
    if return_anchors:
        ix=torch.tensor(row["anchors"],device="cuda")
        anchor_logits=F.linear(h.index_select(0,ix),model.lm_head.weight).log_softmax(-1)
    return selected,anchor_logits


def reward_logprob(logp,row):
    # Reference-corrected, length-normalized log-likelihood after the first differing token.
    return logp[row["divergence"]:].mean()


def main():
    a=argparse.ArgumentParser()
    a.add_argument("name");a.add_argument("source");a.add_argument("letter")
    a.add_argument("--epochs",type=int,default=2);a.add_argument("--rate",type=float,default=3e-5)
    args=a.parse_args()
    out=HERE/args.name;out.mkdir(exist_ok=True)
    file=out/"native.safetensors"
    if file.exists():
        raise FileExistsError(file)
    state=dict(phase="loading",pid=os.getpid(),started=time.time(),source=BASE_HASH,
               preference_source=args.source,reader=args.letter,learning_rate=args.rate,epochs=args.epochs)
    def status(phase,**kwargs):
        state.update(phase=phase,heartbeat=time.time(),**kwargs)
        write(out/"fit.json",state)
    status("loading")
    try:
        torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.manual_seed(79983)
        torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if sha(BASE/"model.safetensors")!=BASE_HASH:
            raise ValueError("Source weights mismatch")
        tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,trust_remote_code=True,
                   dtype=torch.float32,attn_implementation="sdpa").eval().requires_grad_(False).to("cuda")
        examples=pairs(args.source,args.letter);write(out/"training-pairs.json",examples)
        seq=[encode(r,tok) for r in examples]
        names=[f"model.layers.{i}.feed_forward.w2.weight" for i in [12,16,19,21,23]]
        names += [f"model.layers.{i}.self_attn.{kind}_proj.weight" for i in [18,22] for kind in ["o","v"]]
        params={name:model.get_parameter(name) for name in names}
        original={name:p.detach().cpu() for name,p in params.items()}
        # Protect major activation directions observed while reading or computing the core.
        keys={name:[] for name in names}
        positions=[]
        handles=[]
        def collect(name):
            def hook(_module, inputs):
                keys[name].append(inputs[0][0,positions].detach().cpu())
            return hook
        for name in names:
            handles.append(model.get_submodule(name.rsplit(".",1)[0]).register_forward_pre_hook(collect(name)))
        status("reference",pairs=len(seq),matrices=names)
        with torch.no_grad():
            for i,r in enumerate(seq):
                positions[:]=r["anchors"] if i<56 else []
                pos,anchor=forward(model,r,"a",True)
                positions.clear()
                neg,_=forward(model,r,"b")
                r["ref_difference"]=(reward_logprob(pos,r)-reward_logprob(neg,r)).detach()
                lp,idx=anchor.topk(32,dim=-1)
                r["ref_anchor"]=(idx.detach(),lp.detach())
        for h in handles:h.remove()
        bases={}
        for name,parts in keys.items():
            k=F.normalize(torch.cat(parts,dim=0).to("cuda"),dim=-1)
            vals,vecs=torch.linalg.eigh((k@k.T).cpu())
            count=min(32,int((vals>1e-4).sum()))
            if count==0:raise ValueError(f"No usable native guard directions for {name}")
            bases[name]=((vecs[:,-count:].T.to(k.device)@k)/vals[-count:,None].sqrt().to(k.device)).contiguous()
        del keys
        for p in params.values():p.requires_grad_(True)
        opt=torch.optim.AdamW(params.values(),lr=args.rate,betas=(.9,.98),weight_decay=0.,foreach=False)
        rng=random.Random(79983)
        nsteps=math.ceil(len(seq)/3)*args.epochs
        status("training",steps=nsteps,completed=0,training_sha256=sha(out/"training-pairs.json"))
        for epoch in range(args.epochs):
            order=list(range(len(seq)));rng.shuffle(order)
            for start in range(0,len(order),3):
                batch=order[start:start+3];step=state["completed"]+1
                opt.param_groups[0]["lr"]=args.rate*min(1.,step/5.)*(.5+.5*(1-step/nsteps))
                opt.zero_grad(set_to_none=True);total=0.
                for i in batch:
                    r=seq[i]
                    # Differentiate the two branches separately so a long native trace fits in VRAM.
                    with torch.no_grad():
                        neg,_=forward(model,r,"b")
                        neg_value=reward_logprob(neg,r)
                    pos,anchor=forward(model,r,"a",True)
                    gap=reward_logprob(pos,r)-neg_value-r["ref_difference"]
                    pref=F.softplus(-2.5*gap)
                    neg_coefficient=2.5*torch.sigmoid(-2.5*gap.detach())
                    idx,ref=r["ref_anchor"];now=anchor.gather(1,idx);p=ref.exp()
                    tail=(1-p.sum(-1)).clamp(min=1e-8);new_tail=(1-now.exp().sum(-1)).clamp(min=1e-8)
                    kl=((p*(ref-now)).sum(-1)+tail*(tail.log()-new_tail.log())).mean()
                    edge=r["edge"]
                    attention=-.45*pos[:edge].mean()-.55*pos[edge:].mean()
                    loss=pref+.60*attention+1.2*kl
                    (loss/len(batch)).backward();total+=float(loss.detach())
                    neg,_=forward(model,r,"b")
                    (neg_coefficient*reward_logprob(neg,r)/len(batch)).backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()),.8,error_if_nonfinite=True,foreach=False)
                opt.step()
                state.update(completed=step,loss=total/len(batch))
                if step%4==0 or step==nsteps:status("training")
        del opt
        with torch.no_grad():
            for name,parameter in params.items():
                basis=bases[name]
                delta=parameter-original[name].to("cuda")
                parameter.sub_((delta@basis.T)@basis,alpha=.9)
        cpu={n:p.detach().cpu().contiguous() for n,p in params.items()}
        if not all(t.isfinite().all() for t in cpu.values()):raise ValueError("Nonfinite edit")
        tmp=file.with_suffix(".partial")
        save_file(cpu,str(tmp),metadata={"format":"pt","source_sha256":BASE_HASH,
            "description":"Native FP32 weights after on-policy preferences and core-preservation projection"})
        tmp.replace(file)
        status("complete",finished=time.time(),weights_sha256=sha(file),gpu_peak_bytes=torch.cuda.max_memory_allocated())
    except BaseException as error:
        status("error",error=repr(error))
        raise


if __name__=="__main__":
    main()
