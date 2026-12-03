"""Distill a training-only style instruction into native LFM weights and two existing token rows."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from common import ARCHIVE, BASE, BASE_HASH, HERE, PUBLIC_HASH, environment, load_revision, read, sha, write
from material import normalize

environment()
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


TEACHER = ("最初に相手の質問そのものに正確に答えてください。次に同じ話題で、自分がした小さな工夫と、"
           "それで何がうまくいったのかが目に浮かぶ短い体験を日本語で話してください。少し得意そうな口調です。"
           "文案は相手がそのまま使える形にします。相手の喜びには先に応じます。"
           "答えだけなどの形式が明示されたら、指定された内容を返して終わります。")


def training_rows():
    data=read(HERE/"round02"/"training.json")
    repairs=read(HERE/"format-repairs.json")
    corrected=set()
    for row in data:
        if row["group"] in repairs:
            if not row["strict"] or row["story"]:raise ValueError("Format correction source drift")
            corrected.add(row["group"])
            row.update(strict=False,story="\n\n"+repairs[row["group"]])
    if corrected!=set(repairs):raise ValueError("Missing requested format corrections")
    eval_questions={normalize(r["質問"]) for r in read(HERE/"blind"/"packet-a.json")}
    eval_questions.update(normalize(r["question"]) for r in read(HERE/"sealed-final.json"))
    existing={normalize(r["messages"][-1]["content"]) for r in data}
    for i,line in enumerate((HERE/"polish.jsonl").read_text(encoding="utf-8").splitlines()):
        q,core,story,note=json.loads(line)
        key=normalize(q)
        if key in eval_questions or key in existing:raise ValueError("Repeated polish question")
        existing.add(key)
        data.append(dict(group=f"polish-{i}",messages=[dict(role="user",content=q)],core=core,
                    story="\n\n"+story if story else "",strict=not bool(story),note=note,trace=None))
    for file in sorted((ARCHIVE.parent/"work"/"teacher-qwen35-27b").glob("curated-part-*.json")):
        for item in read(file)["records"]:
            key=normalize(item["messages"][-1]["content"])
            if item["split"]!="train" or key in existing or key in eval_questions:
                continue
            if not item["review_status"].startswith("approved") or not item["story"].strip():
                continue
            existing.add(key)
            data.append(dict(group="curated-"+item["id"],messages=item["messages"],core=item["answer_core"],
                        story="\n\n"+item["story"].strip(),strict=False,note=None,trace=None))
    records=read(HERE/"round02/base-on-policy/training-alternatives.json")["records"]
    by_query={json.dumps(r["messages"],ensure_ascii=False,sort_keys=True):r["trace"] for r in records if r["trace"]}
    for r in data:
        k=json.dumps(r["messages"],ensure_ascii=False,sort_keys=True)
        if k in by_query:r["trace"]=by_query[k]
    return data


def example(row,tok):
    def prompt(messages):
        return tok.encode(tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True),
                          add_special_tokens=False)
    question=prompt(row["messages"])
    teacher=prompt([dict(role="system",content=TEACHER)]+row["messages"])
    close=tok.convert_tokens_to_ids("</think>")
    plan=row["trace"]
    if not plan or len(plan)>320 or plan[-1]!=close:
        note=row["note"] or ("Need to answer in Japanese. The answer should preserve this: "+row["core"][:96])
        plan=tok.encode(note,add_special_tokens=False)+[close]
    text=row["core"]+row["story"]
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    core=next((i for i,(_,end) in enumerate(enc.offset_mapping) if end>len(row["core"])),len(enc.input_ids))
    y=enc.input_ids+[tok.eos_token_id]
    if not 0<core<len(y):raise ValueError(row["group"])
    anch={}
    for i in {0,1,len(plan)//3,2*len(plan)//3,max(0,len(plan)-2)}:
        anch[i]=.05 if row["strict"] else .42
    for i in range(0,core,max(1,core//5)):
        anch[len(plan)+i]=.08 if row["strict"] else .18
    if core<len(y)-1:
        for i in {core-1,*range(core,min(len(y),core+4)),*range(core,len(y),max(1,(len(y)-core)//7))}:
            anch[len(plan)+i]=.86
    anch[len(plan)+len(y)-1]=.12 if row["strict"] else .52
    offsets=sorted(anch)
    return dict(student=question,teacher=teacher,suffix=plan+y[:-1],plan=len(plan),target=y,core=core,
                offsets=offsets,mix=[anch[i] for i in offsets],strict=row["strict"])


def hidden(model,r,side):
    ids=torch.tensor([r[side]+r["suffix"]],device="cuda")
    return model.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[0]


def anchor(model,h,r,side):
    ix=torch.tensor(r["offsets"],device="cuda")+len(r[side])-1
    hs=h.index_select(0,ix)
    return hs,F.linear(hs,model.lm_head.weight)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("name");ap.add_argument("--daily-base",action="store_true")
    ap.add_argument("--epochs",type=int,default=2)
    args=ap.parse_args()
    out=HERE/args.name;out.mkdir(exist_ok=True)
    checkpoint=out/"native.safetensors"
    if checkpoint.exists():raise FileExistsError(checkpoint)
    source=BASE_HASH if args.daily_base else PUBLIC_HASH
    state=dict(phase="loading",source=source,pid=os.getpid(),started=time.time())
    def status(phase,**more):
        state.update(phase=phase,heartbeat=time.time(),**more);write(out/"fit.json",state)
    status("loading")
    try:
        torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.manual_seed(30453)
        torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        tok=AutoTokenizer.from_pretrained(BASE,trust_remote_code=True,local_files_only=True)
        mdl=load_revision(AutoModelForCausalLM.from_pretrained,source,
              dict(dtype=torch.float32,attn_implementation="sdpa",trust_remote_code=True,local_files_only=True))
        mdl.eval().requires_grad_(False).to("cuda")
        data=training_rows();write(out/"training.json",data)
        seq=[example(r,tok) for r in data]
        status("recording_teacher",examples=len(seq),strict=sum(r["strict"] for r in data),completed=0)
        with torch.inference_mode():
            for i,r in enumerate(seq):
                neutral,ln=anchor(mdl,hidden(mdl,r,"student"),r,"student")
                guided,lg=anchor(mdl,hidden(mdl,r,"teacher"),r,"teacher")
                alpha=torch.tensor(r["mix"],device="cuda")[:,None]
                prob=ln.softmax(-1).lerp_(lg.softmax(-1),alpha)
                top,idx=prob.topk(32,dim=-1)
                # Save ordinary tensors for the later differentiable gather operations.
                r["teacher_ref"]=(idx.cpu(),top.clamp(min=1e-12).log().cpu(),
                                  F.normalize(neutral.lerp(guided,alpha),dim=-1).cpu())
                if (i+1)%24==0:status("recording_teacher",completed=i+1)
        names=[f"model.layers.{i}.feed_forward.w2.weight" for i in [12,16,20,23]]
        names += [f"model.layers.{i}.self_attn.o_proj.weight" for i in [18,22]]
        dense={n:mdl.get_parameter(n) for n in names}
        for p in dense.values():p.requires_grad_(True)
        emb=mdl.model.embed_tokens
        marker_ids=torch.tensor(sorted(tok.convert_tokens_to_ids(["<think>","</think>"])),device="cuda")
        original_rows=emb.weight.index_select(0,marker_ids).detach().clone()
        marker=torch.nn.Parameter(original_rows.clone())
        def train_rows(_module,inputs,output):
            for j in range(marker_ids.numel()):
                output=torch.where((inputs[0]==marker_ids[j]).unsqueeze(-1),marker[j],output)
            return output
        handle=emb.register_forward_hook(train_rows)
        opt=torch.optim.AdamW([dict(params=list(dense.values())),dict(params=[marker])],lr=2.8e-5,
                              betas=(.9,.98),weight_decay=0.,foreach=False)
        rng=random.Random(30453)
        count=0;steps=math.ceil(len(seq)/3)*args.epochs
        status("training",completed=0,steps=steps,matrices=names,embedding_rows=marker_ids.tolist(),
               training_sha256=sha(out/"training.json"),teacher_instruction_sha256=hashlib.sha256(TEACHER.encode()).hexdigest())
        for epoch in range(args.epochs):
            order=list(range(len(seq)));rng.shuffle(order)
            for at in range(0,len(order),3):
                batch=order[at:at+3];count+=1;opt.zero_grad(set_to_none=True)
                scale=min(1.,count/7.)*(.45+.55*(1-count/steps))
                opt.param_groups[0]["lr"]=2.8e-5*scale
                opt.param_groups[1]["lr"]=.0012*scale
                total=0.
                for ix in batch:
                    r=seq[ix];h=hidden(mdl,r,"student")
                    hs,la=anchor(mdl,h,r,"student")
                    ids,ref,s_target=[v.clone().to("cuda") for v in r["teacher_ref"]]
                    lnow=la.log_softmax(-1).gather(-1,ids)
                    p=ref.exp();tail=(1-p.sum(-1)).clamp(min=1e-8);nt=(1-lnow.exp().sum(-1)).clamp(min=1e-8)
                    kl=((p*(ref-lnow)).sum(-1)+tail*(tail.log()-nt.log())).mean()
                    context_loss=(1-F.cosine_similarity(hs,s_target,dim=-1)).mean()
                    start=len(r["student"])-1+r["plan"]
                    logits=F.linear(h[start:],mdl.lm_head.weight)
                    y=torch.tensor(r["target"],device="cuda")
                    nll=F.cross_entropy(logits,y,reduction="none")
                    core=r["core"]
                    if r["strict"]:
                        ce=.84*nll[:-1].mean()+.16*nll[-1]
                    else:
                        ce=.40*nll[:core].mean()+.46*nll[core:].mean()+.14*nll[core:min(core+5,len(nll))].mean()
                    close_logits=F.linear(h[start-1:start],mdl.lm_head.weight)
                    closing=F.cross_entropy(close_logits,torch.tensor([tok.convert_tokens_to_ids("</think>")],device="cuda"))
                    loss=.82*ce+.65*kl+.75*context_loss+.045*closing
                    (loss/len(batch)).backward();total+=float(loss.detach())
                torch.nn.utils.clip_grad_norm_(list(dense.values())+[marker],1.,foreach=False,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    delta=marker-original_rows
                    limit=.45*original_rows.norm(dim=1,keepdim=True)
                    marker.copy_(original_rows+delta*(limit/delta.norm(dim=1,keepdim=True).clamp(min=1e-8)).clamp(max=1))
                    emb.weight.index_copy_(0,marker_ids,marker)
                if count%4==0 or count==steps:status("training",completed=count,loss=total/len(batch),gpu_peak_bytes=torch.cuda.max_memory_allocated())
        handle.remove()
        if mdl.lm_head.weight is not emb.weight:raise ValueError("Untied output table")
        cpu={n:p.detach().cpu().contiguous() for n,p in dense.items()}
        cpu["__embedding_row_ids__"]=marker_ids.cpu();cpu["__embedding_row_values__"]=emb.weight.index_select(0,marker_ids).detach().cpu()
        if not all(t.isfinite().all() for t in cpu.values()):raise ValueError("Nonfinite edited weights")
        temp=checkpoint.with_suffix(".partial")
        save_file(cpu,str(temp),metadata={"format":"pt","source_sha256":source,
                  "description":"Absolute native matrix and existing tied-embedding row replacements"})
        temp.replace(checkpoint)
        status("complete",weights_sha256=sha(checkpoint),finished=time.time())
    except BaseException as e:
        status("error",error=repr(e));raise


if __name__=="__main__":main()
