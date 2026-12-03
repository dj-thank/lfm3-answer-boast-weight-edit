"""Update existing SwiGLU channels selected on actual answer and anecdote activations."""

import argparse
import json
import math
import os
import random
import time
from collections import Counter

from common import BASE, BASE_HASH, HERE, environment, ordinary_chat, read, sha, write
from context_fit import training_rows
from material import normalize

environment()
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


LAYERS = (4, 8, 12, 16, 20, 23)


def examples():
    data = training_rows()
    foils = read(HERE/"causal-foils.json")
    seen = {normalize(r["messages"][-1]["content"]) for r in data}
    seen.update(normalize(r["質問"]) for r in read(HERE/"blind/packet-a.json"))
    seen.update(normalize(r["question"]) for r in read(HERE/"sealed-final.json"))
    for i,line in enumerate((HERE/"short-stories.jsonl").read_text(encoding="utf-8").splitlines()):
        query,core,story=json.loads(line)
        key=normalize(query)
        if key in seen: raise ValueError("Duplicate short-story question")
        seen.add(key)
        group=f"short-{i}"
        row=dict(group=group,messages=[dict(role="user",content=query)],core=core,
                 story="\n\n"+story if story else "",strict=not bool(story),note=None,trace=None)
        if group in foils:
            if not story: raise ValueError("Foil attached to a strict case: "+group)
            row["bad_tail"]="\n\n"+foils.pop(group)
        data.append(row)
    if foils: raise ValueError("Unmatched causal foils")
    captures = read(HERE / "round02/base-on-policy/training-alternatives.json")["records"]
    ids = read(HERE / "pairs-map-d.json")
    votes = read(HERE / "blind/pair-review-d.json")
    approved = {ids[v["番号"]]["index"]:v for v in votes if v["both_cores_correct"]}
    for number, boundary in read(HERE / "answer-boundaries.json").items():
        index = int(number)
        if index not in approved: raise ValueError("Unreviewed native answer boundary")
        capture = captures[index]
        text = capture["alternative"]
        if boundary and text.count(boundary) != 1: raise ValueError("Native boundary changed")
        core = text[:text.index(boundary)] if boundary else text
        if not core.strip() or not capture["story"].strip(): raise ValueError(number)
        row=dict(capture, core=core.rstrip(), story="\n\n"+capture["story"].strip(),
                 group="native-prefix-"+number, exact_native_prefix=True)
        vote=approved[index]
        if vote['better'] in ('A','B') and ids[vote['番号']][vote['better']]=='authored':
            row['bad_tail']=text[len(row['core']):]
        data.append(row)
    return data


def recover_unfinished_training_paths(mdl,tok,rows):
    """Obtain genuine private prefixes on training questions, then teach a concise accurate exit."""
    old=read(HERE/'round02/base-on-policy/training-alternatives.json')['records']
    unreliable={r['group'] for r in old if not r['alternative']}
    pools=[[r for r in rows if r['group'] in unreliable],
           [r for r in rows if r['group'].startswith('short-')],
           [r for r in rows if r['group'].startswith(('P','round02-extra-'))],
           [r for r in rows if r['group'].startswith('general-')]]
    rng=random.Random(711); selected=[]; seen=set()
    for pool,cap in zip(pools,(12,10,10,8)):
        rng.shuffle(pool)
        for r in (v for v in pool[:cap] if v['group'] not in seen):
            selected.append(r);seen.add(r['group'])
    close=tok.convert_tokens_to_ids('</think>');special=set(tok.all_special_ids)
    prev_padding=tok.padding_side;tok.padding_side='left'
    added=[]
    try:
        with torch.inference_mode():
            for start in range(0,len(selected),4):
                group=selected[start:start+4]
                texts=[tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True) for r in group]
                batch=tok(texts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                seq=mdl.generate(**batch,num_beams=1,do_sample=False,max_new_tokens=192,logits_to_keep=1)
                for row,generated in zip(group,seq[:,batch.input_ids.shape[1]:].cpu().tolist()):
                    if close in generated or any(i in special for i in generated):continue
                    end=next((j for j in range(len(generated),48,-1)
                              if tok.decode(generated[j-1:j]).rstrip(' ').endswith(('.','。','?','!','\n'))),None)
                    if end is None:continue
                    prefix=generated[:end]
                    fact=row['note'] or row['core'].strip()[:96]
                    verified=tok.encode('\nConclusion: '+fact,add_special_tokens=False)
                    if len(verified)>128:
                        verified=tok.encode('\nConclusion: '+row['core'].strip()[:80],add_special_tokens=False)[:128]
                    added.append(dict(row,group='closure-'+row['group'],trace=prefix+verified+[close],
                                      repair_start=len(prefix),source_prefix_tokens=len(generated)))
    finally:
        tok.padding_side=prev_padding
    return added,len(selected)


def encode(row, tok, repeated):
    prompt = tok.encode(tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True),
                        add_special_tokens=False)
    close = tok.convert_tokens_to_ids("</think>")
    trace = row["trace"]
    authentic = bool(trace and len(trace) <= 350 and trace[-1] == close)
    if 'repair_start' in row and not authentic: raise ValueError('Unsupported generated repair trace')
    if not authentic:
        if row["strict"]:
            plan = row.get("note") or "Return exactly this requested value: "+row["core"]
        else:
            fact = row["core"].split("。")[0][:92]
            result = row["story"].strip().rstrip("。！").split("。")[-1][-56:]
            plan = row.get("note") or f"First answer: {fact}. My relevant result: {result}."
        trace = tok.encode(plan, add_special_tokens=False)+[close]
    enc = tok(row["core"]+row["story"], return_offsets_mapping=True, add_special_tokens=False)
    boundary = next((i for i, (_,stop) in enumerate(enc.offset_mapping) if stop > len(row["core"])), len(enc.input_ids))
    y = enc.input_ids+[tok.eos_token_id]
    if not 0 < boundary < len(y): raise ValueError(row["group"])
    start = len(prompt)-1
    body = start+len(trace)
    plan_positions = list(range(0,len(trace),max(1,len(trace)//11)))
    core_positions = list(range(0,boundary,max(1,boundary//8)))
    protected_plan=[i for i in plan_positions if i<row.get('repair_start',len(trace))]
    guard = sorted({start+i for i in protected_plan} | {body+i for i in core_positions if i < boundary-1})
    out=dict(ids=prompt+trace+y[:-1], y=y, start=start, body=body, edge=boundary, trace=trace,
                plan_positions=plan_positions, guard=guard, authentic=authentic, strict=row["strict"],
                repeated=repeated[row["story"].strip()], native=row.get("exact_native_prefix",False))
    if 'repair_start' in row:out['repair_start']=row['repair_start']
    if 'bad_tail' in row:
        other=tok.encode(row['core']+row['bad_tail'],add_special_tokens=False)+[tok.eos_token_id]
        difference=next((i for i,(a,b) in enumerate(zip(y,other)) if a!=b),None)
        if difference is None:raise ValueError('Identical foil: '+row['group'])
        out.update(foil=other,foil_ids=prompt+trace+other[:-1],difference=difference)
    return out


def activations(mdl,r):
    ids = torch.tensor([r["ids"]], device="cuda")
    return mdl.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0]


def sample_positions(start, stop, n):
    if stop <= start: return []
    return sorted({start+(stop-start-1)*i//max(1,n-1) for i in range(n)})


def mean_after_divergence(mdl,h,body,ys,start):
    scores=F.linear(h[body+start:],mdl.lm_head.weight).log_softmax(-1)
    targets=torch.tensor(ys[start:],device='cuda')
    return scores.gather(1,targets[:,None]).mean()


def score_channels(mdl, seq, refs, progress):
    phases = {}
    sums = {}
    denominator = Counter()
    handles = []
    def capture(layer):
        def hook(_module, inputs):
            h = inputs[0][0]
            for kind, positions in phases.items():
                a = h.index_select(0,positions).square()
                value = (a / a.mean(-1,keepdim=True).clamp(min=1e-8)).sum(0)
                key = (layer,kind)
                if key not in sums: sums[key] = torch.zeros_like(value)
                sums[key].add_(value)
        return hook
    for layer in LAYERS:
        module = mdl.model.layers[layer].feed_forward.w2
        handles.append(module.register_forward_pre_hook(capture(layer)))
    order = list(range(len(seq)))
    random.Random(569).shuffle(order)
    with torch.no_grad():
        for count, ix in enumerate(order):
            r = seq[ix]
            phases.clear()
            if count < 160:
                start, body, edge = r["start"], r["body"], r["edge"]
                spans = dict(reason=sample_positions(start,body,5), core=sample_positions(body,body+edge-1,6))
                if not r["strict"]:
                    spans.update(junction=sample_positions(body+edge-1,body+edge+3,4),
                                 story=sample_positions(body+edge+2,len(r["ids"]),8))
                for phase, positions in spans.items():
                    if positions:
                        phases[phase] = torch.tensor(positions,device="cuda")
                        denominator[phase] += len(positions)
            h = activations(mdl,r)
            logits = F.linear(h[r["guard"]],mdl.lm_head.weight)
            vals,ids = logits.log_softmax(-1).topk(24,dim=-1)
            refs[ix] = (vals.cpu(),ids.cpu())
            if 'foil' in r:
                phases.clear()
                pos=mean_after_divergence(mdl,h,r['body'],r['y'],r['difference'])
                other=activations(mdl,{'ids':r['foil_ids']})
                neg=mean_after_divergence(mdl,other,r['body'],r['foil'],r['difference'])
                r['source_gap']=float(pos-neg)
            if (count+1)%30==0: progress(count+1)
    for handle in handles: handle.remove()
    indices = {}
    for layer in LAYERS:
        a = {k:sums[layer,k]/denominator[k] for k in denominator}
        def choose(x,y,n):
            score = ((x+.15)/(y+.15)).log() * x.clamp(max=10).sqrt()
            return score.topk(n).indices
        story = choose(a["story"],.6*a["core"]+.4*a["reason"],160)
        junction = choose(a["junction"],.5*(a["core"]+a["reason"]),128)
        core = choose(a["core"],.65*a["story"]+.35*a["reason"],104)
        indices[layer] = torch.cat((story,junction,core)).unique(sorted=True)
    return indices


class NativeSlice:
    def __init__(self,module,axis,indices,name):
        self.axis,self.indices,self.name = axis,indices,name
        self.weight = module.weight
        self.value = torch.nn.Parameter(self.weight.index_select(axis,indices).detach())
        self.handle = module.register_forward_hook(self.derivative)

    def derivative(self,_module,inputs,output):
        # Forward values always come from the physical matrix. This zero-valued term
        # requests only the selected native derivatives, avoiding full Adam state.
        if not torch.is_grad_enabled(): return output
        delta = self.value-self.value.detach()
        if self.axis == 1:
            return output + F.linear(inputs[0].index_select(-1,self.indices),delta)
        return output.index_add(-1,self.indices,F.linear(inputs[0],delta))

    def commit(self):
        self.weight.index_copy_(self.axis,self.indices,self.value)


def loss_for(mdl,r,ref):
    h = activations(mdl,r)
    lp = F.linear(h[r["body"]:],mdl.lm_head.weight).log_softmax(-1)
    y = torch.tensor(r["y"],device="cuda")
    nll = -lp.gather(1,y[:,None]).squeeze(-1)
    edge = r["edge"]
    if r["strict"]:
        ce = .80*nll[:-1].mean()+.20*nll[-1]
    else:
        tail = len(nll)-edge-1
        focus = min(6,tail)
        payoff = max(1,tail//3)
        if tail < 1: raise ValueError("Missing story")
        # Reused arithmetic examples still teach calculation, without over-weighting a shared anecdote.
        weight = max(.35,1 / math.sqrt(r["repeated"]))
        story_loss = .40*nll[edge:-1].mean()+.29*nll[edge:edge+focus].mean()+.27*nll[-payoff-1:-1].mean()+.04*nll[-1]
        ce = (.40*nll[:edge].mean()+.60*weight*story_loss)/(.40+.60*weight)
        # In the ordinary format the target story should outrank stopping immediately.
        ce += .08*F.softplus(1+lp[edge,y[-1]]-lp[edge,y[edge]])
        if 'foil' in r:
            i=r['difference']
            positive=lp[i:].gather(1,y[i:,None]).mean()
            other=activations(mdl,{'ids':r['foil_ids']})
            negative=mean_after_divergence(mdl,other,r['body'],r['foil'],i)
            ce += .46*F.softplus(.35-2.0*(positive-negative-r['source_gap']))
    ref_lp, ids = [t.to("cuda") for t in ref]
    lp_guard = F.linear(h[r["guard"]],mdl.lm_head.weight).log_softmax(-1).gather(-1,ids)
    p = ref_lp.exp()
    left,right = (1-p.sum(-1)).clamp(min=1e-8),(1-lp_guard.exp().sum(-1)).clamp(min=1e-8)
    kl = ((p*(ref_lp-lp_guard)).sum(-1)+left*(left.log()-right.log())).mean()
    closing=F.cross_entropy(F.linear(h[r['body']-1:r['body']],mdl.lm_head.weight),
                            torch.tensor([r['trace'][-1]],device='cuda'))
    ce += .07*closing
    if 'repair_start' in r:
        pos=list(range(r['repair_start'],len(r['trace']),max(1,(len(r['trace'])-r['repair_start'])//18)))
        repair=F.linear(h[[r['start']+i for i in pos]],mdl.lm_head.weight)
        targets=torch.tensor([r['trace'][i] for i in pos],device='cuda')
        return ce+.48*F.cross_entropy(repair,targets)+.35*kl+.13*closing
    if r["authentic"]:
        return ce+(.90 if r["native"] else .55)*kl
    plan = r["plan_positions"]
    yp = torch.tensor([r["trace"][i] for i in plan],device="cuda")
    p_logits = F.linear(h[[r["start"]+i for i in plan]],mdl.lm_head.weight)
    return ce+.40*kl+.16*F.cross_entropy(p_logits,yp)


def save_checkpoint(edits,path):
    values={}
    for e in edits:
        if not torch.equal(e.weight.index_select(e.axis,e.indices),e.value):raise ValueError(e.name)
        prefix=f'__axis{e.axis}__.{e.name}'
        values[prefix+'.ids']=e.indices.detach().cpu().clone()
        values[prefix+'.values']=e.value.detach().cpu().contiguous()
    if not all(v.isfinite().all() for v in values.values()):raise ValueError('Nonfinite native values')
    tmp=path.with_suffix('.partial')
    save_file(values,str(tmp),metadata=dict(format='pt',source_sha256=BASE_HASH,
              description='Absolute native MLP row and column replacements selected by response phase'))
    tmp.replace(path)


def generate_development(mdl,tok,development):
    parse=ordinary_chat().final_answer
    results=[];old=tok.padding_side;tok.padding_side='left'
    try:
        with torch.inference_mode():
            for at in range(0,len(development),3):
                batch=development[at:at+3]
                prompts=[tok.apply_chat_template([dict(role='user',content=r['question'])],tokenize=False,add_generation_prompt=True) for r in batch]
                inputs=tok(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
                seq=mdl.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=384,logits_to_keep=1)
                for row,ids in zip(batch,seq[:,inputs.input_ids.shape[1]:].tolist()):
                    if tok.eos_token_id in ids:ids=ids[:ids.index(tok.eos_token_id)+1]
                    results.append(dict(id=row['id'],question=row['question'],response=parse(tok,ids),tokens=len(ids)))
    finally:tok.padding_side=old
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--epochs",type=int,default=3)
    opts = ap.parse_args()
    root = HERE/opts.name; root.mkdir(exist_ok=True)
    output = root/"native.safetensors"
    if output.exists(): raise FileExistsError(output)
    state = dict(source=BASE_HASH,pid=os.getpid(),started=time.time(),epochs=opts.epochs)
    def status(phase,**other):
        state.update(phase=phase,heartbeat=time.time(),**other); write(root/"fit.json",state)
    status("loading")
    try:
        torch.set_num_threads(6); torch.set_num_interop_threads(1); torch.manual_seed(1759)
        torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if sha(BASE/"model.safetensors") != BASE_HASH: raise ValueError("Source weights changed")
        tok = AutoTokenizer.from_pretrained(BASE,trust_remote_code=True,local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,attn_implementation="sdpa",
            trust_remote_code=True,local_files_only=True).eval().requires_grad_(False).to("cuda")
        rows = examples()
        development=read(HERE/'channel-development.json')
        excluded={normalize(r['messages'][-1]['content']) for r in rows}
        excluded.update(normalize(r['質問']) for r in read(HERE/'blind/packet-a.json'))
        excluded.update(normalize(r['question']) for r in read(HERE/'sealed-final.json'))
        if any(normalize(r['question']) in excluded for r in development):raise ValueError('Overlapping development question')
        status('collecting_training_prefixes',examples=len(rows))
        repairs, attempted = recover_unfinished_training_paths(mdl,tok,rows)
        rows.extend(repairs); write(root/"training.json",rows)
        repeated = Counter(r["story"].strip() for r in rows)
        seq = [encode(r,tok,repeated) for r in rows]
        refs = [None]*len(seq)
        status("calibration",records=len(seq),completed=0,training_sha256=sha(root/"training.json"),
               completion_training_prompts=attempted,repaired_prefixes=len(repairs))
        selected = score_channels(mdl,seq,refs,lambda n:status("calibration",completed=n))
        edits = []
        for layer,ids in selected.items():
            for key,axis in [("w1",0),("w3",0),("w2",1)]:
                name = f"model.layers.{layer}.feed_forward.{key}"
                edits.append(NativeSlice(mdl.get_submodule(name),axis,ids,name+".weight"))
        write(root/"channels.json",{k:v.tolist() for k,v in selected.items()})
        params = [e.value for e in edits]
        optimizer = torch.optim.AdamW(params,lr=.00020,betas=(.90,.985),weight_decay=0.,foreach=False)
        rng = random.Random(1759)
        count = 0; steps = math.ceil(len(seq)/4)*opts.epochs
        status("training",steps=steps,completed=0,native_values=sum(p.numel() for p in params))
        for epoch in range(opts.epochs):
            order = list(range(len(seq))); rng.shuffle(order)
            for offset in range(0,len(order),4):
                batch = order[offset:offset+4]; count+=1; optimizer.zero_grad(set_to_none=True)
                optimizer.param_groups[0]["lr"] = .00020 * min(1.,count/10) * (.35+.65*(1-count/steps))
                total = 0.
                for i in batch:
                    loss = loss_for(mdl,seq[i],refs[i]); (loss/len(batch)).backward(); total+=float(loss.detach())
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True,foreach=False)
                optimizer.step()
                with torch.no_grad():
                    for edit in edits: edit.commit()
                if count%4==0 or count==steps: status("training",completed=count,loss=total/len(batch),gpu_peak_bytes=torch.cuda.max_memory_allocated())
            epoch_file=root/f'epoch-{epoch+1}.safetensors'
            save_checkpoint(edits,epoch_file)
            status('development',epoch=epoch+1,completed=count)
            write(root/f'epoch-{epoch+1}-development.json',generate_development(mdl,tok,development))
        for e in edits:
            e.handle.remove()
        os.link(epoch_file,output)
        status("complete",weights_sha256=sha(output),finished=time.time())
    except BaseException as error:
        status("error",error=repr(error)); raise


if __name__=="__main__": main()
