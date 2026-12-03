"""Compare stored native parameter values to their real source bytes, without using the GPU."""

import argparse
import hashlib
import json
import struct
from contextlib import ExitStack
import numpy as np
from common import BASE, BASE_HASH, HERE, ORIGINAL_VALUES, PUBLIC_FOLDER, PUBLIC_HASH, indexed_weights, sha, write


def header(s):
    size=struct.unpack("<Q",s.read(8))[0]
    data=json.loads(s.read(size))
    return 8+size,data


def as_float(raw,kind):
    if kind=="F32":return np.frombuffer(raw,dtype="<f4")
    if kind=="BF16":
        return (np.frombuffer(raw,dtype="<u2").astype("<u4")<<16).view("<f4")
    raise ValueError(kind)


def compare(a,b):
    diff=b-a
    x=diff.astype(np.float64)
    y=a.astype(np.float64)
    return int(np.count_nonzero(diff)),float(np.dot(x,x)),float(np.dot(y,y)),float(np.abs(diff).max())


def main():
    a=argparse.ArgumentParser();a.add_argument("name");args=a.parse_args()
    root=HERE/args.name
    patch=root/"native.safetensors"
    with ExitStack() as stack:
        edited=stack.enter_context(patch.open("rb"));start,eh=header(edited)
        source=eh["__metadata__"]["source_sha256"]
        if source not in {BASE_HASH,PUBLIC_HASH}:raise ValueError(source)
        src=stack.enter_context(((BASE if source==BASE_HASH else PUBLIC_FOLDER)/"model.safetensors").open("rb"))
        so,sh=header(src);bk=None;bh={}
        if source==PUBLIC_HASH:
            bk=stack.enter_context(ORIGINAL_VALUES.open("rb"));bo,bh=header(bk)
        change={}
        for name,new in eh.items():
            if name.startswith("__"):continue
            old=bh[name] if name in bh else sh[name]
            stream,oset=(bk,bo) if name in bh else (src,so)
            if new["shape"]!=old["shape"] or new["dtype"]!="F32":raise ValueError(name)
            stream.seek(oset+old["data_offsets"][0]);edited.seek(start+new["data_offsets"][0])
            n=int(np.prod(new["shape"]));changed=0;ss=0.;bs=0.;largest=0.
            for pos in range(0,n,1<<19):
                span=min(1<<19,n-pos)
                old_values=as_float(stream.read(span*(4 if old["dtype"]=="F32" else 2)),old["dtype"])
                new_values=as_float(edited.read(span*4),"F32")
                c,s,b,m=compare(old_values,new_values)
                changed+=c;ss+=s;bs+=b;largest=max(largest,m)
            if not changed:raise ValueError("Unchanged trained matrix: "+name)
            change[name]=dict(shape=new["shape"],changed=changed,max_abs=largest,relative_l2=(ss/bs)**.5)
        for axis,name,prefix in indexed_weights(eh.keys()):
            if name in change:raise ValueError("Overlapping dense and indexed edit")
            idx=eh[prefix+".ids"];new=eh[prefix+".values"]
            edited.seek(start+idx["data_offsets"][0]);ids=np.frombuffer(edited.read(8*idx["shape"][0]),dtype="<i8")
            edited.seek(start+new["data_offsets"][0]);after=as_float(edited.read(4*int(np.prod(new["shape"]))),new["dtype"]).reshape(new["shape"])
            old=bh[name] if name in bh else sh[name]
            stream,oset=(bk,bo) if name in bh else (src,so)
            stream.seek(oset+old["data_offsets"][0]);raw=stream.read(old["data_offsets"][1]-old["data_offsets"][0])
            before=as_float(raw,old["dtype"]).reshape(old["shape"]).take(ids,axis=axis)
            if before.shape!=after.shape or len(ids)!=len(np.unique(ids)):raise ValueError(name)
            c,s,b,m=compare(before.reshape(-1),after.reshape(-1))
            if not c:raise ValueError("Unchanged indexed edit")
            change[name]=dict(shape=old["shape"],axis=axis,selected=ids.size,changed=c,max_abs=m,relative_l2_selected=(s/b)**.5)
        if "__embedding_row_ids__" in eh:
            ids_row=eh["__embedding_row_ids__"];new=eh["__embedding_row_values__"]
            edited.seek(start+ids_row["data_offsets"][0]);indices=np.frombuffer(edited.read(8*ids_row["shape"][0]),dtype="<i8")
            edited.seek(start+new["data_offsets"][0]);ew=as_float(edited.read(4*int(np.prod(new["shape"]))),"F32").reshape(new["shape"])
            emb=sh["model.embed_tokens.weight"];width=emb["shape"][1];width_bytes=width*(4 if emb["dtype"]=="F32" else 2)
            for j,ix in enumerate(indices):
                src.seek(so+emb["data_offsets"][0]+int(ix)*width_bytes)
                ow=as_float(src.read(width_bytes),emb["dtype"]);c,s,b,m=compare(ow,ew[j])
                if c==0:raise ValueError("Unchanged embedding row")
                change[f"model.embed_tokens.weight[{ix}]"]=dict(shape=[width],changed=c,max_abs=m,relative_l2=(s/b)**.5)
        result=dict(source_sha256=source,checkpoint_sha256=sha(patch),native_tensors_in_source=len(sh)-int("__metadata__" in sh),
                    changes=change,stored_bytes=patch.stat().st_size,changed_coefficients=sum(v["changed"] for v in change.values()))
        write(root/"native-change.json",result)
        print(args.name,len(change),result["changed_coefficients"],result["checkpoint_sha256"][:16])


if __name__=="__main__":main()
