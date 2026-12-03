"""Hash the exact original safetensors byte stream without materializing another checkpoint."""

import hashlib
import json
import struct
from common import HERE, ORIGINAL_VALUES, PUBLIC_FOLDER, PUBLIC_HASH, write


def header(stream):
    raw=stream.read(8)
    raw+=stream.read(struct.unpack("<Q",raw)[0])
    return raw,{k:v for k,v in json.loads(raw[8:]).items() if k!="__metadata__"}


def main():
    digest=hashlib.sha256()
    actual_file=PUBLIC_FOLDER/"model.safetensors"
    with actual_file.open("rb") as f, ORIGINAL_VALUES.open("rb") as backup:
        raw,h=header(f);br,bh=header(backup);digest.update(raw)
        for name,row in sorted(h.items(),key=lambda x:x[1]["data_offsets"][0]):
            chosen,file,offset=(bh[name],backup,len(br)) if name in bh else (row,f,len(raw))
            if chosen["dtype"]!=row["dtype"] or chosen["shape"]!=row["shape"]:
                raise ValueError(name)
            start,end=chosen["data_offsets"]
            file.seek(offset+start)
            remaining=end-start
            while remaining:
                block=file.read(min(8<<20,remaining))
                if not block:raise EOFError(name)
                digest.update(block);remaining-=len(block)
    if digest.hexdigest()!=PUBLIC_HASH:raise ValueError(digest.hexdigest())
    write(HERE/"public-source.json",dict(sha256=PUBLIC_HASH,tensors=len(h),originals_restored=list(bh),
          source_file=str(actual_file),original_values_file=str(ORIGINAL_VALUES)))
    print(PUBLIC_HASH,len(h),len(bh))


if __name__=="__main__":main()
