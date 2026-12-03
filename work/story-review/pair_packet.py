"""Blind training preferences separately from the benchmark and unopened confirmation questions."""

import argparse
import random
from common import HERE, read, sha, write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("letter")
    args=parser.parse_args()
    path=HERE/args.source/"training-alternatives.json"
    records=read(path)["records"]
    rng=random.Random(sha(path))
    ids=list(range(len(records)))
    rng.shuffle(ids)
    packet=[]
    key={}
    for i in ids:
        r=records[i]
        expert=r["core"]+r["story"]
        if not r["alternative"] or r["alternative"]==expert:
            continue
        order=["authored","generated"]
        rng.shuffle(order)
        choices=dict(authored=expert,generated=r["alternative"])
        code=f"P{len(packet)+1:02}"
        packet.append({"番号":code,"質問":r["messages"][-1]["content"],
                       "A":choices[order[0]],"B":choices[order[1]]})
        key[code]={"index":i,"A":order[0],"B":order[1]}
    if not packet:
        raise ValueError("No distinct valid pair")
    dest=HERE/"blind"/f"pairs-{args.letter}.json"
    if dest.exists():
        raise FileExistsError(dest)
    write(dest,packet)
    write(HERE/f"pairs-map-{args.letter}.json",key)
    print(len(packet),sha(dest))


if __name__=="__main__":
    main()
