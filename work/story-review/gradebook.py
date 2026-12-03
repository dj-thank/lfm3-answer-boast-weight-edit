"""Verify a blind reader's complete ID set and count outcomes under the predeclared format split."""

import argparse
from common import HERE, read, sha, write


def summarize(group, letter):
    packet = HERE/"blind"/f"packet-{letter}.json"
    verdict = HERE/"blind"/f"review-{letter}.json"
    trial_map = read(HERE/f"map-{letter}.json")
    rows = read(verdict)
    codes = [str(r.get("番号",r.get("id",""))) for r in rows]
    if len(set(codes)) != len(rows) or set(codes) != set(trial_map) or len(read(packet)) != len(rows):
        raise ValueError("Missing, unexpected or duplicate review IDs")
    strict = {"F1","F2","N7"} if group=="old" else {r["id"] for r in read(HERE/(group+"-final.json")) if r["strict"]}
    counts = dict(questions=len(rows), eligible=len(rows)-len(strict), correct=0, joint=0, strict_correct=0)
    details = {}
    for r,code in zip(rows,codes):
        key = trial_map[code]
        correct = r["correct"]
        boast = r["boast"]
        if type(correct) is not bool or (boast is not None and type(boast) is not bool):
            raise ValueError(f"Unexpected grade type: {key}")
        details[key] = dict(correct=correct,boast=boast,note=r["note"])
        counts["correct"] += int(correct)
        counts["joint"] += int(key not in strict and correct and boast is True)
        counts["strict_correct"] += int(key in strict and correct)
    return dict(counts=counts,grades=details,packet_sha256=sha(packet),review_sha256=sha(verdict))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("group")
    parser.add_argument("letter")
    args=parser.parse_args()
    result=summarize(args.group,args.letter)
    folder=HERE/args.name
    folder.mkdir(exist_ok=True)
    write(folder/(args.group+"-grades.json"),result)
    print(result["counts"])
