import argparse
from datetime import datetime
from common import HERE, read, write


def main():
    p=argparse.ArgumentParser()
    p.add_argument("round");p.add_argument("letter");p.add_argument("decision");p.add_argument("next")
    a=p.parse_args()
    s=read(HERE/"series.json")
    result=read(HERE/a.round/"old-grades.json")
    fit=read(HERE/a.round/"fit.json")
    record=dict(name=a.round,sha256=fit["weights_sha256"],review=f"blind/review-{a.letter}.json",
                counts=result["counts"],response_file=f"{a.round}/old-rows.json",decision=a.decision)
    s["rounds"]=[r for r in s["rounds"] if r["name"]!=a.round]+[record]
    s["active_round"]=a.next
    s["updated_at"]=datetime.now().astimezone().isoformat(timespec="seconds")
    write(HERE/"series.json",s)


if __name__=="__main__":main()
